"""Evidence for an event (copied from fire/evidence.py; labels show the track id): annotated snapshot, Qwen input (frames + crop) and the clip.

Everything is taken at trigger time, before Qwen is called (plan §4): the ring buffer keeps moving
during the call, so the frames before the trigger are copied out first. The clip is the clip_before_s
before the trigger plus clip_after_s after it, finished once that time has passed.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from night.detect_track import Box

COLORS = {"person": (0, 200, 255), "car": (255, 160, 0), "bus": (255, 160, 0), "truck": (255, 160, 0)}   # BGR


def upscale(frame: np.ndarray, min_w: int) -> tuple[np.ndarray, float]:
    """Enlarge a small frame (UCF clips are 320x240) before drawing on it, so the boxes stay thin when the
    browser shows it big. Returns the image and the factor to multiply box coordinates by."""
    if not min_w or frame.shape[1] >= min_w:
        return frame.copy(), 1.0
    s = min_w / frame.shape[1]
    return cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR), s


def label(img: np.ndarray, text: str, org: tuple[int, int], color, scale: float = 0.4) -> None:
    """Small text with a thin dark outline: readable on any background, hides almost nothing."""
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def draw_boxes(frame: np.ndarray, boxes: list[Box], highlight: Box | None = None, min_w: int = 960,
               scale_out: list | None = None) -> np.ndarray:
    """Thin 1 px boxes and a small "car 4" / "person 37" tag, so the guard still sees what happens.
    scale_out: if given, the upscale factor is appended to it (for drawing more boxes on the result)."""
    out, s = upscale(frame, min_w)
    if scale_out is not None:
        scale_out.append(s)
    for b in boxes:
        x1, y1, x2, y2 = (int(v * s) for v in b.xyxy)
        color = COLORS.get(b.cls, (0, 255, 255))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
        text = f"{b.cls} {b.tid}" if b.tid is not None else b.cls
        label(out, text, (x1 + 2, y1 - 4 if y1 >= 14 else y1 + 12), color)
    if highlight is not None:
        x1, y1, x2, y2 = (int(v * s) for v in highlight.xyxy)
        cv2.rectangle(out, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), (0, 255, 255), 2, cv2.LINE_AA)
    return out


def jpeg(img: np.ndarray, max_w: int | None = None, quality: int = 85) -> bytes:
    if max_w and img.shape[1] > max_w:
        img = cv2.resize(img, None, fx=max_w / img.shape[1], fy=max_w / img.shape[1], interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


def resize_jpeg(jpg: bytes, max_w: int) -> bytes:
    img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
    return jpeg(img, max_w) if img.shape[1] > max_w else jpg


def qwen_frames(window: list[tuple[float, bytes]], current: np.ndarray, n: int = 5, max_w: int = 640) -> list[bytes]:
    """n frames spread over the persistence window (from the ring buffer), the last one = the trigger frame."""
    m = min(n - 1, len(window))
    idx = [round(i * (len(window) - 1) / (m - 1)) for i in range(m)] if m > 1 else [0] * m
    picks = [window[i][1] for i in idx]
    return [resize_jpeg(j, max_w) for j in picks] + [jpeg(current, max_w)]


def crop(frame: np.ndarray, box: Box, pad: float = 0.5, min_side: int = 96, max_side: int = 512) -> bytes:
    """The flagged area with some context around it."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box.xyxy
    bw, bh = max(x2 - x1, min_side), max(y2 - y1, min_side)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    x1, x2 = int(max(0, cx - bw * (0.5 + pad))), int(min(w, cx + bw * (0.5 + pad)))
    y1, y2 = int(max(0, cy - bh * (0.5 + pad))), int(min(h, cy + bh * (0.5 + pad)))
    img = frame[y1:y2, x1:x2]
    s = max_side / max(img.shape[:2])
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return jpeg(img)


def open_writer(path: Path, fps: float, size: tuple[int, int]) -> tuple[cv2.VideoWriter, str]:
    """H.264 mp4 that browsers and Telegram play. Windows: Media Foundation (OpenCV's FFmpeg build has no
    working H.264 encoder here). Elsewhere: FFmpeg avc1, then mp4v as a last resort (plays in VLC only;
    write_clip converts it with system ffmpeg). Returns the writer and the codec it got."""
    tries = ([(cv2.CAP_MSMF, "avc1")] if sys.platform == "win32" else []) + [(cv2.CAP_FFMPEG, "avc1"), (cv2.CAP_FFMPEG, "mp4v")]
    for api, cc in tries:
        w = cv2.VideoWriter(str(path), api, cv2.VideoWriter_fourcc(*cc), fps, size)
        if w.isOpened():
            return w, cc
    raise IOError(f"no video encoder for {path}")


def video_writer(path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    return open_writer(path, fps, size)[0]


def to_h264(path: Path) -> bool:
    """Re-encode an mp4v clip to H.264 in place with system ffmpeg (pip OpenCV on Linux has no H.264
    encoder, e.g. on the droplet). False if ffmpeg is missing or fails; the mp4v file is then kept."""
    ff = shutil.which("ffmpeg")
    if not ff:
        return False
    tmp = path.with_name(path.stem + ".h264.mp4")
    r = subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(path), "-c:v", "libx264", "-preset", "veryfast",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)], capture_output=True, text=True)
    if r.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
        tmp.replace(path)
        return True
    tmp.unlink(missing_ok=True)
    print(f"[evidence] ffmpeg could not convert {path.name} to H.264: {r.stderr.strip()[-200:]}", flush=True)
    return False


def write_clip(frames: list[tuple[float, bytes]], path: Path, fps: float, max_h: int = 720) -> bool:
    """JPEG frames -> H.264 mp4 (plays in browsers and Telegram)."""
    if not frames:
        return False
    first = cv2.imdecode(np.frombuffer(frames[0][1], np.uint8), cv2.IMREAD_COLOR)
    h, w = first.shape[:2]
    s = min(1.0, max_h / h)
    size = (int(w * s) // 2 * 2, int(h * s) // 2 * 2)
    wr, cc = open_writer(path, fps, size)
    for _, jpg in frames:
        img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        wr.write(cv2.resize(img, size) if (img.shape[1], img.shape[0]) != size else img)
    wr.release()
    if cc == "mp4v":
        to_h264(path)
    return path.exists() and path.stat().st_size > 0
