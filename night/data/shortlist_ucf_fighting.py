r"""Shortlist UCF-Crime "Fighting" clips that show a GROUP FORMING BEFORE THE FIGHT.

Our customer case: 5+ people gather, then a fight breaks out. Most fight clips start
mid-fight, so this script ranks clips by how long a group of >= MIN_GROUP people is
visible BEFORE the first sudden-movement spike (a cheap proxy for "fight starts").

Setup: night/.venv (night/requirements.txt). Put the UCF-Crime Fighting videos (Fighting*.mp4) in
night/data/ucf_fighting/

Run (repo root):
    night\.venv\Scripts\python night/data/shortlist_ucf_fighting.py

Output:
    night/data/ucf_shortlist/shortlist.csv     ranked table, best first
    night/data/ucf_shortlist/<clip>.jpg         4-frame contact sheet per top clip
Watch the top 5 and add the best one as g5 in golden_clips.csv.
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
IN_DIR = HERE / "ucf_fighting"
OUT_DIR = HERE / "ucf_shortlist"

MIN_GROUP = 4          # UCF is 320x240, far people get missed, so 4 detected ~ 5 real
SAMPLE_FPS = 5         # analyse 5 frames per second
SPIKE_FACTOR = 3.0     # movement spike = speed > 3x the clip's median speed
TOP_N = 10


def analyse(model: YOLO, path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, round(fps / SAMPLE_FPS))
    cap.release()

    counts, speeds, times, frames = [], [], [], []
    last_pos: dict[int, np.ndarray] = {}

    results = model.track(source=str(path), classes=[0], conf=0.25, persist=True,
                          tracker="bytetrack.yaml", vid_stride=step, stream=True, verbose=False)
    for i, r in enumerate(results):
        t = i * step / fps
        boxes = r.boxes
        n = 0 if boxes is None else len(boxes)
        frame_speed = 0.0
        if n and boxes.id is not None:
            ids = boxes.id.int().tolist()
            xyxy = boxes.xyxy.cpu().numpy()
            heights = xyxy[:, 3] - xyxy[:, 1]
            for tid, b, h in zip(ids, xyxy, heights):
                foot = np.array([(b[0] + b[2]) / 2, b[3]])
                if tid in last_pos and h > 0:
                    # speed in "person heights per second" so it is scale-independent
                    frame_speed = max(frame_speed, np.linalg.norm(foot - last_pos[tid]) / h * SAMPLE_FPS)
                last_pos[tid] = foot
        counts.append(n)
        speeds.append(frame_speed)
        times.append(t)
        if i % (SAMPLE_FPS * 5) == 0:
            frames.append((t, r.orig_img))

    counts, speeds, times = np.array(counts), np.array(speeds), np.array(times)
    if len(times) == 0:
        return {"clip": path.name, "score": 0}

    med = np.median(speeds[speeds > 0]) if np.any(speeds > 0) else 0
    spike_idx = np.argmax(speeds > SPIKE_FACTOR * med) if med and np.any(speeds > SPIKE_FACTOR * med) else None
    fight_t = float(times[spike_idx]) if spike_idx is not None else None

    group_mask = counts >= MIN_GROUP
    pre = group_mask[: spike_idx] if spike_idx is not None else group_mask
    group_before_s = pre.sum() / SAMPLE_FPS

    return {
        "clip": path.name,
        "duration_s": round(float(times[-1]), 1),
        "max_people": int(counts.max()),
        "group_before_fight_s": round(group_before_s, 1),   # main ranking signal
        "first_group_t": round(float(times[np.argmax(group_mask)]), 1) if group_mask.any() else None,
        "fight_spike_t": round(fight_t, 1) if fight_t is not None else None,
        "score": group_before_s if fight_t is not None else group_before_s * 0.5,
        "_frames": frames,
    }


def contact_sheet(frames, out_path: Path) -> None:
    picks = [frames[i] for i in np.linspace(0, len(frames) - 1, min(4, len(frames))).astype(int)]
    tiles = []
    for t, img in picks:
        img = cv2.resize(img, (320, 240))
        cv2.putText(img, f"{t:.0f}s", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        tiles.append(img)
    cv2.imwrite(str(out_path), np.hstack(tiles))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    videos = sorted(IN_DIR.glob("*.mp4"))
    if not videos:
        raise SystemExit(f"No videos in {IN_DIR}. Put the UCF-Crime Fighting*.mp4 files there.")

    model = YOLO(str(HERE.parent / "models" / "yolo11n.pt"))
    rows = []
    for v in videos:
        print(f"analysing {v.name} ...")
        rows.append(analyse(model, v))

    rows.sort(key=lambda r: r["score"], reverse=True)
    for r in rows[:TOP_N]:
        if r.get("_frames"):
            contact_sheet(r["_frames"], OUT_DIR / f"{Path(r['clip']).stem}.jpg")

    df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])
    df.to_csv(OUT_DIR / "shortlist.csv", index=False)
    print("\nTop candidates (group visible before fight):")
    print(df.head(TOP_N).to_string(index=False))


if __name__ == "__main__":
    main()
