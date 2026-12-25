"""Night live runtime (copied from fire/runtime.py): one camera, the pipeline in a thread, the latest annotated
frame, the camera-offline watchdog, Telegram, and the settings the dashboard edits (night/state/settings.json, never
in git): camera, which rules are on.
Live cameras follow the rules' schedule (config rules.schedule, default 22:00-06:00); test recordings ignore it.

The camera password is stored only in that file on the machine running the software (plan §6); it is never
sent to Qwen or Telegram.
"""
from __future__ import annotations

import csv
import json
import threading
import time
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

import cv2

from night.alerts import Notifier
from night.detect_track import DetectTrack
from night.events import ALERT_STATES, RULES
from night.evidence import draw_boxes, jpeg, label
from night.pipeline import Pipeline
from night.rules import in_schedule
from night.stream import Stream, is_file, open_capture
from night.verify import AsyncVerifier, NoVerifier, Verifier

NIGHT = Path(__file__).resolve().parent
ROOT = NIGHT.parent
SETTINGS = NIGHT / "state" / "settings.json"
GOLDEN = NIGHT / "data" / "golden"


@lru_cache(maxsize=64)
def _duration(path: str, mtime: float) -> float:
    cap = cv2.VideoCapture(path)
    n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return n / fps if n > 0 and fps > 0 else 0.0


def video_duration(path: str | Path) -> float:
    """Length of a video file in seconds (0 when unknown). Relative paths are relative to the repo root."""
    p = Path(path.split("#t=")[0]) if isinstance(path, str) else path
    p = p if p.is_absolute() else ROOT / p
    return _duration(str(p), p.stat().st_mtime) if p.is_file() else 0.0


def recordings_catalog() -> list[dict]:
    """The golden set (night/data/golden_clips.csv): video (file stem in night/data/golden), title, notes.
    Order = the order in the dropdown."""
    path = NIGHT / "data" / "golden_clips.csv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return [{"video": f"{r['id']}_{r['name']}", "title": f"{r['id']}: {r['name'].replace('_', ' ')}",
                 "notes": r.get("notes", "")} for r in csv.DictReader(f) if r.get("id")]


def recording_title(stem: str) -> str:
    return next((r["title"] for r in recordings_catalog() if r["video"] == stem), stem)


def camera_url(cam: dict) -> str:
    """Hikvision / Dahua RTSP URL from the setup form, or the pasted URL as is."""
    if cam.get("url"):
        return cam["url"].strip()
    ip, ch = cam.get("ip", "").strip(), int(cam.get("channel") or 1)
    auth = f"{quote(cam.get('user', ''), safe='')}:{quote(cam.get('password', ''), safe='')}@" if cam.get("user") else ""
    sub = cam.get("substream", True)
    if cam.get("brand") == "hikvision":
        return f"rtsp://{auth}{ip}:554/Streaming/Channels/{ch}0{2 if sub else 1}"
    if cam.get("brand") == "dahua":
        return f"rtsp://{auth}{ip}:554/cam/realmonitor?channel={ch}&subtype={1 if sub else 0}"
    raise ValueError("choose Hikvision or Dahua, or paste the full stream URL")


def redact(url: str) -> str:
    """URL without the password, for logs and the dashboard."""
    if "@" in url and "://" in url:
        scheme, rest = url.split("://", 1)
        cred, host = rest.split("@", 1)
        return f"{scheme}://{cred.split(':')[0]}:***@{host}"
    return url


def test_camera(url: str, timeout_s: float = 20) -> tuple[bytes | None, str]:
    """Open the stream and grab one frame. Returns (jpeg, message)."""
    out: dict = {}

    def work():
        try:
            cap, fps = open_capture(url)
            ok, frame = cap.read()
            cap.release()
            out["res"] = (jpeg(frame, max_w=960), f"OK: {frame.shape[1]}x{frame.shape[0]}, {fps:.0f} fps") if ok \
                else (None, "opened, but no frame arrived")
        except Exception as e:
            out["res"] = (None, str(e))

    th = threading.Thread(target=work, daemon=True)
    th.start()
    th.join(timeout_s)
    return out.get("res", (None, f"no answer within {timeout_s:.0f} s (wrong IP, port blocked, or camera off)"))


class Runtime:
    def __init__(self, cfg: dict, *, use_qwen: bool = True, telegram=None, realtime_files: bool = True, log=print):
        self.cfg = cfg
        self.use_qwen = use_qwen
        self.telegram = telegram
        self.notifier = telegram or Notifier()
        self.realtime_files = realtime_files
        self.log = log
        self.settings = self._load()
        demo = cfg["stream"].get("demo_camera")
        self.demo_url = demo["url"] if demo else ""
        if demo and not self.settings.get("camera"):     # in memory only; saved once the client saves a camera
            self.settings["camera"] = {"name": demo["name"], "brand": "other", "ip": "", "user": "", "password": "",
                                       "channel": "1", "url": demo["url"], "substream": True}
        self.enabled = self.settings.setdefault("rules", {})       # rule -> on/off, shared with the pipeline
        for k in RULES:
            self.enabled.setdefault(k, cfg["rules"][k].get("enabled", True))
        m = cfg["model"]
        self.detector = DetectTrack(str(ROOT / m["weights"]), str(ROOT / m["tracker"]), conf=m["conf"],
                                    imgsz=m["imgsz"], device=m["device"], min_person_h=m["min_person_h"])
        self._recent: list = []                     # (t, hit) of the last few seconds, drawn on the live view
        self.pipeline: Pipeline | None = None
        self.stream: Stream | None = None
        self.out_dir: Path | None = None
        self.source = ""
        self.ready = False                          # a saved video file waiting for Play
        self.name_override: str | None = None       # --name / --source from the command line
        self.selected_video = ""                    # a test recording picked on the Live page (not saved)
        self.closing = False                        # set on shutdown: ends live-view streams
        self.latest_jpeg: bytes | None = None
        self.started_at: float | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._offline_sent = False
        self._watchdog = threading.Thread(target=self._watch, daemon=True, name="watchdog")
        self._watchdog.start()

    # --- settings ---

    def _load(self) -> dict:
        return json.loads(SETTINGS.read_text(encoding="utf-8")) if SETTINGS.exists() else {}

    def save(self) -> None:
        SETTINGS.parent.mkdir(parents=True, exist_ok=True)
        SETTINGS.write_text(json.dumps(self.settings, indent=1), encoding="utf-8")

    @property
    def test_video(self) -> str:
        """The test recording selected on the Live page (path relative to the repo root), or "" for the camera.
        Kept in memory only: after a restart the real camera is monitored again, never a forgotten test video."""
        tv = self.selected_video
        return tv if tv and (ROOT / tv).is_file() else ""

    @property
    def camera_name(self) -> str:
        return self.name_override or (self.settings.get("camera") or {}).get("name") or "camera"

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # --- run ---

    def start(self, source: str | None = None, *, play: bool = False) -> None:
        """Start (or restart) monitoring. source defaults to the camera saved in the settings.
        A saved video file never plays by itself (app start, deploy, camera save): it waits for Play in the
        dashboard (play=True), so a restart can't replay an old incident into Telegram. Cameras start at once."""
        self.stop()
        self.ready = False
        if source is None:
            cam = self.settings.get("camera")
            self.name_override = None
            if self.test_video:                       # a test recording picked on the Live page replaces the camera
                source = str(ROOT / self.test_video)
                self.name_override = recording_title(Path(source).stem)
            elif not cam:
                self.log("[runtime] no camera configured yet: open the dashboard and do the setup")
                return
            else:
                source = camera_url(cam)
            if is_file(source) and not play:
                self.source, self.stream, self.pipeline, self.ready = source, None, None, True
                self.log(f"[runtime] video {redact(source)} ready: press Play in the dashboard")
                return
        self.source = source
        sc, vc = self.cfg["stream"], self.cfg["verify"]
        self.stream = Stream(source, max_height=sc["max_height"], buffer_s=sc["buffer_s"], buffer_fps=sc["buffer_fps"],
                             reconnect_backoff_s=sc["reconnect_backoff_s"], max_lag_s=sc["max_lag_s"],
                             realtime=self.realtime_files)
        verifier = AsyncVerifier(Verifier(vc["model"], timeout_s=vc["timeout_s"], max_tokens=vc.get("max_tokens", 8000),
                                          reasoning=vc.get("reasoning"))) if self.use_qwen else NoVerifier()
        name = "".join(ch if ch.isalnum() else "_" for ch in self.camera_name)[:40]
        self.out_dir = NIGHT / "outputs" / "live" / f"{name}_{datetime.now():%Y%m%d_%H%M%S}"
        self.detector.reset()                       # fresh tracker: ids and parked cars start over
        self._recent = []
        self.pipeline = Pipeline(self.cfg, self.stream, verifier=verifier, notifier=self.notifier, out_dir=self.out_dir,
                                 detector=self.detector, enabled=self.enabled, on_frame=self._on_frame, log=self.log,
                                 clock=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        self._stop = threading.Event()
        self._offline_sent = False
        self.started_at = time.monotonic()
        self._thread = threading.Thread(target=self._run, args=(self.pipeline, self._stop), daemon=True, name="pipeline")
        self._thread.start()
        self.log(f"[runtime] monitoring {redact(source)} -> {self.out_dir.relative_to(ROOT)}")

    def _run(self, pipe: Pipeline, stop: threading.Event) -> None:
        try:
            pipe.run(stop=stop)
        except Exception as e:
            self.log(f"[runtime] pipeline stopped: {type(e).__name__}: {e}")
        finally:
            pipe.verifier.close()
            if not stop.is_set():
                self.log("[runtime] source ended")

    def stop(self) -> None:
        if self._thread:
            self._stop.set()
            if self.stream:
                self.stream.close()
            self._thread.join(timeout=10)
            self._thread = None

    def _on_frame(self, frame, boxes, t, hits) -> None:
        self._recent = [(ht, h) for ht, h in self._recent if t - ht < 5] + [(t, h) for h in hits]
        sc: list = []
        img = draw_boxes(frame, boxes, scale_out=sc)
        for ht, h in self._recent:
            x1, y1, x2, y2 = (int(v * sc[0]) for v in h.box)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2, cv2.LINE_AA)
            label(img, h.rule, (x1 + 2, max(14, y1 - 6)), (0, 0, 255), 0.5)
        self.latest_jpeg = jpeg(img, max_w=960, quality=75)

    # --- camera offline notice (plan §4: after offline_notice_after_s, one notice; one when back) ---

    def _watch(self) -> None:
        after = self.cfg["alerts"].get("offline_notice_after_s", 120)
        while True:
            time.sleep(2)
            s = self.stream
            if s is None or not s.live:
                continue
            if s.status == "offline" and s.offline_since and time.monotonic() - s.offline_since >= after \
                    and not self._offline_sent:
                self._offline_sent = True
                self.notifier.notify("offline", min=round((time.monotonic() - s.offline_since) / 60, 1))
            elif s.status == "ok" and self._offline_sent:
                self._offline_sent = False
                self.notifier.notify("online")

    # --- dashboard view ---

    def status(self) -> dict:
        s, p = self.stream, self.pipeline
        state = "not_configured" if not self.source else "ready" if self.ready else (s.status if s else "stopped")
        if s is not None and not s.live and s.status == "ended":
            state = "ended"
        evs = p.events if p else []
        dur = video_duration(self.source) if self.source and is_file(self.source) else 0.0
        return {
            "state": state, "camera": self.camera_name, "source": redact(self.source),
            "t": p.stats["t"] if p else 0, "duration_s": round(dur, 1),
            "fps": round(s.fps, 1) if s else 0, "reconnects": s.reconnects if s else 0,
            "checks": p.stats["checks"] if p else 0, "detector_ms": p.stats["detector_ms"] if p else 0,
            "qwen": self.cfg["verify"]["model"] if self.use_qwen else "off",
            "qwen_calls": p.stats["qwen_calls"] if p else 0, "qwen_cost_usd": round(p.stats["qwen_cost_usd"], 4) if p else 0,
            "offline_s": round(time.monotonic() - s.offline_since) if s and s.offline_since else 0,
            "counters": {"events": len(evs), "alerts": sum(e.state in ALERT_STATES and bool(e.sent) for e in evs),
                         "confirmed": sum(e.state == "confirmed" for e in evs),
                         "dismissed": sum(e.state == "normal" for e in evs)},
            "rules": self.enabled, "setup_done": bool(self.settings.get("setup_done")),
            "schedule": self.schedule(),
            "demo": bool(self.demo_url) and self.source == self.demo_url,
            "file": bool(self.source) and is_file(self.source),
        }

    def events(self) -> list[dict]:
        if not self.pipeline:
            return []
        out = []
        for e in reversed(self.pipeline.events):
            d = e.to_dict()
            for k in ("snapshot_path", "clip_path"):
                d["files"].pop(k, None)
            out.append(d)
        return out

    def schedule(self) -> dict:
        """Live cameras are watched only inside the schedule; test recordings always."""
        sc = self.cfg["rules"].get("schedule") or {}
        on = sc.get("enabled", True)
        live = bool(self.stream and self.stream.live)
        rules = self.pipeline.rules if self.pipeline else None
        active = rules.active() if rules else (not live or not on or in_schedule(datetime.now(), sc['start'], sc['end']))
        return {"enabled": on, "start": sc.get("start", ""), "end": sc.get("end", ""), "applies": live and on,
                "active": bool(active)}

    def feedback(self, n: int, value: str) -> bool:
        """Real / False alarm (dashboard or Telegram). Recorded for tuning; nothing is silenced yet."""
        if not self.pipeline or value not in ("real", "false", ""):
            return False
        with self.pipeline.lock:
            for e in self.pipeline.events:
                if e.n == n:
                    e.feedback = value or None
                    self.log(f"[E{n}] feedback: {value or 'cleared'}")
                    self.pipeline.save_event(e)
                    return True
        return False

    def feedback_uid(self, uid: str, value: str) -> bool:
        """Telegram buttons carry the event's uid, so a button from an earlier run never hits a different event."""
        e = next((e for e in self.pipeline.events if e.uid == uid), None) if self.pipeline else None
        return self.feedback(e.n, value) if e else False
