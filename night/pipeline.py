"""The night pipeline, shared by the live run and the offline test (plan §7, adapted from fire/pipeline.py):

    stream -> YOLO11n + ByteTrack -> rules -> event -> evidence + Qwen -> verdict -> notifier

Qwen input (plan §7): n_frames spread over the rule's window (from `since` to the trigger, at least
min_window_s, at most max_window_s = what the ring buffer keeps), the last one is the trigger frame, plus a crop
of the flagged area with crop_pad padding. One prompt per rule (night/prompts/<rule>.txt).
Two-step check (as fire): the fast answer (thinking off) is final when NORMAL; a positive one is asked once more
with thinking before anything goes out (verify.confirm_with_thinking). If the thinking call fails, the fast
answer stands.

Live: Qwen runs in worker threads (AsyncVerifier); detection keeps going while it thinks.
Offline: Qwen blocks (SyncVerifier) and its measured latency is replayed in video time (simulate_latency=True).

Per event, in <out_dir>/events/E001/: snapshot.jpg (boxes drawn, flagged area highlighted), crop.jpg, clip.mp4
(clip_before_s before + clip_after_s after the trigger), event.json. <out_dir>/events.jsonl gets a line on every
change. An alert goes out once its verdict is in and its clip is written.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np

from night.detect_track import Box
from night.events import Event, decide
from night.evidence import crop, draw_boxes, jpeg, qwen_frames, write_clip
from night.rules import Hit, Rules
from night.verify import Ask


PRIORITY = ("escalation", "loitering", "crowd", "intrusion")    # most specific first


def merge_hits(hits: list[Hit]) -> list[Hit]:
    """Hits of one check that share a person are one incident: keep the most specific rule (one Qwen call, one
    alert) and add the others to its detail. E.g. intrusion and loitering on the same person at the same moment."""
    out: list[Hit] = []
    for h in sorted(hits, key=lambda h: PRIORITY.index(h.rule) if h.rule in PRIORITY else len(PRIORITY)):
        same = next((k for k in out if set(k.tracks) & set(h.tracks)), None)
        if same is None:
            out.append(h)
        else:
            same.detail += f"; also {h.rule}: {h.detail}"
    return out


class Pipeline:
    def __init__(self, cfg: dict, stream, *, verifier, notifier, out_dir: Path, detector=None,
                 simulate_latency: bool = False, enabled: dict | None = None, use_schedule: bool | None = None,
                 on_frame: Callable | None = None, on_event: Callable | None = None, log: Callable = print,
                 clock: Callable[[], str] | None = None):
        vc, ev = cfg["verify"], cfg["evidence"]
        self.cfg = cfg
        self.stream = stream
        self.detector = detector
        self.verifier = verifier
        self.notifier = notifier
        self.out_dir = out_dir
        self.simulate_latency = simulate_latency
        self.enabled = enabled            # shared with the dashboard: rule -> on/off, read on every check
        self.use_schedule = stream.live if use_schedule is None else use_schedule
        self.on_frame = on_frame
        self.on_event = on_event
        self.log = log
        self.clock = clock
        self.checks_per_s = cfg["checks_per_s"]
        self.n_frames = vc.get("frames", 5)
        self.min_window_s = vc.get("min_window_s", 3)
        self.max_window_s = vc.get("max_window_s", 20)
        self.crop_pad = vc.get("crop_pad", 0.2)
        self.confirm = bool(vc.get("confirm_with_thinking", False))
        self.send_uncertain = cfg["alerts"].get("send_uncertain", True)
        self.clip_before_s = ev["clip_before_s"]
        self.clip_after_s = ev["clip_after_s"]
        self.rules: Rules | None = None                             # made on the first frame (needs its size)
        self.events: list[Event] = []
        self._verdicts: list[tuple[Event, object, float, dict]] = []    # (event, future, t_asked, call info)
        self._clips: list[tuple[Event, list, float]] = []           # (event, frames before, t_end)
        self._waiting: list[Event] = []                             # alerts waiting for their clip
        self.lock = threading.Lock()
        self.stats = {"checks": 0, "t": 0.0, "detector_ms": 0.0, "qwen_calls": 0, "qwen_cost_usd": 0.0}
        (out_dir / "events").mkdir(parents=True, exist_ok=True)

    # --- main loop ---

    def run(self, stop: threading.Event | None = None, duration_s: float = 0,
            boxes_for: Callable[[float], list[Box]] | None = None) -> None:
        """boxes_for(t): precomputed detections (offline cache); otherwise the detector runs."""
        t = 0.0
        for idx, t, frame in self.stream.frames(self.checks_per_s):
            if (stop and stop.is_set()) or (duration_s and t > duration_s):
                break
            self.step(idx, t, frame, boxes_for(t) if boxes_for else None)
        self.finish(t, wait=not (stop and stop.is_set()), stop=stop)

    def step(self, idx: int, t: float, frame: np.ndarray, boxes: list[Box] | None = None) -> list[Hit]:
        if boxes is None:
            t0 = time.perf_counter()
            boxes = self.detector.step(frame)
            self.stats["detector_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        if self.rules is None:
            self.rules = Rules(self.cfg, (frame.shape[1], frame.shape[0]), use_schedule=self.use_schedule)
            if self.enabled is not None:
                self.rules.on = self.enabled
        hits = merge_hits(self.rules.update(t, boxes))
        with self.lock:
            self._collect_verdicts(t)
            self._finish_clips(t)
            for h in hits:
                self._new_event(h, idx, t, frame, boxes)
        self.stats["checks"] += 1
        self.stats["t"] = round(t, 2)
        if self.on_frame:
            self.on_frame(frame, boxes, t, hits)
        return hits

    def finish(self, t: float, wait: bool = True, stop: threading.Event | None = None) -> None:
        """End of a file: wait for Qwen answers still coming (unless stopped), write clips with what the buffer has."""
        deadline = time.monotonic() + (self.cfg["verify"]["timeout_s"] * 2 + 5 if wait else 0)
        while self._verdicts and time.monotonic() < deadline:
            if stop and stop.is_set():
                break
            with self.lock:
                self._collect_verdicts(t, final=True)
            if self._verdicts:
                time.sleep(0.2)
        with self.lock:
            self._collect_verdicts(t, final=True)
            self._finish_clips(t, final=True)

    # --- evidence + Qwen ---

    def _new_event(self, h: Hit, idx: int, t: float, frame: np.ndarray, boxes: list[Box]) -> None:
        ev = Event(len(self.events) + 1, h.rule, t, h.since, idx, tuple(h.box), h.detail, list(h.tracks))
        ev.trigger_time = time.time()
        ev.wall_time = self.clock() if self.clock else ""
        ev.uid = f"{ev.n}.{int(ev.trigger_time)}"
        self.events.append(ev)
        area = Box("person", 1.0, tuple(h.box))
        rel = f"events/E{ev.n:03d}"
        d = self.out_dir / rel
        d.mkdir(parents=True, exist_ok=True)
        crop_jpg = crop(frame, area, pad=self.crop_pad)
        (d / "snapshot.jpg").write_bytes(jpeg(draw_boxes(frame, boxes, highlight=area), max_w=1280))
        (d / "crop.jpg").write_bytes(crop_jpg)
        ev.files.update({"snapshot": f"{rel}/snapshot.jpg", "crop": f"{rel}/crop.jpg",
                         "snapshot_path": str(d / "snapshot.jpg")})
        # frames before the trigger are copied out now, before the ring buffer moves on
        self._clips.append((ev, self.stream.clip(t - self.clip_before_s, t), t + self.clip_after_s))
        window = min(max(t - h.since, self.min_window_s), self.max_window_s)
        frames = qwen_frames(self.stream.clip(t - window, t - 1e-6), frame, self.n_frames)
        ask = Ask(h.rule, window, h.detail)
        info = {"frames": frames, "crop": crop_jpg, "ask": ask, "second": False, "first": None}
        self._verdicts.append((ev, self.verifier.submit(frames, crop_jpg, ask), t, info))
        self.stats["qwen_calls"] += 1
        self.log(f"[E{ev.n}] t={t:.1f}s {h.rule}: {h.detail} -> checking with Qwen ({window:.0f} s of frames)")
        self.save_event(ev)

    def _collect_verdicts(self, t: float, final: bool = False) -> None:
        for item in list(self._verdicts):
            ev, fut, t_asked, info = item
            if not fut.done():
                continue
            v = fut.result()
            if self.simulate_latency and not final and t < t_asked + v.latency_s:
                continue
            self._verdicts.remove(item)
            t_ans = t_asked + v.latency_s if self.simulate_latency else t
            purpose = "thinking" if info["second"] else ("fast" if self.confirm else "check")
            ev.calls.append({"purpose": purpose, "t_asked": round(t_asked, 2), "t_answer": round(t_ans, 2),
                             "verdict": v.verdict, "confidence": v.confidence, "reason": v.reason,
                             "latency_s": round(v.latency_s, 2), "cost_usd": v.cost_usd,
                             "model": getattr(v, "model", "")})
            self.stats["qwen_cost_usd"] += v.cost_usd
            if self.confirm and not info["second"] and v.verdict in ("CONFIRMED", "UNCERTAIN"):
                self.log(f"[E{ev.n}] fast answer {v.verdict} ({v.latency_s:.1f} s) -> asking again with thinking")
                info.update(second=True, first=v)
                self._verdicts.append((ev, self.verifier.submit(info["frames"], info["crop"], info["ask"],
                                                                thinking=True), t_ans, info))
                self.stats["qwen_calls"] += 1
                self.save_event(ev)
                continue
            if info["second"] and v.verdict in ("ERROR", "TIMEOUT") and info["first"] is not None:
                v = info["first"]                  # the thinking check failed: keep the fast answer
            alert = decide(ev, v, t_ans)
            if alert and ev.state == "possible" and v.verdict == "UNCERTAIN" and not self.send_uncertain:
                alert = False
            self.log(f"[E{ev.n}] verdict {v.verdict} ({v.latency_s:.1f} s, ${v.cost_usd:.4f}) -> {ev.state}"
                     f"{'' if alert else ' (dashboard only)'}: {v.reason}")
            self.save_event(ev)
            if alert:
                if any(e is ev for e, *_ in self._clips):
                    self._waiting.append(ev)       # sent as soon as the clip is written
                else:
                    self._send(ev)

    def _finish_clips(self, t: float, final: bool = False) -> None:
        for item in list(self._clips):
            ev, before, t_end = item
            if t < t_end and not final:
                continue
            self._clips.remove(item)
            t_trig = t_end - self.clip_after_s
            last = before[-1][0] if before else t_trig - 1
            frames = before + [f for f in self.stream.clip(t_trig, t_end) if f[0] > last]
            path = self.out_dir / "events" / f"E{ev.n:03d}" / "clip.mp4"
            span = frames[-1][0] - frames[0][0] if len(frames) > 1 else 0
            fps = (len(frames) - 1) / span if span > 0 else self.stream.buffer_fps   # real rate -> real-time playback
            if write_clip(frames, path, fps):
                ev.files.update({"clip": f"events/E{ev.n:03d}/clip.mp4", "clip_path": str(path),
                                 "clip_s": round(span, 1)})
            self.save_event(ev)
            if ev in self._waiting:
                self._waiting.remove(ev)
                self._send(ev)

    def _send(self, ev: Event) -> None:
        ev.sent.append("alert")
        self.notifier.notify("alert", ev)
        self.save_event(ev)

    def save_event(self, ev: Event) -> None:
        d = ev.to_dict()
        (self.out_dir / "events" / f"E{ev.n:03d}").mkdir(parents=True, exist_ok=True)
        (self.out_dir / "events" / f"E{ev.n:03d}" / "event.json").write_text(json.dumps(d, indent=1, ensure_ascii=False),
                                                                           encoding="utf-8")
        with (self.out_dir / "events.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
        if self.on_event:
            self.on_event(ev)
