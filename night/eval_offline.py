r"""Offline test of the night rules on the golden set (plan §10 step 2): which rule fired, when, per clip.

Detection + tracking runs once per clip and is cached (night/outputs/eval/cache/), so tuning the rules replays
in seconds. The schedule is ignored offline (plan §7). No Qwen yet (step 3).

Usage (repo root, night venv):
    night\.venv\Scripts\python -m night.eval_offline                       # every clip in night/data/golden/
    night\.venv\Scripts\python -m night.eval_offline night/data/golden/g1_markham_car_doors.mp4 --video
    night\.venv\Scripts\python -m night.eval_offline --detect-only          # only fill the cache

--video: also writes an annotated video per clip (boxes, parked cars, near-car timers, groups, fired rules).
Report: night/outputs/eval/<time>/report.md (+ events.jsonl). Expected results: night/data/golden_clips.csv.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import yaml

NIGHT = Path(__file__).resolve().parent
ROOT = NIGHT.parent
GOLDEN = NIGHT / "data" / "golden"
LABELS = NIGHT / "data" / "golden_clips.csv"
OUT = NIGHT / "outputs" / "eval"


def load_config(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def cache_path(video: Path, cfg: dict) -> Path:
    m = cfg["model"]
    tracker = (ROOT / m["tracker"]).read_text(encoding="utf-8")
    key = json.dumps([m["weights"], m["imgsz"], m["conf"], m["min_person_h"], cfg["checks_per_s"], tracker,
                      video.stat().st_size], sort_keys=True)
    return OUT / "cache" / f"{video.stem}_{hashlib.sha1(key.encode()).hexdigest()[:8]}.json.gz"


def detect(video: Path, cfg: dict, *, refresh: bool = False) -> dict:
    """{"fps", "width", "height", "checks": [[t, [[cls, conf, x1, y1, x2, y2, tid], ...]], ...]} (cached)."""
    path = cache_path(video, cfg)
    if path.exists() and not refresh:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    from night.detect_track import DetectTrack
    from night.stream import Stream

    m = cfg["model"]
    det = DetectTrack(str(ROOT / m["weights"]), str(ROOT / m["tracker"]), conf=m["conf"], imgsz=m["imgsz"],
                      device=m["device"], min_person_h=m["min_person_h"])
    stream = Stream(str(video), buffer_s=0.1, buffer_fps=1)
    checks, size, t0 = [], (0, 0), time.monotonic()
    for i, (_, t, frame) in enumerate(stream.frames(checks_per_s=cfg["checks_per_s"])):
        size = (frame.shape[1], frame.shape[0])
        checks.append([round(t, 3), [[b.cls, b.conf, *[round(v, 1) for v in b.xyxy], b.tid] for b in det.step(frame)]])
        if i % 100 == 0:
            print(f"  {video.name}: {t:6.1f} s  ({(i + 1) / (time.monotonic() - t0):.1f} checks/s)", flush=True)
    data = {"fps": stream.fps, "width": size[0], "height": size[1], "checks": checks}
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":"))
    return data


def labels() -> dict[str, dict]:
    with LABELS.open(newline="", encoding="utf-8") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="*", help="video files (default: every clip in night/data/golden/)")
    ap.add_argument("--config", default=str(NIGHT / "config.yaml"))
    ap.add_argument("--detect-only", action="store_true", help="only run detection (fill the cache)")
    ap.add_argument("--refresh", action="store_true", help="run detection again even if cached")
    ap.add_argument("--video", action="store_true", help="write an annotated video per clip")
    ap.add_argument("--tag", default="", help="added to the report folder name")
    args = ap.parse_args()

    cfg = load_config(Path(args.config))
    videos = [Path(v) for v in args.videos] or sorted(GOLDEN.glob("*.mp4"))
    tracks = {}
    for v in videos:
        print(f"[detect] {v.name}", flush=True)
        tracks[v] = detect(v, cfg, refresh=args.refresh)
    if args.detect_only:
        return

    from night.eval_report import write_report
    from night.rules import Rules

    out_dir = OUT / (datetime.now().strftime("%Y%m%d_%H%M%S") + (f"_{args.tag}" if args.tag else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    lab = labels()
    results = []
    for v, data in tracks.items():
        rules = Rules(cfg, (data["width"], data["height"]), use_schedule=False)
        events = []
        for t, raw in data["checks"]:
            events += rules.update(t, boxes_from(raw))
        gid = v.stem.split("_", 1)[0]
        results.append({"video": v, "id": gid, "label": lab.get(gid), "data": data, "events": events})
        if args.video:
            from night.eval_report import annotated_video
            annotated_video(v, data, cfg, out_dir / f"{v.stem}_annotated.mp4")
    write_report(results, cfg, out_dir)
    print(f"\nReport: {(out_dir / 'report.md').relative_to(ROOT)}")


def boxes_from(raw: list) -> list:
    from night.detect_track import Box
    return [Box(c, conf, (x1, y1, x2, y2), tid) for c, conf, x1, y1, x2, y2, tid in raw]


if __name__ == "__main__":
    main()
