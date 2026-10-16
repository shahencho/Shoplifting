"""Night watch entry point. Step 2 (plan §10): camera / file -> YOLO11n person + car -> ByteTrack -> rules,
alerts printed and drawn (no Qwen / Telegram yet).

Usage (from the repo root, with the night venv):
    night\\.venv\\Scripts\\python -m night.run_live --source night/data/golden/g1_markham_car_doors.mp4
    night\\.venv\\Scripts\\python -m night.run_live --source "rtsp://user:pass@192.168.1.64:554/Streaming/Channels/102"
    night\\.venv\\Scripts\\python -m night.run_live --source "https://www.youtube.com/watch?v=BQY5LAmDEVM"

--source: a video file (played at camera speed unless --fast; "x.mp4#t=1:30" starts later), any stream URL or a
          YouTube link. --no-show: no window (console only). --save: annotated video to night/outputs/live/.
Live sources follow the rules' schedule (config rules.schedule); files ignore it. Qwen, Telegram, dashboard: step 3.
"""
from __future__ import annotations

import argparse
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import yaml

NIGHT = Path(__file__).resolve().parent
ROOT = NIGHT.parent


def load_config(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="video file, stream URL or YouTube link")
    ap.add_argument("--config", default=str(NIGHT / "config.yaml"))
    ap.add_argument("--no-show", action="store_true", help="no window, console only")
    ap.add_argument("--save", action="store_true", help="write the annotated video to night/outputs/live/")
    ap.add_argument("--fast", action="store_true", help="files: process as fast as possible instead of camera speed")
    args = ap.parse_args()

    import cv2

    from night.detect_track import DetectTrack
    from night.evidence import draw_boxes, video_writer
    from night.rules import Rules
    from night.stream import Stream, is_file, split_start

    cfg = load_config(Path(args.config))
    m, s = cfg["model"], cfg["stream"]
    det = DetectTrack(str(ROOT / m["weights"]), str(ROOT / m["tracker"]), conf=m["conf"], imgsz=m["imgsz"],
                      device=m["device"], min_person_h=m["min_person_h"])
    stream = Stream(args.source, max_height=s["max_height"], buffer_s=s["buffer_s"], buffer_fps=s["buffer_fps"],
                    reconnect_backoff_s=s["reconnect_backoff_s"], realtime=not args.fast, max_lag_s=s["max_lag_s"])
    name = Path(split_start(args.source)[0]).stem if is_file(args.source) else "camera"
    checks = cfg["checks_per_s"]

    writer, out_path, rules, alerts = None, None, None, []
    seen: dict[str, set[int]] = {}                   # class -> track ids seen so far
    n, t_wall, last_print = 0, time.monotonic(), -1e9
    print(f"[night] {args.source}  model {m['weights']} @ {m['imgsz']}  {checks} checks/s"
          + ("  (file: schedule ignored)" if stream.live is False else ""), flush=True)
    try:
        for idx, t, frame in stream.frames(checks_per_s=checks):
            boxes = det.step(frame)
            n += 1
            if rules is None:      # files: schedule ignored, like the offline tests
                rules = Rules(cfg, (frame.shape[1], frame.shape[0]), use_schedule=stream.live)
            for h in rules.update(t, boxes):
                alerts.append(h)
                print(f"[{t:7.1f} s] ALERT {h.rule}: {h.detail}", flush=True)
            for b in boxes:
                if b.tid is not None:
                    seen.setdefault(b.cls, set()).add(b.tid)
            img = draw_boxes(frame, boxes)
            cv2.putText(img, f"{t:6.1f} s", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            for i, h in enumerate([h for h in alerts if t - h.t < 5][-3:]):
                cv2.putText(img, f"ALERT {h.rule}: {h.detail}"[:90], (8, 48 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (0, 0, 255), 2, cv2.LINE_AA)
            if args.save:
                if writer is None:
                    out_dir = NIGHT / "outputs" / "live"
                    out_dir.mkdir(parents=True, exist_ok=True)
                    out_path = out_dir / f"{name}_{datetime.now():%Y%m%d_%H%M%S}.mp4"
                    writer = video_writer(out_path, checks, (img.shape[1], img.shape[0]))
                writer.write(img)
            if not args.no_show:
                cv2.imshow("night watch", img)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
            if t - last_print >= 5:
                now = Counter(b.cls for b in boxes)
                print(f"[{t:7.1f} s] now: " + (", ".join(f"{c} {k}" for c, k in sorted(now.items())) or "nothing")
                      + f"  | {n / (time.monotonic() - t_wall):.1f} checks/s", flush=True)
                last_print = t
    except KeyboardInterrupt:
        pass
    finally:
        stream.close()
        if writer is not None:
            writer.release()
        if not args.no_show:
            cv2.destroyAllWindows()

    print(f"\nChecks: {n}  skipped (behind camera speed): {stream.dropped}  "
          + "  ".join(f"{c} ids: {len(ids)}" for c, ids in sorted(seen.items())))
    print(f"Alerts: {len(alerts)}  " + "  ".join(f"{h.rule} {h.t:.0f}s" for h in alerts))
    if out_path:
        print(f"Saved: {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
