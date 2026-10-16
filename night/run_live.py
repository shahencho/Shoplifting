"""Night watch entry point (plan §10 step 3): camera -> YOLO11n + ByteTrack -> rules -> Qwen -> Telegram, with the
dashboard. Adapted from fire/run_live.py.

Usage (from the repo root, with the night venv):
    night\\.venv\\Scripts\\python -m night.run_live                       # dashboard on :8001, camera from the setup screens
    night\\.venv\\Scripts\\python -m night.run_live --source night/data/golden/g2_grandview_lot_breakin.mp4
    night\\.venv\\Scripts\\python -m night.run_live --source "rtsp://user:pass@192.168.1.64:554/Streaming/Channels/102" --no-web

--source: a video file (played at camera speed unless --fast; "x.mp4#t=1:30" starts later), any stream URL or a
          YouTube link. Without it the camera saved in the dashboard setup is used.
--no-web: console only; --no-qwen: every hit is an unverified alert (no API calls).
Live sources follow the rules' schedule (config rules.schedule, 22:00-06:00); files ignore it.
Secrets in night/.env: VLM_API_KEY, TELEGRAM_BOT_TOKEN, DEMO_USER / DEMO_PASSWORD. NIGHT_QWEN=off works like --no-qwen.
The demo shares fire's Telegram bot: don't run fire.run_live with the same token at the same time (only one
process can poll a bot).
Output: night/outputs/live/<camera>_<time>/events/E001/ (snapshot, crop, clip, event.json) + events.jsonl
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import yaml
from dotenv import load_dotenv

NIGHT = Path(__file__).resolve().parent
ROOT = NIGHT.parent


def load_config(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def qwen_enabled(no_qwen_flag: bool) -> bool:
    """Qwen runs unless --no-qwen is given or night/.env says NIGHT_QWEN=off."""
    return not no_qwen_flag and os.getenv("NIGHT_QWEN", "on").strip().lower() not in ("off", "0", "false", "no")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")     # Qwen's Armenian reasons on a cp1252 console
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", help="video file, stream URL or YouTube link (default: the saved camera)")
    ap.add_argument("--name", help="camera name shown in alerts (default: from the source)")
    ap.add_argument("--config", default=str(NIGHT / "config.yaml"))
    ap.add_argument("--no-web", action="store_true", help="console only, no dashboard")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--no-qwen", action="store_true", help="skip Qwen: every hit is an unverified alert")
    ap.add_argument("--fast", action="store_true", help="files: process as fast as possible instead of camera speed")
    args = ap.parse_args()

    load_dotenv(NIGHT / ".env")
    use_qwen = qwen_enabled(args.no_qwen)
    from night.alerts.telegram import from_env
    from night.runtime import Runtime
    from night.stream import is_file, split_start

    cfg = load_config(Path(args.config))
    source, name = args.source, args.name
    if source and is_file(source):
        name = name or Path(split_start(source)[0]).stem
    elif source:
        name = name or "camera"

    rt = Runtime(cfg, use_qwen=use_qwen, realtime_files=not args.fast)
    rt.name_override = name
    rt.telegram = from_env(cfg, camera=lambda: rt.camera_name)
    if rt.telegram:
        rt.notifier = rt.telegram
        rt.telegram.on_feedback = rt.feedback_uid       # [Real] / [False alarm] under an alert
        rt.telegram.start_linking()
        print(f"[telegram] bot {rt.telegram.link}  linked: {[c['name'] for c in rt.telegram.chats] or 'nobody yet'}")
    sc = cfg["rules"].get("schedule") or {}
    print(f"Qwen: {cfg['verify']['model'] if use_qwen else 'off'} (timeout {cfg['verify']['timeout_s']} s)  rules: "
          + ", ".join(f"{k} {'on' if v else 'off'}" for k, v in rt.enabled.items())
          + (f"  schedule (cameras): {sc['start']}-{sc['end']}" if sc.get("enabled", True) else "  schedule off"))
    rt.start(source)

    if args.no_web:
        try:
            while rt.running:
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        rt.stop()
    else:
        import uvicorn

        from night.web.app import create_app

        class Server(uvicorn.Server):
            def handle_exit(self, sig, frame):
                rt.closing = True               # ends live-view streams at Ctrl+C, before uvicorn waits for them
                super().handle_exit(sig, frame)

        print(f"Dashboard: http://localhost:{args.port}  (same network: http://<this-computer-ip>:{args.port})")
        try:
            Server(uvicorn.Config(create_app(rt), host=args.host, port=args.port, log_level="warning",
                                  timeout_graceful_shutdown=2)).run()
        except KeyboardInterrupt:
            pass
        rt.closing = True
        print("\nStopping...", flush=True)
        rt.stop()

    if rt.telegram:
        rt.telegram.flush(timeout=10)          # finish an alert being sent, but don't hang
    if rt.pipeline:
        evs = rt.pipeline.events
        print(f"\nEvents: {len(evs)}  " + "  ".join(f"E{e.n} {e.rule} t={e.t:.0f}s {e.state}" for e in evs))
        print(f"Saved: {rt.out_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
