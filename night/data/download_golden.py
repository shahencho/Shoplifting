r"""Download the golden review clips listed in golden_clips.csv.

Run from the repo root with the night venv (yt-dlp is in night/requirements.txt):
    night\.venv\Scripts\python night/data/download_golden.py                   # every row with a URL
    night\.venv\Scripts\python night/data/download_golden.py g1 g4             # only these ids
    night\.venv\Scripts\python night/data/download_golden.py g4 --cookies-from-browser firefox   # age-gated videos

Clips land in night/data/golden/<id>_<name>.mp4, video only (no audio: the rules and Qwen never use it, and
merging audio would need ffmpeg). Rows without a URL and clips already downloaded are skipped.
Any extra --option is passed to yt-dlp as is.
"""
import csv
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CSV_PATH = HERE / "golden_clips.csv"
OUT_DIR = HERE / "golden"


def download(row: dict, extra: list[str]) -> bool:
    out = OUT_DIR / f"{row['id']}_{row['name']}.mp4"
    if out.exists():
        print(f"\n[{row['id']}] already there: {out.name}")
        return True
    cmd = [
        sys.executable, "-m", "yt_dlp",
        # best single video stream up to 1080p, mp4 preferred (keeps the original camera quality)
        "-f", "bv*[height<=1080][ext=mp4]/b[height<=1080][ext=mp4]/bv*[height<=1080]/b",
        "--no-playlist",
        "-o", str(out),
    ]
    if shutil.which("node"):
        cmd += ["--js-runtimes", "node"]     # YouTube needs a JS runtime for most formats
    print(f"\n[{row['id']}] {row['name']}\n  {row['url']}")
    return subprocess.run(cmd + extra + [row["url"]]).returncode == 0 and out.exists()


def main() -> None:
    ids = [a for a in sys.argv[1:] if re.fullmatch(r"g\d+", a)]
    extra = [a for a in sys.argv[1:] if a not in ids]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["url"].strip() and (not ids or r["id"] in ids)]

    failed = [r["id"] for r in rows if not download(r, extra)]

    print("\n=== Summary ===")
    print(f"downloaded: {len(rows) - len(failed)}/{len(rows)}")
    if failed:
        print("failed:", ", ".join(failed))
        print("Age-gated or rate-limited (HTTP 429): retry later with  --cookies-from-browser firefox  (Chrome locks its")
        print("cookies while open on Windows), or download by hand and put it in night/data/golden/<id>_<name>.mp4.")


if __name__ == "__main__":
    main()
