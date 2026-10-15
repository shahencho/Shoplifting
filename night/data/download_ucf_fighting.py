r"""Download UCF-Crime Fighting*.mp4 into night/data/ucf_fighting/ (input for shortlist_ucf_fighting.py), within a size budget.

Source: the per-file Hugging Face mirror AllenXeon/ucf_crime (the official Dropbox only has whole multi-GB parts).
Order: the 5 with official fight times (Temporal_Anomaly_Annotation.txt) first, then smallest first, until the
budget is used. All 50 are ~2 GB; the default 1 GB leaves out only the longest recordings.

Run (repo root):
    night\.venv\Scripts\python night/data/download_ucf_fighting.py              # up to 1000 MB
    night\.venv\Scripts\python night/data/download_ucf_fighting.py --budget-mb 300
Files already there count toward the budget and are not downloaded again.
"""
import argparse
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "ucf_fighting"
REPO = "https://huggingface.co/datasets/AllenXeon/ucf_crime"
FOLDER = "Anomaly-Videos-Part-2/Fighting"
ANNOTATED = ["Fighting003_x264.mp4", "Fighting018_x264.mp4", "Fighting033_x264.mp4",
             "Fighting042_x264.mp4", "Fighting047_x264.mp4"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-mb", type=float, default=1000)
    args = ap.parse_args()

    files = requests.get(f"https://huggingface.co/api/datasets/AllenXeon/ucf_crime/tree/main/{FOLDER}", timeout=30).json()
    sizes = {Path(f["path"]).name: f["size"] for f in files if f["path"].endswith(".mp4")}
    order = [n for n in ANNOTATED if n in sizes] + sorted((n for n in sizes if n not in ANNOTATED), key=sizes.get)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    budget, used, got, skipped = args.budget_mb * 1e6, 0, 0, []
    for name in order:
        if used + sizes[name] > budget:
            skipped.append(name)
            continue
        used += sizes[name]
        out = OUT_DIR / name
        if out.exists() and out.stat().st_size == sizes[name]:
            continue
        print(f"{name}  {sizes[name] / 1e6:.1f} MB  (total {used / 1e6:.0f} MB)", flush=True)
        tmp = out.with_suffix(".part")
        with requests.get(f"{REPO}/resolve/main/{FOLDER}/{name}", stream=True, timeout=60) as r:
            r.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        tmp.replace(out)
        got += 1

    print(f"\nDownloaded {got} new, {len(order) - len(skipped)} of {len(order)} in {OUT_DIR} ({used / 1e6:.0f} MB).")
    if skipped:
        print("Left out (over budget): " + ", ".join(skipped))


if __name__ == "__main__":
    main()
