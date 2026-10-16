r"""Download UCF-Crime videos of one category into night/data/ucf_<category>/, within a size budget.

Source: the per-file Hugging Face mirror AllenXeon/ucf_crime (the official Dropbox only has whole multi-GB parts).
Without ids: smallest first until the budget is used. With ids: only those (still within the budget).

Run (repo root):
    night\.venv\Scripts\python night/data/download_ucf.py Fighting                       # up to 500 MB
    night\.venv\Scripts\python night/data/download_ucf.py Stealing 075 072 050 --budget-mb 400
Files already there count toward the budget and are not downloaded again.
"""
import argparse
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
REPO = "https://huggingface.co/datasets/AllenXeon/ucf_crime"
PART = {"Abuse": 1, "Arrest": 1, "Arson": 1, "Assault": 1, "Burglary": 2, "Explosion": 2, "Fighting": 2,
        "RoadAccidents": 3, "Robbery": 3, "Shooting": 3, "Shoplifting": 4, "Stealing": 4, "Vandalism": 4}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("category", choices=sorted(PART))
    ap.add_argument("ids", nargs="*", help="video numbers, e.g. 075 (default: all, smallest first)")
    ap.add_argument("--budget-mb", type=float, default=500)
    args = ap.parse_args()

    folder = f"Anomaly-Videos-Part-{PART[args.category]}/{args.category}"
    files = requests.get(f"https://huggingface.co/api/datasets/AllenXeon/ucf_crime/tree/main/{folder}", timeout=30).json()
    sizes = {Path(f["path"]).name: f["size"] for f in files if f["path"].endswith(".mp4")}
    want = {f"{args.category}{int(i):03d}_x264.mp4" for i in args.ids}
    missing = want - set(sizes)
    if missing:
        print("not in the mirror: " + ", ".join(sorted(missing)))
    order = sorted((n for n in sizes if not want or n in want), key=sizes.get)

    out_dir = HERE / f"ucf_{args.category.lower()}"
    out_dir.mkdir(parents=True, exist_ok=True)
    budget, used, got, skipped = args.budget_mb * 1e6, 0, 0, []
    for name in order:
        if used + sizes[name] > budget:
            skipped.append(name)
            continue
        used += sizes[name]
        out = out_dir / name
        if out.exists() and out.stat().st_size == sizes[name]:
            continue
        print(f"{name}  {sizes[name] / 1e6:.1f} MB  (total {used / 1e6:.0f} MB)", flush=True)
        tmp = out.with_suffix(".part")
        with requests.get(f"{REPO}/resolve/main/{folder}/{name}", stream=True, timeout=60) as r:
            r.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        tmp.replace(out)
        got += 1

    print(f"\nDownloaded {got} new, {len(order) - len(skipped)} of {len(order)} in {out_dir} ({used / 1e6:.0f} MB).")
    if skipped:
        print("Left out (over budget): " + ", ".join(skipped))


if __name__ == "__main__":
    main()
