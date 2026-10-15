# Night watch (parking-lot anomalies) demo

Separate from the theft and fire solutions: own venv, config, data and outputs. Plan: [docs/NIGHT_MODULE_PLAN.md](../docs/NIGHT_MODULE_PLAN.md).

```
camera -> YOLO11n person + car + ByteTrack (5 checks/s) -> rules (intrusion, loitering, crowd, escalation) -> Qwen -> Telegram + dashboard
```

**Status: step 0** (plan §10): boxes and track ids on a file or stream. Rules come in step 2, Qwen / Telegram / dashboard in step 3.
`stream.py`, `evidence.py`, `verify.py` and `alerts/` are copied from `fire/` (only imports and paths changed so far).

All commands run from the **repo root**.

## Setup (once)

```powershell
python -m venv night/.venv
night\.venv\Scripts\python -m pip install -r night/requirements.txt
copy yolo11n.pt night\models\yolo11n.pt          # stock COCO weights (or let ultralytics download yolo11n.pt)
```

Models: only **YOLO11n COCO** (person 0, car 2, bus 5, truck 7) with Ultralytics' built-in ByteTrack
(`night/trackers/bytetrack.yaml`: defaults, but a lost track is kept ~10 s). No custom weights, no pose model.

## Golden clips

```powershell
night\.venv\Scripts\python night/data/download_golden.py                                  # g1-g4 -> night/data/golden/
night\.venv\Scripts\python night/data/download_golden.py g4 --cookies-from-browser firefox  # YouTube "not a bot" / age check
```

Labels: `night/data/golden_clips.csv`. g5 is picked from UCF-Crime Fighting clips:

```powershell
night\.venv\Scripts\python night/data/download_ucf_fighting.py          # -> night/data/ucf_fighting/, max 1000 MB (--budget-mb)
night\.venv\Scripts\python night/data/shortlist_ucf_fighting.py         # ranks them, -> night/data/ucf_shortlist/
```

## Run

```powershell
night\.venv\Scripts\python -m night.run_live --source night/data/golden/g1_markham_car_doors.mp4
night\.venv\Scripts\python -m night.run_live --source night/data/golden/g3_winnipeg_dealership_wheels.mp4 --fast --no-show --save
night\.venv\Scripts\python -m night.run_live --source "rtsp://user:pass@192.168.1.64:554/Streaming/Channels/102"
```

`--fast`: files as fast as possible (default: camera speed, skipping checks when behind). `--no-show`: no window
(`q` / Esc closes it). `--save`: annotated video to `night/outputs/live/`.

## Tests

```powershell
night\.venv\Scripts\python -m pytest night/tests -q
```
