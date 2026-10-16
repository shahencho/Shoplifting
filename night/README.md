# Night watch (parking-lot anomalies) demo

Separate from the theft and fire solutions: own venv, config, data and outputs. Plan: [docs/NIGHT_MODULE_PLAN.md](../docs/NIGHT_MODULE_PLAN.md).

```
camera -> YOLO11n person + car + ByteTrack (5 checks/s) -> rules (intrusion, loitering, crowd, escalation) -> Qwen -> Telegram + dashboard
```

**Status: step 2** (plan §10): boxes, track ids and the four rules (alerts printed and drawn). Qwen / Telegram /
dashboard come in step 3: `verify.py` and `alerts/` are copied from `fire/` but not used yet.

| Rule | File | Fires when (defaults in `night/config.yaml` → `rules`) |
|---|---|---|
| Intrusion | `rules/intrusion.py` | a person in the zone for 3 s (live: only 22:00-06:00) |
| Loitering near cars | `rules/loitering.py` | one track near parked cars 20 s in total, or 3 s at each of 2 cars; or any ids near one car 20 s |
| Crowd gathering | `rules/crowd.py` | >= 5 people (4 below 400 px frame height) within 1.5 person heights, 70 % of 20 s |
| Escalation | `rules/escalation.py` | >= 2 people in / near a group of >= 4 suddenly faster than 3x the scene median (>= 1 h/s) |

Parked cars (`rules/parked.py`) are tracked by position, not track id. Distances are in person heights.
Cooldown 2 min per track / car (intrusion, crowd, escalation: per camera).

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

## Offline test (golden set)

```powershell
night\.venv\Scripts\python -m night.eval_offline                       # every clip in night/data/golden/
night\.venv\Scripts\python -m night.eval_offline night/data/golden/g2_grandview_lot_breakin.mp4 --video
```

Detection runs once per clip (cached in `night/outputs/eval/cache/`); changing `rules` in the config replays in
seconds. `night/outputs/eval/<time>/report.md`: per clip expected rule, CAUGHT / MISS / LATE, first alert per
rule and every alert; `--video` adds an annotated video (people with near-car time and speed, parked cars "P<id>"
with people-near time, the biggest group, alerts).

## Tests

```powershell
night\.venv\Scripts\python -m pytest night/tests -q
```
