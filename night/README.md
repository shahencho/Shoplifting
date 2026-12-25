# Night watch (parking-lot anomalies) demo

Separate from the theft and fire solutions: own venv, config, data and outputs. Plan: [docs/NIGHT_MODULE_PLAN.md](../docs/NIGHT_MODULE_PLAN.md).

```
camera -> YOLO11n person + car + ByteTrack (5 checks/s) -> rules (intrusion, loitering, crowd, escalation) -> Qwen -> Telegram + dashboard
```

**Status: step 3** (plan §10): the four rules, Qwen check of every hit, Telegram alerts and the dashboard.

Every hit -> evidence (snapshot, crop, clip) -> Qwen (`qwen/qwen3.6-plus`, same as fire): 5 frames over the rule's
window + a crop with 20 % padding, one prompt per rule in `night/prompts/`, reason in Armenian. Fast answer first
(thinking off); a CONFIRMED / UNCERTAIN is asked once more with thinking before anything is sent.
CONFIRMED -> Telegram "🚨 Suspicious", UNCERTAIN / timeout / error -> "⚠️ Possible, please check", NORMAL ->
dashboard only. Hits of one check on the same person are one event (most specific rule wins).
Code: `pipeline.py` (flow), `events.py` (states), `verify.py`, `alerts/telegram.py`, `runtime.py` + `web/` (dashboard).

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
night\.venv\Scripts\python night/data/download_ucf.py Fighting          # -> night/data/ucf_fighting/, max 500 MB (--budget-mb)
night\.venv\Scripts\python night/data/shortlist_ucf_fighting.py         # ranks them, -> night/data/ucf_shortlist/
```

## Run

Secrets in `night/.env` (gitignored): `VLM_API_URL`, `VLM_API_KEY`, `TELEGRAM_BOT_TOKEN`, `DEMO_USER`, `DEMO_PASSWORD`.
Night has its own bot (@NightWatchalArarmBot); the Qwen key is fire's. Only one process can poll a bot, so don't run
`night.run_live` on the laptop while night-demo runs on the droplet. Linked chats: `night/state/telegram.json`.

```powershell
night\.venv\Scripts\python -m night.run_live                       # dashboard http://localhost:8001, camera from Settings
night\.venv\Scripts\python -m night.run_live --source night/data/golden/g2_grandview_lot_breakin.mp4 --fast
night\.venv\Scripts\python -m night.run_live --source "rtsp://user:pass@192.168.1.64:554/Streaming/Channels/102" --no-web
```

`--fast`: files as fast as possible (default: camera speed, skipping checks when behind; on this laptop that drops
checks and can break the rules). `--no-web`: console only. `--no-qwen` (or `NIGHT_QWEN=off` in `night/.env`): every
hit is an unverified alert. Cameras follow the schedule (22:00-06:00); files ignore it.
Output: `night/outputs/live/<camera>_<time>/events/E001/` (snapshot, crop, clip, event.json) + `events.jsonl`.

## Offline test (golden set)

```powershell
night\.venv\Scripts\python -m night.eval_offline                       # every clip in night/data/golden/
night\.venv\Scripts\python -m night.eval_offline night/data/golden/g2_grandview_lot_breakin.mp4 --video
night\.venv\Scripts\python -m night.eval_offline --qwen                # + Qwen on every hit -> qwen.md (API cost ~$0.005/hit)
```

Detection runs once per clip (cached in `night/outputs/eval/cache/`); changing `rules` in the config replays in
seconds. `night/outputs/eval/<time>/report.md`: per clip expected rule, CAUGHT / MISS / LATE, first alert per
rule and every alert; `--video` adds an annotated video (people with near-car time and speed, parked cars "P<id>"
with people-near time, the biggest group, alerts). `--qwen` replays each clip through the full pipeline with the
cached detections (Qwen latency replayed in video time) and writes `qwen.md` (fast + final verdict, state, sent,
latency, cost, reason) and the evidence per event; `--telegram` also sends the alerts.

## Tests

```powershell
night\.venv\Scripts\python -m pytest night/tests -q
```
