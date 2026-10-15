# Night Watch Module (parking-lot anomaly detection): Plan

_Created 2026-10-16 · Owner: Shahen Grigoryan · Lives in the `Shoplifting` repo (`C:\Dev_projects\Shoplifting`), runs separately from the theft and fire solutions._

> **For Claude in a new session:** read this file first, then `claude/FIRE_MODULE_PLAN.md` and `claude/REPO_STATUS.md` (or their copies in the repo) for context. Before writing code, **check what already exists in `fire/`** (stream reader, verify, evidence, telegram, web). This module copies from it. Don't assume a file exists; look.

---

## 1. Goal

A new customer wants **night-time alerts** from an outdoor CCTV camera (parking area with cars). The system sends an alarm to the **security guards** when something suspicious happens:

1. **Loitering near cars:** a person stays close to parked cars for too long, or goes car to car (checking doors, breaking in).
2. **Crowd gathering:** a group of about 5+ people standing together for a while (risk that it turns into a fight).

Alert = Telegram message with a photo, a short clip and Qwen's one-line reason (Armenian).

**Out of scope for the MVP:** faces, licence plates, multi-camera, weapons, fall detection, abandoned objects, training any model. The system only flags events for a human to review; it never accuses anyone.

---

## 2. Market research summary (why this is worth building)

| Competitor type | Example | Price | Notes |
|---|---|---|---|
| All-in-one (hardware + software) | Verkada, Avigilon | ~$200–400 per camera per **year** licence + their cameras | expensive, hardware lock-in |
| Software-only on existing cameras | **Surveillant** (surveillant.ai) | $49/mo (1 cam), $149/mo (2 cams), $449/mo (6 cams); yearly ≈ half | closest to us. Custom plain-English prompts only on the $449 plan. Camera must be reachable from the internet; video goes to their cloud |
| Camera-side analytics | Dahua IVS, Hikvision AcuSense | built into camera/NVR | loitering, crowd gathering, fight, fast running; rule-based, many false alarms |

**Surveillant's architecture = ours:** CV model detects people/vehicles → rules (loitering, crowd, zones, schedule) → a vision-language model checks a plain-English description. That is exactly YOLO → trigger → Qwen.

**Our edge in Armenia:** runs on-site (laptop/mini PC on the client's network, no port forwarding), Telegram alerts in Armenian/Russian, local price, local support.

**Anomalies every vendor offers:** intrusion, loitering, crowd gathering. Fight detection is the premium feature.

---

## 3. Anomalies in the demo

| # | Anomaly | Logic | Difficulty |
|---|---|---|---|
| 1 | **Intrusion after hours** | any person inside the zone during the night schedule | very easy, the reliable one |
| 2 | **Loitering near cars** | person near parked cars ≥ 20–30 s total, OR visits ≥ 2 different cars | easy |
| 3 | **Crowd gathering** | cluster of ≥ 5 people (configurable) lasting ≥ 20 s | easy |
| 4 | **Escalation / possible fight** | an existing group + sudden speed spike (people running/scattering) → Qwen: "is this a fight?" | medium |

Dashboard shows weapons, fall, abandoned object, PPE as greyed-out **"Coming soon"** tiles (same style as the fire dashboard).

---

## 4. Isolation rules (same as fire)

1. Code lives only in **`night/`**. Never edit `src/`, `scripts/`, `benchmarks/`, the theft `config.yaml`, or anything in `fire/`.
2. Anything needed from `fire/` or `src/` is **copied** into `night/` and adapted. Duplication is accepted; shared code moves to `common/` later in its own PR.
3. Own config, data, outputs, entry point: `night/config.yaml`, `night/data/`, `night/outputs/`, `python -m night.run_live`.
4. Own venv `night/.venv` from `night/requirements.txt`. Own `night/.gitignore` (`.venv/`, `models/*.pt`, `data/`, `outputs/`, `.env`). Root `.gitignore` is not edited.
5. Branch **`night-demo`**, branched from the current fire/theft branch (check with `git branch -a` which is most up to date; ask Shahen if unclear).
6. Theft baseline must stay unchanged: `scripts/compare.py` vs `baseline_v1` still shows no change.

---

## 5. What to reuse (≈ 80% already exists)

| Piece | Copy from | Change |
|---|---|---|
| Stream reader (RTSP/YouTube/file, reconnect, newest frame only, 10 s ring buffer) | `fire/stream.py` | none |
| Detection: person + car | stock **YOLO11n COCO** (classes 0 person, 2 car, 5 bus, 7 truck) | none, no custom weights |
| Tracking | ByteTrack, as in theft `src/detect_track.py` | copy |
| "Must persist N seconds" logic | `fire/temporal.py` | new conditions |
| Qwen verify (5 frames → CONFIRMED / UNCERTAIN / NORMAL + reason) | `fire/verify.py` (originally `src/vlm.py`) | new prompts per anomaly |
| Evidence snapshot + clip | `fire/evidence.py` | none |
| Telegram bot | `fire/alerts/telegram.py` | new message text |
| Dashboard | `fire/web/` | unlock Intrusion / Loitering / Crowd tiles |

---

## 6. Folder structure

```
night/
├── README.md
├── config.yaml              # zones, schedule, thresholds, cooldowns, VLM, telegram
├── requirements.txt
├── .gitignore
├── stream.py                # copied from fire
├── detect_track.py          # YOLO11n person+car + ByteTrack
├── rules/
│   ├── intrusion.py
│   ├── loitering.py         # near-car time + car-to-car count
│   ├── crowd.py             # clustering of foot points
│   └── escalation.py        # group + speed spike
├── verify.py                # Qwen, prompts in prompts/
├── prompts/                 # one prompt per anomaly
├── evidence.py
├── alerts/telegram.py
├── web/
├── run_live.py              # --source rtsp://... | file | youtube
├── eval_offline.py          # run golden set / folders, report per clip
├── tests/
├── data/
│   ├── golden_clips.csv     # labels for the golden set (see §9)
│   ├── download_golden.py   # yt-dlp downloader for the golden set
│   ├── shortlist_ucf_fighting.py   # ranks UCF-Crime fight clips (group forms before fight)
│   ├── golden/              # downloaded golden clips (gitignored)
│   └── ucf_fighting/        # UCF-Crime Fighting*.mp4 (gitignored)
└── outputs/
```

---

## 7. Rule details (starting values, tune later)

**Common**
- Work on **foot points** (bottom-centre of the person box). Use **person height** as the distance unit, so rules are scale-independent.
- Ignore person boxes smaller than a min height (config, e.g. 25 px) to cut noise at night.
- Optional polygon zone per camera; outside the zone is ignored.
- Schedule: active 22:00–06:00 (config). For offline tests, schedule is ignored.

**Parked cars**
- Detect cars, keep those whose box barely moves over ~30 s as "parked". Refresh once a minute.

**Loitering near cars**
- "Near" = foot point inside the car box enlarged by ×1.3.
- Fire when near-car time for one track ≥ 20 s (sum, not continuous), OR the track has been near ≥ 2 different parked cars.
- Track ID switches will break the timer → also accept "any person near the same car ≥ 20 s" as a fallback.

**Crowd gathering**
- Cluster foot points: two people are linked if distance < 1.5 × average person height (DBSCAN or simple union-find).
- Fire when a cluster with ≥ `min_group` people (default 5; 4 for low-res footage) lasts ≥ 20 s.

**Escalation**
- Per-track speed in person-heights per second. Spike = speed > 3× the scene's median speed, for ≥ 2 people inside/near an active group within 3 s.
- Then Qwen decides fight vs. normal (e.g. people running to catch a bus).

**Qwen**
- 5 frames around the trigger, person/group crop with 20% padding plus one full frame.
- Ask for CONFIRMED / UNCERTAIN / NORMAL + confidence + one-line reason, reason in Armenian.
- Example normal cases to mention in the prompt: owner walking to own car, guard on patrol, taxi driver waiting, friends chatting calmly.
- Timeout 15 s → UNCERTAIN.

**Alert policy**
- CONFIRMED and UNCERTAIN → Telegram (labelled "Suspicious" vs. "Possible, please check").
- NORMAL → dashboard only.
- Cooldown 2 min per track / per group.

---

## 8. Night-time false alarms (the hard part)

Known causes: IR mode makes rain, snow and insects trigger detections; IR images are grey (less detail for Qwen); YOLO misses more people in the dark.

Fixes, cheapest first:
1. **Camera/site:** good IR or white light on the area; camera not pointing at sky/ground; clear lens surroundings.
2. **Camera's own AI:** if the client has Hikvision AcuSense / Dahua WizSense, their person events can be used as a pre-filter (later).
3. **Our rules:** person-only, zones, min box size, persistence, Qwen confirm.
4. **Only if needed:** fine-tune YOLO on the **LLVIP** night pedestrian dataset.

Key metric: **false alarms per camera per night** (target < 2).

---

## 9. Golden test set (manually reviewed by Shahen)

Labels live in `night/data/golden_clips.csv`; download with `python data/download_golden.py`.

| id | Clip | Rule | Expected | Notes |
|---|---|---|---|---|
| g1 | Markham: man trying car doors, https://www.youtube.com/shorts/ycSqBFlarTk | loitering, car-to-car | alert | approved |
| g2 | Grandview: apartment lot break-in, https://www.youtube.com/watch?v=LNA3EOR2W6c | loitering | alert | approved |
| g3 | Winnipeg dealership wheel theft (BIL Security CCTV), https://www.facebook.com/IAmTaiBoogie/videos/1349420495144733/ | loitering at night | alert **within 106 s** | approved. Must alert **before police arrive**; video jumps 10 min at 1:46. Facebook may need `--cookies-from-browser chrome`, or use the BIL Security YouTube copy |
| g4 | Manchester Urmston street brawl (police CCTV), https://www.youtube.com/watch?v=NvYo6CS_i_A | crowd → escalation | alert | approved, **very low quality = stress test**; a miss is informative, not a blocker |
| g5 | TBD: best UCF-Crime Fighting clip where the group forms **before** the fight | crowd gathering → escalation | alert | pick with `shortlist_ucf_fighting.py` (ranks by seconds of group visible before the first movement spike; `MIN_GROUP=4` because UCF is 320×240) |

Not approved: Elk Grove Camaro (news edit, not raw). Pending review: Baltimore fight near Broadway Market (https://www.youtube.com/watch?v=1kHA3W0S-X0), Oakland groups fighting (https://www.youtube.com/watch?v=CsAOh4Brqec).

**Rule for any new test clip:** raw fixed-camera recording only. No news anchor, voice-over, cuts or zoom. Text overlays are OK.

### Negative / false-alarm sets (later)
- VIRAT parking-lot scenes 0401 / 0403 (normal people walking to cars), should stay silent.
- UCF-Crime Normal outdoor night videos.
- Orbeli str. Yerevan live stream (https://www.youtube.com/watch?v=BQY5LAmDEVM) for a few night hours: real false alarms per night.
- Staged on the client's camera: 2 people walking around cars (alert), someone going to own car and leaving (silent), 5–6 people standing together (alert).

---

## 10. Plan

| Step | Work | Done when |
|---|---|---|
| 0 | Branch `night-demo`; `night/` skeleton, venv, `.gitignore`; copy stream/evidence/telegram/verify from `fire/`; move the 3 data scripts into `night/data/` | `run_live.py --source <file>` shows person+car boxes and track IDs |
| 1 | Download golden set g1–g4; run shortlist on UCF Fighting; Shahen picks g5 | 5 clips in `night/data/golden/` |
| 2 | Rules: intrusion, loitering, crowd, escalation; `eval_offline.py` prints per clip which rules fired and when (no Qwen yet) | all 5 golden clips trigger the expected rule; g3 fires before 106 s |
| 3 | Qwen verify with prompts + Telegram + dashboard tiles | alert with photo, clip, Armenian reason reaches Shahen's phone for each golden clip |
| 4 | Negatives: VIRAT + UCF Normal + Orbeli night hours | false alarms per hour/night reported |
| 5 | Shadow mode on the client camera 3–5 nights (alerts only to us) | < 2 false alarms per night, all staged tests caught |

**Report after every run:** per clip, which rule fired, at what second, Qwen verdict + reason, VLM calls, latency. Same honesty as the theft results docs: write down misses and why.

---

## 11. Open questions

- [ ] Client camera: brand, resolution, IR or colour night vision, how far are the cars, is the area lit?
- [ ] On-site laptop/mini PC (setup A) or remote (setup B)? See fire plan §6.
- [ ] Night schedule hours and who receives alerts (language: Armenian / Russian)?
- [ ] Group size threshold: is "5+" the client's number or an example?
- [ ] Fast enough Qwen VL model (target verdict < 10 s), shared question with fire.
- [ ] Written OK for cross-border transfer (frames to Qwen/OpenRouter, clips to Telegram), as in fire §9.

## 12. Sources

- Surveillant: https://surveillant.ai
- Dahua IVS feature list (loitering, crowd gathering, fight, fast running): https://www.dahuasecurity.com/products/discontinued-products/ivs/ivs-ip8000-e-gu1
- UCF-Crime (raw, unedited surveillance, includes Fighting and Stealing): https://www.crcv.ucf.edu/projects/real-world/
- VIRAT (parking-lot surveillance, 1080p): https://viratdata.org
- LLVIP night pedestrian dataset: https://arxiv.org/abs/2108.10831
