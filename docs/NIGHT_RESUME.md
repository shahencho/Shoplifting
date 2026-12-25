# Night watch: resume here (handoff 2026-10-16, updated after step 3)

> **Historical handoff (2026-10-16).** Night is on `main` now (the `night-demo` branch is merged and archived) and
> was simplified on 2026-12-25. Current status and how to run: [night/README.md](../night/README.md) and
> [results_night_simplified_2026-12-25.md](results_night_simplified_2026-12-25.md). The text below is kept as it was.

**For Claude in a new session:** read this file first, then `docs/NIGHT_MODULE_PLAN.md` (the plan),
`docs/results_night_step2_2026-10-16.md` (results so far) and `night/README.md` (how to run). Work on branch
**`night-demo`**, code only in `night/` (plan §4 isolation rules). Check `git log --oneline -6` first.

---

## 1. Where we are

| Step (plan §10) | Status |
|---|---|
| 0 Skeleton, venv, YOLO11n person + car + ByteTrack | ✅ done |
| 1 Golden clips | ⚠️ being rebuilt (see §3): only g2 and g5 left |
| 2 Rules + offline test | ✅ built; tuning waits for the new golden set |
| 3 Qwen + Telegram + dashboard | ✅ built and tested on g2 / g5 (see §2b); prompts not tuned yet |
| 4 Negatives (false alarms) | not started |
| 5 Shadow mode on the client camera | not started |

Commits on `night-demo` (not pushed): `547bf19` step 0 · `a6e5d72` UCF downloader · `6a8cb78` step 2 rules ·
`5ef4bef` golden set cleanup + generic downloader · step 3 commit (Qwen + Telegram + dashboard).

## 2. What exists in `night/`

- `run_live.py`: file / RTSP / YouTube → `detect_track.py` (YOLO11n COCO person/car/bus/truck, ByteTrack,
  conf 0.1 into the tracker, `trackers/bytetrack.yaml` keeps a lost track ~10 s) → `rules/` → alerts printed and
  drawn. Live sources follow the 22:00-06:00 schedule; files ignore it.
- `rules/`: `parked.py` (car slots by position, not id), `intrusion.py`, `loitering.py` (20 s near parked cars,
  or 3 s at each of 2 cars, or any ids near one car 20 s), `crowd.py` (≥5 people, 4 below 400 px frame height,
  linked within 1.5 person heights, 70 % of 20 s), `escalation.py` (track-speed spikes near a group; **weak**, see §4).
  Engine + cooldown (120 s) in `rules/__init__.py`; all values in `night/config.yaml` → `rules`.
- `eval_offline.py` + `eval_report.py`: detection cached per clip in `night/outputs/eval/cache/`, rules replayed;
  `report.md`, `events.jsonl`, `--video` annotated video. Expected results from `night/data/golden_clips.csv`.
- Copied from `fire/`, **not wired yet**: `stream.py` (used), `evidence.py` (used for drawing/clips),
  `verify.py` (Qwen), `alerts/telegram.py` (still fire texts and event model).
- `data/download_golden.py` (yt-dlp, video only; YouTube needs `--cookies-from-browser firefox`),
  `data/download_ucf.py <Category> [ids] --budget-mb N` (Hugging Face mirror AllenXeon/ucf_crime, per file),
  `data/shortlist_ucf_fighting.py`.
- Tests: `night\.venv\Scripts\python -m pytest night/tests -q` → 18 passed, 1 skipped.
- Models in `night/models/` (gitignored): `yolo11n.pt` (used), `yolo11s.pt`, `yolo11m.pt` (only for tests).

## 2b. Step 3 (built 2026-10-16)

- `pipeline.py`: hit → `merge_hits` (hits of one check on the same person = one event, most specific rule wins)
  → snapshot + crop (20 % pad) + clip (10 s before, 4 s after) → Qwen: 5 frames over the rule's window (3-20 s;
  ring buffer is now 20 s) + crop, prompt `night/prompts/<rule>.txt`, reason in Armenian. Fast answer first; a
  CONFIRMED / UNCERTAIN is asked again with thinking; a failed thinking call keeps the fast answer.
  `events.py`: CONFIRMED → confirmed ("🚨 Suspicious"), UNCERTAIN / TIMEOUT / ERROR → possible ("⚠️ Possible, please
  check"), NORMAL → normal (dashboard only). Alert sent once verdict + clip are ready.
- `alerts/telegram.py` night texts (hy / en), buttons [Real] [False alarm] (feedback only recorded).
- `runtime.py` + `web/` (copied from fire): dashboard on **:8001**, rule switches, schedule shown, test recordings =
  golden set. `run_live.py` now runs this (old OpenCV window / --save removed; `eval_offline --video` instead).
- `night/.env` + `night/state/telegram.json` copied from fire (same bot; 1 chat linked). Don't run fire.run_live
  with the same token at the same time.
- `eval_offline --qwen` → `qwen.md`. Results on the golden set:
  - g2: loitering 0:42 → CONFIRMED in one run, UNCERTAIN in the live run (Qwen is not deterministic). Alert ~50-100 s
    after the trigger (thinking took 30-94 s).
  - g5: intrusion 0:03 and crowd 0:43 both NORMAL (correct at that moment: the fight starts later). The fight
    itself is still missed: escalation does not fire (problem §4.2).
  - Cost ~$0.005 per hit.
- Live run at camera speed on this laptop dropped to ~2 checks/s while another detection job ran, and the rules
  missed g2 entirely (tracks break). With `--fast` (all checks) it works. On a real camera: one job at a time,
  watch checks/s on the dashboard.
- Open points: thinking latency (maybe thinking only for CONFIRMED, or `reasoning: low`); intrusion fires on any
  person at night (fine for a closed lot, noisy for a public one: switch off per camera).

## 3. Golden set: rules agreed with Shahen

- **Raw fixed-camera recordings only**: no news edit, cuts, zoom, moving / PTZ camera, intro/end cards.
  Text overlays OK. Edited clips are trimmed to a fixed part if the event is inside it, otherwise removed.
- Target: **≥ 3 approved clips per rule** (loitering near cars, crowd gathering, fight / escalation).
  **Shahen approves every clip** before it counts. Negatives (normal footage) stay in step 4.
- Download budget for new material: **500 MB** (380 MB used). Delete what is not picked.

Current golden set (`night/data/golden/`, labels in `golden_clips.csv`):
- g2 Grandview lot break-in (YouTube, raw): loitering caught at 0:42 (thieves inside the truck cab before that,
  no model sees them).
- g5 UCF Fighting027 (outdoor, night): crowd alert 0:43, ~35 s before the fight; escalation does not fire.

Removed (tried first, details in the results doc): g1 news edit, g3 PTZ montage, g4 two police cameras.

### Candidates waiting for Shahen's approval

**Fight / crowd, `night/data/ucf_fighting/` (outdoor, fixed camera per cut check):**

| clip | scene | rules fired (current config) |
|---|---|---|
| 007 | night street outside a pub, time-lapse recording (jumps) | crowd 0:31 |
| 021 | night street, parked cars, group at a car | loitering 0:37 |
| 022 | night, large crowd | crowd 0:23 |
| 030 | night street corner (end card after 62 s) | crowd 0:19, escalation 0:49 |
| 033 | underpass, day | nothing |
| 034 | bus stop, day | loitering at the bus stop (buses as "parked": false-alarm type for step 4) |
| 040 | night narrow street, IR | nothing |
| 043 | day street, 3 parts | loitering 0:52 |
| 044 | outdoor yard, day | escalation 0:23, crowd 0:33 |
| 048 | night crossing | nothing |

**Loitering near cars, `night/data/ucf_stealing/` (15 clips, all fixed camera; 106 has a cut at 28.5 s; 020 cut at 8.6 s):**
night lots / several cars: 075, 072, 100, 089, 026, 097, 081, 060 · night person at a car door: 020, 050, 052,
069, 106 · day lots (car to car): 015, 108.
Detection is cached for 12 of 15; the run was stopped. Cut-check output: `night/outputs/review/stealing_segments.txt`.

## 4. Known problems (honest list)

1. **A thief at or in a car is often hidden** behind or inside it (g2, g1, g3). Person rules only fire when they
   walk away. Possible later signal: movement at a parked car at night (careful: tail lights, headlights).
2. **Escalation by track speed fails on low-res fights**: fighters get a new id every ~1 s (g5: 108 ids in
   128 s) so they never have a speed. Agreed idea (not built): **pixel movement inside the group's area** after
   a group was seen; test first on g5 and the fight candidates (does the fight stand out from calm minutes?).
3. People < ~25 px are not detected (g4); bigger models / image sizes did not help on our clips.
4. CPU: yolo11n ~0.26 s per frame on this laptop (i7-6500U, 2 cores) with nothing else running ≈ 4 checks/s.
   The fire and faces demos (`fire.run_live`, `faces.run_live`) were stopped on 2026-10-16; restart when needed.

## 5. Decisions for step 3 (answered by Shahen: "yes" to defaults)

- **Telegram: reuse fire's bot** for now (copy `TELEGRAM_BOT_TOKEN` and `VLM_*` from `fire/.env` into
  `night/.env`; `night/.env` is gitignored). Separate bot later for a real customer.
- **Qwen: same as fire**: `qwen/qwen3.6-plus` via OpenRouter, thinking off for the first check, a positive answer
  is asked again with thinking before a loud alert (see `fire/config.yaml` → `verify`).
- Plan §7 for Qwen input: 5 frames around the trigger, person / group crop with 20 % padding + one full frame;
  CONFIRMED / UNCERTAIN / NORMAL + confidence + one-line reason in Armenian; one prompt per rule in
  `night/prompts/`; normal cases to name: owner at own car, guard on patrol, taxi driver waiting, friends chatting.
  CONFIRMED and UNCERTAIN → Telegram ("Suspicious" / "Possible, please check"); NORMAL → dashboard only.
- Dashboard: copy `fire/web/`, unlock Intrusion / Loitering / Crowd (/ Escalation) tiles, others "Coming soon".

## 6. Next actions, in order

1. ✅ done: all 15 stealing candidates cached (`night/outputs/eval/20261016_192659_stealcands/report.md`).
   Was: `night\.venv\Scripts\python -m night.eval_offline night/data/ucf_stealing/*.mp4 --tag stealcands`
   (finishes the 3 uncached clips), same for `night/data/ucf_fighting/*.mp4` (already cached).
2. ✅ Review page published (private): https://claude.ai/artifact/AopApTZ7QP7m43htYkQQbY. Shahen's choices are in
   its db, collection `decisions`, one doc per clip id (`Fighting021`, `Stealing026`...): `uses` (loitering / crowd
   / fight), `reject`, `visible` (yes / partly / no), `from` / `to` (trim), `note`. Read them with the ArtifactData
   tool (`list`, collection `decisions`). Frames came from the rules replay `night/outputs/eval/20261016_201840_review`.
   **Next:** once ≥ 3 per rule are approved, add them to `night/data/golden/` + `golden_clips.csv` (id, source,
   time range if trimmed, expected rule) and delete rejected candidates (disk is tight).
3. ✅ step 3 built (§2b). Next for it: run `eval_offline --qwen` on the approved clips once they exist, tune
   the prompts on misses / false alarms.
4. Then test the movement-based escalation on the fight clips; build it only if the fight clearly stands out.
5. Tune rules on the approved set only; rerun the whole golden set; write a results doc
   (`docs/results_night_*.md`), misses included.
6. Step 4 negatives (VIRAT parking lots, UCF Normal, Orbeli night stream) and step 5 shadow mode.

## 7. Practical notes

- Run everything from the repo root with `night\.venv\Scripts\python`. No ffmpeg on this laptop.
- Disk is tight (~10 GB free): keep downloads within the agreed budget, delete what is not used.
- Never edit `src/`, `scripts/`, `benchmarks/`, the theft `config.yaml`, or `fire/` (plan §4).
- Frozen theft benchmarks must not change (`scripts/compare.py` vs `baseline_v1`).
