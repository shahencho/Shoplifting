# Results: all labelled UCF store videos, Qwen with thinking off (2026-10-03)

Until now the real AI had only seen 8 of the UCF Shoplifting videos (the model comparison in
`theft_demo/outputs/validate/model_comparison.md`). This run covers the other 21 labelled videos, finds out why the
trigger misses thefts, and starts on the 11 long recordings that had never been run.

All runs use the theft demo pipeline (`theft_demo/tools/validate.py`) on cached YOLO tracks, with the config as it
is in `theft_demo/config.yaml` (episode trigger, `pocket_frames: 3`, `per_person.max_calls: 20`).

## Setup and cost

| | |
|---|---|
| Model | `qwen/qwen3.6-plus` via OpenRouter, prompt `prompts/theft_verify.txt` (paza) |
| Thinking | **off** (`--reasoning none`): 0 reasoning tokens in every answer |
| Videos | the 21 labelled UCF videos the AI had not seen (32.6 min, 34 thefts) |
| Calls | 535, all answered (no timeouts or errors), median 3.1 s, slowest 10% over 3.7 s |
| Cost | **$0.254** (about $0.00047 per call). With the earlier thinking-off run on the 8 shortlist videos: $0.30 for all 29 videos |
| Run | `theft_demo/outputs/validate/20261003_015515_ucf21_qwen36plus_thinking_off/` |

## Where the AI answers are kept

From this run on, `validate.py --qwen` keeps every answer in full, so it never has to be paid for again:

- `qwen/<video>/answers.jsonl`: one line per answer: video, check number, person (track id), times, cues, frame
  numbers and crop box, the model, the thinking level, a hash of the prompt, verdict, confidence, the full reason,
  **the raw answer text**, tokens, cost, latency, and `input_sha1` (a hash of the exact frames sent: the same frames
  give the same hash, which is the key for reusing an answer later).
- `qwen/<video>/answers/E001/01.jpg ...`: **the exact JPEGs that were sent** (2,881 for this run).
- `results.json` now also records the model, thinking level and prompt hash of the run.

Earlier runs kept only the verdict and the reason (cut to 400 characters in `results.json`, full in each
`events/E###/event.json`), without the raw answer or token counts.

## 1. Why the trigger misses thefts (free, no AI)

A fresh trigger-only run (`20261003_014851_ucf29_trigger_free`, scripted "perfect AI") on all 29 labelled videos:
the trigger shows the AI the act (a check of the thief with at least 2 of its 5 frames inside the act) for **29 of
43 thefts**: all 9 on the 8 shortlist videos, but only **20 of 34** on the other 21. The 8 shortlist videos were the
easy ones for the trigger, so the model comparison measured the AI only where the trigger already worked.

The 14 misses, from replaying the YOLO tracks through the trigger during each act:

| Cause | Thefts | Videos |
|---|---:|---|
| **YOLO never detects the thief** | 2 | `ucf_010` #1 (boy crouching at a low shelf), `ucf_013` #0 (group of women; label uncertain) |
| **The thief is tracked only in short pieces**: each new track id restarts the 3 s dwell (a person must be tracked for 3 s before their cues count), so the cues during the act are ignored. In 6 of these, hand-to-body or pickup cues did fire during the act | 9 | `ucf_010` #2, `ucf_013` #1, `ucf_017` (fisheye), `ucf_020`, `ucf_022`, `ucf_025` #1, `ucf_045` ×3 (flash mob running out) |
| **The thief was checked around the act, but the frames sent miss it** | 3 | `ucf_007` #0 (checks start just after the act), `ucf_016` (the episode covers the act, 1 of 5 frames inside), `ucf_036` #0 (1 of 5) |

Details per theft: `20261003_014851_ucf29_trigger_free/missed_diagnosis.json`.

### What a shorter dwell would do (free)

Same 29 videos, scripted perfect AI, only `trigger.dwell_seconds` changed (`validate.py --dwell`):

| Dwell | Thefts shown to the AI | Checks | Checks on other people | per minute |
|---|---:|---:|---:|---:|
| 3 s (now) | 29 / 43 | 718 | 537 | 12.6 |
| 1 s | **34 / 43** | 872 (+21%) | 673 | 15.9 |
| 0 s | 35 / 43 | 986 (+37%) | 779 | 18.4 |

Dwell 1 s recovers 5 of the 14 misses (`ucf_007` #0, `ucf_013` #1, `ucf_020`, `ucf_025` #1, `ucf_045` #2) and
loses none. Dwell 0 s adds only one more (`ucf_045` #1, the flash mob) for 13% more checks again, so 1 s is the
better trade. The other 8 need better detection or frame choice, not a shorter dwell. Not adopted: a trigger change
goes through the benchmark procedure first ([benchmarking.md](benchmarking.md)), and every extra check is an extra
AI call.

Runs: `20261003_015726_ucf29_trigger_free_dwell1`, `20261003_020749_ucf29_trigger_free_dwell0`.

## 3. The AI on the 21 videos (thinking off)

| | 21 new videos | 8 shortlist (2026-10-02) | All 29 |
|---|---:|---:|---:|
| Thefts | 34 | 9 | 43 |
| Trigger showed the act to the AI | 18 | 9 | 27 |
| AI said "Likely theft" (CONFIRMED) on the act | 8 | 4 | 12 |
| ...or "Possible theft" (UNCERTAIN) | 9 | 5 | 14 |
| Thief got a Telegram alert | 17 | 7 | 24 |
| Alert video holds ≥ 80% of the act | 11 | 7 | 18 |
| Checks | 535 | 103 | 638 |
| AI called theft on someone else: CONFIRMED / UNCERTAIN | 27 / 90 | 3 / 7 | 30 / 97 |
| Alerts on other people | 83 (153 per hour) | 8 (49 per hour) | 91 (129 per hour) |

- "Trigger showed the act" is 18 here, not 20 as in the free run: once the AI flags a person, they get no more
  checks, so a person flagged before the act is not checked during it (89 checks skipped this way).
- Thieves are alerted more often (24) than the AI called theft on the act (14): in 10 cases the AI flagged the right
  person on frames from just before or after the act.
- "Other people" includes staff, and thieves whose track the label box didn't match, so it is an upper bound.
  Most false alerts come from busy shops: `ucf_004` 12, `ucf_036` 13, `ucf_009` 10, `ucf_020` 8, `ucf_042` 8,
  `ucf_007` 7.
- **"Possible theft" (UNCERTAIN) is most of the false alerts**: 97 of the 127 theft calls on other people.
- For comparison, on the 8 shortlist videos (model comparison, counted by eye) thinking on said theft on the act
  for 7 of 9 thefts against 5 of 9 with thinking off, with about as many theft calls on other people (8 vs 6),
  but each call cost about 13 times more and took about 37 s instead of 3 s.

Per video: `20261003_015515_ucf21_qwen36plus_thinking_off/report.md`.

## 2. The 11 long recordings (in progress)

The UCF Shoplifting videos never run before, 4–37 min each, about 111 min in total: `ucf_003`, `008`, `012`, `014`,
`034`, `040`, `041`, `043`, `044`, `051`, `052`. The 7 not yet in the demo were added to `theft_demo/data/videos.csv`
(local test rows, as the other UCF rows). YOLO is running on them (about 5 h on this laptop's CPU, logs in
`theft_demo/outputs/ucf_eval/precompute_c.log` and `_d.log`). Then a free trigger run gives checks per hour on real
store footage.

Labels added to `theft_demo/data/labels.csv`:

- **Located (4):** `ucf_034` and `ucf_044` from the official UCF act times, checked by eye; `ucf_008` (by eye,
  likely) and `ucf_052` (by eye).
- **Not located (7):** `ucf_003`, `012`, `014`, `040`, `041`, `043`, `051`. Each contains a theft (it is a UCF
  Shoplifting video), but it could not be seen at 320×240 in a quick look (sleight of hand at jewellery and sari
  counters, long busy scenes). Their rows have no times, so every check counts as a false check: an upper bound
  on false checks per hour, and no recall. A person should look at these.

Each located label box was checked against the YOLO tracks: `ucf_034`, `ucf_044` and `ucf_052` match one track
during the act (IoU 0.5–0.7). In `ucf_008` the box is right (the man reaching across the counter), but YOLO never
detects him: he leans in from the top edge of the frame.

### Free trigger run on the 11 long recordings

`20261003_050043_long8_trigger_free`, `20261003_061452_long_012_014_trigger_free`,
`20261003_064603_long_040_trigger_free` (scripted perfect AI, no cost):

| Video | Length | Theft | Trigger showed the act | Checks | On other people | per min |
|---|---:|---|---|---:|---:|---:|
| `ucf_003` | 6.0 min | not located | – | 68 | 68 | 11.3 |
| `ucf_008` | 5.0 min | 2:40–2:54 | no: thief not tracked | 143 | 143 | 28.8 |
| `ucf_034` | 6.6 min | 4:05–4:09 | yes, 3/5 frames | 79 | 78 | 11.8 |
| `ucf_041` | 6.9 min | not located | – | 111 | 111 | 16.2 |
| `ucf_043` | 5.3 min | not located | – | 50 | 50 | 9.5 |
| `ucf_044` | 8.1 min | 6:09–6:15 | yes, 5/5 | 147 | 134 | 16.6 |
| `ucf_051` | 4.0 min | not located | – | 55 | 55 | 13.7 |
| `ucf_052` | 4.2 min | 2:10–2:24 | yes, 4/5 | 40 | 20 | 4.7 |
| `ucf_012` | 13.0 min | not located | – | 151 | 151 | 11.6 |
| `ucf_014` | 37.1 min | not located | – | 790 | 790 | 21.3 |
| `ucf_040` | 15.1 min | not located | – | 402 | 402 | 26.6 |
| **Total** | **111.3 min** | 4 located | **3 / 4** | **2,036** | **2,002** | **18.0 (about 1,080 per hour)** |

**This is the number a store will feel.** Every check is an AI call: about 1,080 calls per hour per camera, about
$0.50 per hour with thinking off. If the AI flags others as often as on the 21 short videos (18% of false checks
became alerts), that is about 190 false alerts per hour. Before a store pilot, the trigger has to send far fewer
checks of people who are just shopping or working. Who these checks are on (staff, other customers) has not
been looked at yet.

The 7 recordings whose theft wasn't located count every check as false, so their rates are an upper bound, but a
theft adds only a few checks to hundreds.

YOLO on these 11 recordings took about 5 h on this laptop's CPU (2 processes, about 0.45 s per frame each).

## 4. Who the false checks are on (free, from the stored runs)

All checks of the free trigger runs above (29 short + 11 long videos): 2,754 checks, of which 2,539 are not of a
labelled thief and 83 show a thief during the act. Analysis: `theft_demo/outputs/validate/20261003_false_checks_analysis/`
(`checks.csv`: one row per check; `sample60_labels.csv`: the sample below).

**A random sample of 60 false checks, classified by eye** (snapshot of the frame, the checked person found by track id):

| Who | Checks | Share |
|---|---:|---:|
| Staff (behind a counter or till, the clerk serving) | 22 | **37%** |
| Customers shopping normally (browsing racks, handling goods at a counter, being served, carrying a child) | 31 | **52%** |
| The thief, at another time than the labelled act | 1 | 2% |
| Unclear (partly out of frame, box not identifiable) | 6 | 10% |

The staff share depends on the store: in the 37-minute `ucf_014`, clerks behind a garment counter are 13 of its 21
sampled checks. Without `ucf_014`, staff are about 23% and customers about 64%.

**Simple trigger rules don't separate them from thieves:**

| Rule (what-if on the same checks) | False checks | Checks showing a thief's act |
|---|---:|---:|
| Only "strong" cues (pickup, or near an object + hand to body) | 53% kept | 35% kept |
| Drop people who stayed on the same spot for most of the last minute (≥ 0.8) | 29% dropped | 42% dropped |
| At most one check per person per 15 s / 30 s / 60 s | −52% / −62% / −68% | −59% / −65% / −71% |

The cues mix is nearly the same (hand to body alone: 45% of false checks, 59% of act checks), thieves stand still
before acting more than others do, and thieves are checked several times while browsing, so limiting checks per
person removes the act check too. Staying put doesn't even identify staff (only half of the staff checks score
≥ 0.8): what marks staff is where they are (behind the counter), not how long.

**Alerting only on "Likely theft" (CONFIRMED)**, from the stored AI answers on the 29 videos: alerts on other people
91 → 29 (−68%, about 129 → 41 per hour of video); thefts alerted 24 → 22 (the thief got a CONFIRMED in 22 of the
24 alerted thefts). An approximation: incident joining could change a little.

## What this means

1. **False checks are the main problem, not the AI.** On real store footage the trigger sends about 1,000 checks per
   hour per camera: about a third staff and half customers doing normal shopping. The trigger's movement cues fire
   on normal shopping, and no rule on cues, standing still or check frequency removes them without removing thefts.
2. **Two levers that don't cost thefts:**
   - **Staff zones per camera**: mark the area behind the counters once per store and don't check people standing
     there (by where their feet are, so a customer reaching over the counter is still checked). About a third of
     the false checks, depending on the store. This fits the plan for a per-store staff description.
   - **Alert only on "Likely theft"**, and show "Possible theft" on the dashboard only: about −68% false alerts for
     2 fewer thefts alerted out of 24. A product decision: "Possible theft" was meant to admit that the AI can be wrong.
3. **Even with both, a busy camera would get roughly 40 false alerts per hour** (about 680 checks per hour after staff
   zones, of which about 6% get a CONFIRMED with thinking off). What remains is customers handling goods, which only
   the verification step can sort out. That is where the store's own marked alerts (the sample library proposal)
   and, later, a model trained on them come in.
4. **The trigger also misses thefts**, mostly because YOLO tracks the thief only in pieces. A 1 s dwell recovers 5
   of the 14 misses on the 21 videos, at 21% more checks.
5. **The 8 shortlist videos were the trigger's easy cases.** Decisions should rest on all 29 labelled videos plus
   the long recordings.
6. The 7 long recordings without a located theft need a person to find the act, to count recall on them.
