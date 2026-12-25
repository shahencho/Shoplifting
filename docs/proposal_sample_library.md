# Proposal: a sample library, so every check we run becomes reusable, labelled data

**Status:** open for discussion. Nothing is implemented yet.
**Date:** 2026-10-03
**Scope:** shoplifting by customers only. No other crime types (UCF-Crime's Stealing, Robbery, Vandalism, etc.), no other gestures, and no new public datasets for now. The library holds the store-theft footage we already have: real store CCTV (UCF Shoplifting, YouTube, store sim, later the pilot store) and staged theft (MNNIT, Zenodo), flagged as staged.

## Goal

Veesion's advantage is not a clever model. It is a loop: camera → alert → store staff mark the alert as real or false → the marked alerts become training data → a better model. They have run that loop in 6,000+ stores for 8 years.

We can't copy their data, but we can build the same loop now, before the store's CCTV arrives. Then every test we run, and later every alert in the store, adds to one labelled collection that a model can be trained on. This proposal is about that collection. It needs no AI calls.

## What we have today (counted 2026-10-03)

We already save almost everything, but in about 45 run folders, in 3 different formats, with nothing linking them:

| Where | What one record holds | How much |
|---|---|---|
| `theft_demo/outputs/validate/*/results.json` (14 runs) | one check: person, cues, the 5–8 crops the AI saw (`qwen.jpg`), a clip, the AI verdict and reason, and whether it is the labelled thief inside the act | about 790 distinct checks on 34 labelled videos: about 94 show the thief during the act, 110 the thief at other moments, 585 other people. 107 checks have answers from 6 models plus reruns (about 755 answers) |
| `theft_demo/outputs/live/*/events.jsonl` (30 runs) | the same, from the dashboard, plus a `feedback` field (real/false button), almost always empty | 241 checks, 186 AI answers, on the 3 demo videos |
| `outputs/`, `benchmarks/baseline_v1/results/` (`src/` pipeline) | one check: frame numbers, crop box, verdict, reason, raw answer, cost. Crops are saved only for dry runs, but can be cut again from the video | about 500 answers with reruns (MNNIT, YouTube raw, Zenodo dry runs) |
| `outputs/store_sim/` | the same, on long store videos | 342 AI answers on 35 min of store video. **132 alarms that nobody has marked as real or false yet** |
| `theft_demo/data/labels.csv` | a theft: act start/end, the thief's box, a note | 46 thefts |
| `~/Downloads/review_verdicts.csv` | your OK / Not OK from `review.py` | 33 items, one run, outside the project |
| findings | `docs/results_*.md`, `benchmarks/*/README.md`, `outputs/validate/model_comparison.md`, `data/README.md`, notes in chat | spread over about 10 places |

What's missing:

- **No cache.** The same check sent to the same model is paid for again in every run. `run_store_sim.py` reuses answers only within its own run folder.
- **No single list of samples.** A check from a `validate` run and the same check from a live run aren't recognised as the same sample.
- **Human answers are lost.** `review.py` exports to the browser's download folder, and the dashboard's real/false button stays inside one live run.
- **No log of what we tried and what we learned.**

## Proposal

### 1. One local library: `data/library/` (gitignored, like all data)

```
data/library/
  library.sqlite         the index (tables below)
  media/<sample_id>/
    frames.jpg           exactly what the AI saw
    frames/00.jpg ...    the separate crops (for training)
    clip.mp4             the clip around the check
    track.json           the person's YOLO boxes and pose keypoints during the episode
```

**A sample is one check:** one person, one episode, in one video. Its id is a hash of the video file, the frame numbers and the crop box. The same input gets the same id in every run, whichever tool made it.

| Table | One row per | Main fields |
|---|---|---|
| `videos` | recording | id, source (ucf / youtube / mnnit / zenodo / store), **real or staged**, store and camera, licence, split group |
| `samples` | check | id, video, time, track id, cues, frame numbers, crop box, trigger settings |
| `truth` | sample | `theft_act` / `thief_other_time` / `other_person` / `normal_clip` / `unknown`, and how it was derived (labels.csv, clip label, by eye) |
| `ai_verdicts` | AI answer | sample, model, prompt version, thinking level, verdict, confidence, reason, raw answer, cost, latency, run, time |
| `reviews` | human answer | sample, who, real / false (or OK / Not OK), note, time |
| `runs` | run | tool, date, git commit, config, dataset, summary metrics, cost, link to the finding |

Truth, AI answers and human answers are kept apart and never overwritten. That way we can always ask questions like "when a person checked, how often was the AI right?" or "which model agrees with the labels most?".

Size: about 0.3–1 MB per sample, so 1,000 samples is under 1 GB.

### 2. Reuse AI answers (a cache)

Before calling the AI, the tools look up (sample, model, prompt, thinking level). If an answer exists, they reuse it for free and at once. `--fresh` forces a new call, which is added next to the old one rather than replacing it.

This also makes comparisons cleaner. When we change the trigger, unchanged checks keep their old answer, so only the checks that really changed can flip, and the AI's run-to-run noise stops hiding the effect. The frozen benchmark folders are not touched.

### 3. Import what we have (no AI calls)

`tools/library_import.py` reads the 3 run formats, `labels.csv` and the review CSV into the library. Crops that weren't saved are cut again from the video using the stored frame numbers and crop box. It can be rerun safely, and adds nothing twice.

### 4. Every new run writes to the library

- `validate.py`, `run_pipeline.py` and the live demo add each check as it is decided.
- `review.py` writes its OK / Not OK answers straight into the library, not to Downloads.
- The dashboard's real/false button is stored in the library as well.

`theft_demo` stays separate from `src/`. It gets its own small copy of the library writer, the same way it has its own copy of `trigger.py`.

### 5. A findings log: `docs/experiments.md`

One row per test: date, question, run(s), result, decision. It is backfilled from the existing results docs. Each `runs` row links to its row here.

### 6. Export for training

`tools/library_export.py` writes a manifest (one row per sample: media path, label, where the label came from, split) for any model to read:

- **label priority:** truth > human review > AI answer (above a confidence threshold). AI-only labels are never used in a test set.
- **split by group** (video, store and camera, recording day), never at random per clip. That random split is what made the public projects score 97–100%.
- staged samples may be used for training, never for the test. The test is real store CCTV only.

## The way to something Veesion-like, in the store only

### Phase A: now, no AI cost

1. **Build the library**: points 1–6 above, importing every store-theft run we have.
2. **Mark what we have already paid for:**
   - **the 132 store sim alarms**, real or false. The review page exists (`outputs/store_sim/episode_qwen3.6-plus_paza/review.html`). This gives the first real list of what false alarms look like in a store, and it is the same job store staff will do later, so we test that workflow on ourselves first.
   - the UCF checks the labels can't decide automatically: the thief at other moments, and thieves YOLO gave a new track id to.
3. **Make real store footage the yardstick.** The next baseline (`baseline_v2`) adds the 34 labelled UCF videos (`validate`) and the store sim to YouTube raw, and decisions follow these real store sets. `baseline_v1` stays frozen as it is. MNNIT (staged at a lab table) stays as a secondary regression check.
4. **Get ready for the store's footage:**
   - store recordings go into the library on our machine only (§7)
   - every Telegram alert gets two buttons, real / false, and the answers go to `reviews`
   - a per-store description of the staff in the prompt, so staff aren't mistaken for thieves
   - ask the store for what is listed below
5. **Optional: the cheap model test**, using only data we already have: a frozen pretrained video model (VideoMAE) and/or the pose tracks → a small classifier, trained on the staged thefts (MNNIT, Zenodo) and tested on the real UCF thefts. The question is whether it can rank checks well enough that the AI gets far fewer calls without missing thefts. If it can't, the own-model route waits for the store's data.

**Not now:** other crime types, other gestures, and new public datasets (Shop DataSet, PoseLift, Silentvision's clips). In real store footage we have about 35 thefts (about 94 checks that show the act). That's enough to measure with, and the store's own footage is what will make training worthwhile.

### Phase B: when the store's CCTV arrives

1. A trigger dry run over whole days gives false checks per hour for each camera, for free. The trigger is then tuned to the store's cameras.
2. The AI checks what the trigger sends. **Store staff mark each Telegram alert as real or false**, and the answers go to `reviews`. This is Veesion's loop. Per PROJECT_PLAN §7, store footage stays on our machines, and the AI is local or EU-hosted.
3. The store's known thefts are labelled by hand (act + box), as with UCF.
4. The store's thefts and normal hours become the main benchmark set.

### Phase C: our own model, from the store's data

1. Once the library holds enough marked alerts from the store (as a rough guide, a few hundred false alarms and a few dozen real thefts), train a small model (pose or video) on them, plus UCF and the staged thefts. AI answers can serve as extra soft labels (the model learns from the AI's judgement), which gives many labels without human time.
2. Use it as a **filter in front of the AI**: it scores every check, and only uncertain ones go to the AI. That cuts cost and the current 30–90 s wait.
3. Retrain regularly from newly marked alerts. Every new model goes through the frozen benchmarks before it is adopted.

### What to ask the store for

| What | Why |
|---|---|
| whole days of recording from each camera, normal days (no theft needed) | false alarms per hour, the number the store will feel; the store's own hard negatives |
| any theft they know of: date, time, camera | real thefts in this store are worth more than any public set; they become the test set |
| the camera list: position, resolution, fps, recorder model | how we get footage (export or a live stream) and how the trigger must be tuned |
| what staff wear (uniform, badge) | so the AI can tell staff from customers |
| written permission, and where footage may be processed | §7 |

### What this needs

| Need | Notes |
|---|---|
| Disk | under 1 GB per 1,000 samples |
| GPU | only for the optional test (A5, a free Kaggle/Colab T4 is enough) and Phase C. Live use in a store needs a GPU anyway, for YOLO |
| Labelling time | the biggest cost. The library keeps it from being wasted |
| Staff feedback | real/false buttons in Telegram, Phase B |
| Data law | store footage local or EU only (§7) |

**An honest limit:** Veesion learned from millions of marked alerts. With tens of real thefts we won't match their recall. A realistic first target is to learn the store's own false alarms and cut AI calls and waiting time, and the library is what makes that possible.

## Decisions needed

1. Library at `data/library/` (gitignored), store theft only, staged footage flagged? Proposed: yes.
2. Cache on by default in `validate.py` and `run_pipeline.py`, with `--fresh` to force new calls? Proposed: yes.
3. `baseline_v2` decided on real store footage (UCF, YouTube raw, store sim), with MNNIT as a secondary check? Proposed: yes.
4. Start with Phase A1 and A2 (the library and marking the 132 store sim alarms)?
