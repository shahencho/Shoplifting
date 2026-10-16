# Night watch, step 2: rules on the golden set (2026-10-16)

Plan: [NIGHT_MODULE_PLAN.md](NIGHT_MODULE_PLAN.md) §10 step 2. Rules only: no Qwen, schedule ignored (offline).
Detection: stock YOLO11n COCO @ 640, ByteTrack (conf 0.1 into the tracker, track kept ~10 s), 5 checks/s, CPU laptop.
Command: `night\.venv\Scripts\python -m night.eval_offline --tag golden` (rules config in `night/config.yaml`).

## Result

| clip | size | expected | result | first alert per rule |
|---|---|---|---|---|
| g1 Markham car doors | 480x854 | loitering | CAUGHT, **but not valid** (see below) | intrusion 0:03, loitering 1:27 |
| g2 Grandview lot break-in | 582x480 | loitering | **CAUGHT at 0:42** (late: thieves at the truck from ~0:10) | intrusion 0:42, loitering 0:42 (car to car) |
| g3 Winnipeg dealership | 1280x720 | loitering before 106 s | **LATE: 3:28** | intrusion 3:28, loitering 3:28 (car to car) |
| g4 Manchester brawl | 600x360 | crowd / escalation | **MISS** (stress test) | intrusion 0:27, loitering 0:33 |
| g5 UCF Fighting027 | 320x240 | crowd / escalation | **CAUGHT: crowd 0:43**, ~35 s before the fight | intrusion 0:03, crowd 0:43 |

Intrusion fires on every clip with a person: correct (offline ignores the 22:00-06:00 schedule).

## Why, per clip

- **g1 is not raw footage.** It is a news report (FTV Original): a reporter talks to the camera at the start and the end,
  captions, cuts and zoom between camera views. The 1:27 "loitering" is the reporter standing in front of background
  cars; intrusion 0:03 is the reporter too. The CCTV part is ~0:15-1:20 and is itself cut; there the man is small
  and mostly hidden between cars. Needs a raw replacement or a trimmed segment.
- **g2:** the thieves work at the pickup's door from ~0:10 to ~0:40 but are inside the cab / behind the door, lit
  red by the tail lights. No model sees them: tested on 7 frames, YOLO11n/s/m at 640/960/1280 find them in at most
  1-2 frames (yolo11s/m 2-4x slower). Caught when one walks out at 0:42 (near 2 different cars).
- **g3 is a montage**, not one camera. 0-106 s is a moving PTZ camera touring presets (view changes every few s), then
  zoomed close-ups and a "BUSTED!" end card. Before 106 s YOLO sees a person once (40 s, inside the van): parked cars
  never settle and tracks restart at every view change. No person-based rule can alert before 106 s on this clip.
- **g4** is two different police cameras with a black intro and an end card. The brawl is at the far end of the
  street; people there are ~10-20 px tall and YOLO does not find them at any size (640 or 1280). Max 5 people
  detected at once, and not in one place. The plan accepted this as a stress test.
- **g5:** the group forms in front of the shops from ~0:27 (4 people; 320x240 uses min group 4) and the crowd alert
  goes at 0:43, well before the fight (~1:15). **Escalation did not fire during the fight:** the fighters are
  blurred and mostly not detected; the ones that are get a new track id about every second (108 ids in 128 s), so
  they never have a speed (track age < 1 s). Stable tracks are the bystanders standing still (max 1.1 h/s).

## Takeaways

1. Of 5 golden clips only **g2 and g5 are raw single-camera recordings**; g1, g3, g4 are edits (news / montage /
   police compilation). Their misses say little about a fixed client camera.
2. **Track-speed escalation does not work on low-res footage**: fighters break the tracker. A signal that does not
   need stable tracks is needed, e.g. motion energy (frame difference) inside the group's area, or "many new ids
   near a group" (id churn). Not built yet.
3. **People hidden in or behind a car are not detected** (g2); Qwen does not help with that (it only checks alerts).
   An extra "car door open / car box changed while someone was near" signal could, later.
4. Loitering "car to car" fired as intended on g2 and g3 (thief near 2 different cars within ~6-9 s of being seen).

## Rule tests

`night/tests/test_rules.py`: 15 synthetic cases (intrusion min time and flicker, loitering by time / car to car /
id switches / walking past / moving car, crowd size / low-res / spread out / missed checks, escalation runners vs
one runner vs id jumps, cooldown, zone, schedule over midnight). All pass.

## Follow-up (same day): edited clips removed

Decision with Shahen: golden clips must be raw fixed-camera recordings. g1, g3, g4 were tried first:
fixed segments found by cut / camera-motion detection, then
- g1 (20.9-48.2 s fixed): the man is not detected 27-44 s while at the cars (behind them), yolo11n/s, 640-1280;
- g3: fixed views of the thief at the wheel are 19-24 s each (camera revisited between cuts), shorter than the
  rule needs; the 74 s wide view shows no theft;
- g4 (7.6-50.6 s fixed): far end cropped and enlarged 3x, yolo11n/s/m find 0-1 people per frame (smeared).
All three removed from night/data/golden/ and golden_clips.csv. Replacements are being picked from UCF-Crime
Fighting (outdoor) and Stealing (night car break-ins), approval by Shahen.
