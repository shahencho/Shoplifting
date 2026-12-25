# Night watch: simplified demo, offline test (2026-12-25)

**Aim (agreed with Shahen):** one guard watches many cameras and can't look at all of them. The system points at the
camera worth a look. A false "have a look" now and then is fine; a missed break-in is worse. Keep it simple.

**Changes (night/config.yaml):** loitering after 10 s near a parked car (was 20 s); a group of 5 (4 in low-res) for 15 s
(was 20 s); fight / escalation off (didn't work on low-res fights; the crowd alert covers a group forming); Qwen: one
fast call, no second call with thinking (it added 30-90 s before the alert).

**Golden set:** g2, g5 + 21 UCF-Crime clips approved on the review page (g6-g11 fights, g12-g26 car thefts). Fighting007,
043 (moving camera) and 048 (no visible group) were left out. The clips are untrimmed; detection reused from the cache.

**Result (rules only, no Qwen):**
- Right rule for the clip: **15 of 23**.
- Any alert on the clip (what the guard sees at night, intrusion included): **19 of 23**.
- Nothing at all on 4 clips: g15 (Stealing050, thief hidden behind the car), g16 (Stealing052, dark clothes on a
  dark car in a garage), g21 (Stealing081) and g23 (Stealing097): short visits on a fisheye / dark picture where the
  person is seen in only a few checks.
- Fight-only clips without a group of 5 (g8, g9, g10) only get intrusion / loitering: expected with escalation off.
- g13 (Stealing020, 2.5 min at a car door) still gets no loitering alert, only intrusion: the person is big and
  close to the camera; to look at later.

Full table:

| clip | size | length | person ids | expected | result | first alert per rule |
|---|---|---|---|---|---|---|
| g10_ucf_fighting040 | 320x240 | 1:17.6 | 24 | crowd_escalation | **MISS** | intrusion 0:15.4, loitering 0:32.6 |
| g11_ucf_fighting044 | 320x240 | 3:29.4 | 194 | crowd_escalation | **CAUGHT** | intrusion 0:03.0, crowd 0:31.6 |
| g12_ucf_stealing015 | 320x240 | 0:59.8 | 7 | loitering_near_cars | **CAUGHT** | intrusion 0:03.0, loitering 0:25.4 |
| g13_ucf_stealing020 | 320x240 | 3:40.0 | 18 | loitering_near_cars | **MISS** | intrusion 0:53.2 |
| g14_ucf_stealing026 | 320x240 | 1:31.8 | 3 | loitering_near_cars | **CAUGHT** | intrusion 0:39.4, loitering 0:39.2 |
| g15_ucf_stealing050 | 320x240 | 1:51.4 | 1 | loitering_near_cars | **MISS** |  |
| g16_ucf_stealing052 | 320x240 | 1:52.4 | 4 | loitering_near_cars | **MISS** |  |
| g17_ucf_stealing060 | 320x240 | 0:50.6 | 2 | loitering_near_cars | **CAUGHT** | intrusion 0:20.4, loitering 0:27.6 |
| g18_ucf_stealing069 | 320x240 | 0:26.6 | 2 | loitering_near_cars | **MISS** | intrusion 0:14.0 |
| g19_ucf_stealing072 | 320x240 | 6:27.0 | 6 | loitering_near_cars | **CAUGHT** | intrusion 3:31.2, loitering 4:09.0 |
| g20_ucf_stealing075 | 320x240 | 3:07.4 | 28 | loitering_near_cars | **CAUGHT** | intrusion 0:03.0, loitering 0:14.8 |
| g21_ucf_stealing081 | 320x240 | 0:41.8 | 2 | loitering_near_cars | **MISS** |  |
| g22_ucf_stealing089 | 320x240 | 7:11.4 | 11 | loitering_near_cars | **CAUGHT** | intrusion 0:08.4, loitering 0:08.8 |
| g23_ucf_stealing097 | 320x240 | 0:38.2 | 4 | loitering_near_cars | **MISS** |  |
| g24_ucf_stealing100 | 320x240 | 8:31.8 | 53 | loitering_near_cars | **CAUGHT** | intrusion 0:53.4, loitering 0:50.6 |
| g25_ucf_stealing106 | 320x240 | 0:47.6 | 3 | loitering_near_cars | **CAUGHT** | intrusion 0:08.0, loitering 0:14.6 |
| g26_ucf_stealing108 | 320x240 | 2:12.2 | 11 | loitering_near_cars | **CAUGHT** | intrusion 0:18.4, loitering 1:07.6 |
| g2_grandview_lot_breakin | 582x480 | 0:46.6 | 3 | loitering_near_cars | **CAUGHT** | intrusion 0:42.2, loitering 0:42.2 |
| g5_ucf_fighting027 | 320x240 | 2:08.2 | 108 | crowd_escalation | **CAUGHT** | intrusion 0:03.0, crowd 0:39.2 |
| g6_ucf_fighting021 | 320x240 | 1:58.8 | 51 | crowd_escalation | **CAUGHT** | intrusion 0:36.0, loitering 0:37.2, crowd 0:50.8 |
| g7_ucf_fighting030 | 320x240 | 1:14.6 | 47 | crowd_escalation | **CAUGHT** | intrusion 0:03.0, crowd 0:14.4 |
| g8_ucf_fighting033 | 320x240 | 0:36.8 | 9 | crowd_escalation | **MISS** | intrusion 0:03.0 |
| g9_ucf_fighting034 | 320x240 | 3:28.8 | 92 | crowd_escalation | **MISS** | intrusion 0:07.2, loitering 1:00.6 |

## g10_ucf_fighting040

- 0:15.4 **intrusion**: person 36 in the zone for 3 s (since 0:12.4)
- 0:32.6 **loitering**: people near car 3 for 10 s (any id) (since 0:12.6)

## g11_ucf_fighting044

- 0:03.0 **intrusion**: person 1 in the zone for 3 s (since 0:00.0)
- 0:31.6 **crowd**: group of 6 people for 11 s (min 4) (since 0:20.2)
- 2:03.0 **intrusion**: person 4 in the zone for 123 s (since 0:00.4)
- 2:32.2 **crowd**: group of 9 people for 14 s (min 4) (since 2:18.6)

## g12_ucf_stealing015

- 0:03.0 **intrusion**: person 4 in the zone for 3 s (since 0:00.0)
- 0:25.4 **loitering**: people near car 1 for 10 s (any id) (since 0:05.0)

## g13_ucf_stealing020

- 0:53.2 **intrusion**: person 12 in the zone for 3 s (since 0:50.2)
- 2:53.2 **intrusion**: person 85 in the zone for 17 s (since 2:36.4)

## g14_ucf_stealing026

- 0:39.2 **loitering**: person 11 near 3 different cars (cars [1, 4, 5]) (since 0:30.2)
- 0:39.4 **intrusion**: person 11 in the zone for 3 s (since 0:36.4)

## g15_ucf_stealing050

- no alerts

## g16_ucf_stealing052

- no alerts

## g17_ucf_stealing060

- 0:20.4 **intrusion**: person 36 in the zone for 3 s (since 0:17.4)
- 0:27.6 **loitering**: person 36 near 2 different cars (cars [1, 3, 4]) (since 0:20.6)

## g18_ucf_stealing069

- 0:14.0 **intrusion**: person 13 in the zone for 3 s (since 0:11.0)

## g19_ucf_stealing072

- 3:31.2 **intrusion**: person 28 in the zone for 3 s (since 3:28.2)
- 4:09.0 **loitering**: people near car 1 for 10 s (any id) (since 3:28.2)
- 5:45.6 **intrusion**: person 92 in the zone for 4 s (since 5:41.8)

## g20_ucf_stealing075

- 0:03.0 **intrusion**: person 3 in the zone for 3 s (since 0:00.0)
- 0:14.8 **loitering**: person 3 near parked cars for 10 s (cars [1]) (since 0:04.8)
- 2:03.0 **intrusion**: person 86 in the zone for 4 s (since 1:58.8)
- 2:03.8 **loitering**: people near car 2 for 10 s (any id) (since 0:54.0)
- 2:15.8 **loitering**: people near car 1 for 49 s (any id) (since 0:05.0)

## g21_ucf_stealing081

- no alerts

## g22_ucf_stealing089

- 0:08.4 **intrusion**: person 6 in the zone for 3 s (since 0:05.2)
- 0:08.8 **loitering**: person 6 near 2 different cars (cars [1, 2]) (since 0:02.8)
- 5:38.0 **intrusion**: person 38 in the zone for 3 s (since 5:35.0)
- 5:42.6 **loitering**: person 38 near parked cars for 10 s (cars [1, 4]) (since 5:32.6)

## g23_ucf_stealing097

- no alerts

## g24_ucf_stealing100

- 0:50.6 **loitering**: people near car 2 for 10 s (any id) (since 0:21.0)
- 0:53.4 **intrusion**: person 139 in the zone for 4 s (since 0:49.8)
- 1:13.8 **loitering**: person 177 near 2 different cars (cars [3, 13]) (since 1:07.8)
- 2:54.6 **intrusion**: person 323 in the zone for 3 s (since 2:51.6)
- 4:27.2 **loitering**: people near car 2 for 10 s (any id) (since 3:16.4)
- 6:57.8 **intrusion**: person 661 in the zone for 3 s (since 6:54.8)
- 7:06.6 **loitering**: person 693 near 2 different cars (cars [31, 32]) (since 7:00.6)
- 7:33.4 **loitering**: people near car 27 for 10 s (any id) (since 7:23.6)
- 7:39.4 **loitering**: people near car 2 for 10 s (any id) (since 7:23.8)

## g25_ucf_stealing106

- 0:08.0 **intrusion**: person 5 in the zone for 3 s (since 0:05.0)
- 0:14.6 **loitering**: person 5 near parked cars for 10 s (cars [1, 2]) (since 0:04.6)

## g26_ucf_stealing108

- 0:18.4 **intrusion**: person 30 in the zone for 4 s (since 0:14.2)
- 1:07.6 **loitering**: people near car 9 for 10 s (any id) (since 0:14.2)
- 1:41.2 **loitering**: people near car 11 for 10 s (any id) (since 0:20.8)

## g2_grandview_lot_breakin

- 0:42.2 **intrusion**: person 81 in the zone for 3 s (since 0:39.2)
- 0:42.2 **loitering**: person 81 near 2 different cars (cars [3, 14]) (since 0:36.2)

## g5_ucf_fighting027

- 0:03.0 **intrusion**: person 4 in the zone for 3 s (since 0:00.0)
- 0:39.2 **crowd**: group of 4 people for 12 s (min 4) (since 0:27.0)

## g6_ucf_fighting021

- 0:36.0 **intrusion**: person 120 in the zone for 3 s (since 0:33.0)
- 0:37.2 **loitering**: person 120 near 2 different cars (cars [13, 14]) (since 0:31.2)
- 0:50.8 **crowd**: group of 5 people for 14 s (min 4) (since 0:36.4)
- 1:41.6 **loitering**: people near car 17 for 10 s (any id) (since 0:50.6)

## g7_ucf_fighting030

- 0:03.0 **intrusion**: person 2 in the zone for 3 s (since 0:00.0)
- 0:14.4 **crowd**: group of 5 people for 14 s (min 4) (since 0:00.0)

## g8_ucf_fighting033

- 0:03.0 **intrusion**: person 1 in the zone for 3 s (since 0:00.0)

## g9_ucf_fighting034

- 0:07.2 **intrusion**: person 25 in the zone for 3 s (since 0:04.2)
- 1:00.6 **loitering**: person 371 near 2 different cars (cars [3, 4]) (since 0:54.0)
- 2:08.2 **intrusion**: person 548 in the zone for 21 s (since 1:46.8)
- 2:49.4 **loitering**: people near car 10 for 10 s (any id) (since 2:15.0)
- 3:01.0 **loitering**: people near car 4 for 29 s (any id) (since 0:32.8)
- 3:14.2 **loitering**: people near car 3 for 30 s (any id) (since 0:32.8)
