"""Rules on synthetic boxes: 5 checks per second, person height 100 px, car 200 x 100 px."""
from datetime import datetime
from pathlib import Path

import yaml

from night.detect_track import Box
from night.rules import Rules, in_schedule
from night.rules.crowd import groups

CFG = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text(encoding="utf-8"))
DT = 0.2


def person(tid, x, y=300):
    """Foot point at (x, y)."""
    return Box("person", 0.8, (x - 20, y - 100, x + 20, y), tid)


def car(x, y=300):
    return Box("car", 0.9, (x - 100, y - 100, x + 100, y))


def run(frames, *, rules=None, only=None):
    """frames: list of (t, boxes). Returns every alert as (t, rule)."""
    r = rules or Rules(CFG, (1280, 720), use_schedule=False)
    if only:
        r.on = {k: k == only for k in r.on}
    out = []
    for t, boxes in frames:
        out += [(round(t, 1), h.rule, h) for h in r.update(t, boxes)]
    return out


def seconds(a, b):
    n = round((b - a) / DT)
    return [a + i * DT for i in range(n)]


def test_intrusion_needs_min_s_and_is_once_per_camera():
    frames = [(t, [person(1, 600), person(2, 900)]) for t in seconds(0, 10)]
    hits = run(frames, only="intrusion")
    assert len(hits) == 1 and 2.9 <= hits[0][0] <= 3.3


def test_flicker_is_not_intrusion():
    frames = [(t, [person(1, 600)] if i % 15 == 0 else []) for i, t in enumerate(seconds(0, 10))]   # 1 check every 3 s
    assert run(frames, only="intrusion") == []


def test_loitering_near_one_car_fires_after_10_s():
    frames = [(t, [car(400), person(1, 400, 310)]) for t in seconds(0, 40)]
    hits = run(frames, only="loitering")
    assert hits and 14 <= hits[0][0] <= 16          # 5 s to become parked + 10 s near it


def test_walking_past_cars_is_not_loitering():
    cars = [car(300), car(600), car(900)]
    frames = [(t, cars) for t in seconds(0, 8)]
    frames += [(t, cars + [person(1, 200 + (t - 8) * 100, 310)]) for t in seconds(8, 16)]   # 1 car width per 2 s
    assert run(frames, only="loitering") == []


def test_car_to_car_fires_on_the_second_car():
    cars = [car(300), car(900)]
    frames = [(t, cars) for t in seconds(0, 6)]
    frames += [(t, cars + [person(1, 300, 310)]) for t in seconds(6, 10)]       # 4 s at car 1
    frames += [(t, cars + [person(1, 600, 500)]) for t in seconds(10, 12)]      # walks over (not near)
    frames += [(t, cars + [person(1, 900, 310)]) for t in seconds(12, 18)]      # car 2
    hits = run(frames, only="loitering")
    assert hits and 14.5 <= hits[0][0] <= 15.5 and "2 different cars" in hits[0][2].detail


def test_loitering_survives_id_switches():
    frames = [(t, [car(400)]) for t in seconds(0, 6)]
    frames += [(t, [car(400), person(10 + int(t // 4), 400, 310)]) for t in seconds(6, 40)]   # new id every 4 s
    hits = run(frames, only="loitering")
    assert hits and "any id" in hits[0][2].detail and hits[0][0] <= 27


def test_moving_car_is_never_parked():
    frames = [(t, [Box("car", 0.9, (t * 40, 200, t * 40 + 200, 300)), person(1, t * 40 + 100, 310)])
              for t in seconds(0, 30)]
    assert run(frames, only="loitering") == []


def test_crowd_of_5_for_15_s():
    frames = [(t, [person(i, 400 + i * 60) for i in range(5)]) for t in seconds(0, 30)]
    hits = run(frames, only="crowd")
    assert hits and 13.9 <= hits[0][0] <= 15.5


def test_4_people_are_not_a_crowd_in_hd_but_are_in_low_res():
    frames = [(t, [person(i, 400 + i * 60) for i in range(4)]) for t in seconds(0, 30)]
    assert run(frames, only="crowd") == []
    low = Rules(CFG, (320, 240), use_schedule=False)
    assert run(frames, rules=low, only="crowd")


def test_spread_out_people_are_not_a_group():
    gs = groups([person(i, 100 + i * 300) for i in range(5)], 1.5)
    assert gs == []


def test_crowd_survives_missed_checks():
    frames = [(t, [person(i, 400 + i * 60) for i in range(5)] if i_t % 5 else [])
              for i_t, t in enumerate(seconds(0, 30))]                           # every 5th check empty
    assert run(frames, only="crowd")


def test_escalation_group_then_two_run():
    frames = [(t, [person(i, 400 + i * 60) for i in range(5)]) for t in seconds(0, 10)]
    frames += [(t, [person(0, 400 + (t - 10) * 400), person(1, 460 - (t - 10) * 400)] +
                [person(i, 400 + i * 60) for i in range(2, 5)]) for t in seconds(10, 12)]   # 4 h/s
    hits = run(frames, only="escalation")
    assert hits and 10 < hits[0][0] < 11.5


def test_one_runner_or_id_jump_is_not_escalation():
    frames = [(t, [person(i, 400 + i * 60) for i in range(5)]) for t in seconds(0, 10)]
    frames += [(t, [person(0, 400 + (t - 10) * 400)] + [person(i, 400 + i * 60) for i in range(1, 5)])
               for t in seconds(10, 12)]
    assert run(frames, only="escalation") == []
    frames = [(t, [person(i, 400 + i * 60) for i in range(5)]) for t in seconds(0, 10)]
    frames += [(t, [person(i, 1200 - i * 60) for i in range(5)]) for t in seconds(10, 12)]   # every id jumps far
    assert run(frames, only="escalation") == []


def test_cooldown_and_zone():
    frames = [(t, [person(1, 600)]) for t in seconds(0, 200)]
    assert [h[0] for h in run(frames, only="intrusion")] == [3.0, 123.0]
    cfg = {**CFG, "rules": {**CFG["rules"], "zone": [[0, 0], [0.25, 0], [0.25, 1], [0, 1]]}}
    assert run(frames, rules=Rules(cfg, (1280, 720), use_schedule=False), only="intrusion") == []


def test_schedule_over_midnight():
    assert in_schedule(datetime(2026, 1, 1, 23, 0), "22:00", "06:00")
    assert in_schedule(datetime(2026, 1, 1, 5, 59), "22:00", "06:00")
    assert not in_schedule(datetime(2026, 1, 1, 12, 0), "22:00", "06:00")
    r = Rules(CFG, (1280, 720))
    frames = [(t, [person(1, 600)]) for t in seconds(0, 10)]
    assert [x for t, b in frames for x in r.update(t, b, now=datetime(2026, 1, 1, 12, 0))] == []
