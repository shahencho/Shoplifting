from fire.detector import Box
from fire.events import EventManager
from fire.temporal import PersistenceFilter, iou
from fire.verify import Verdict

A = Box("fire", 0.5, (100, 100, 200, 200))
A2 = Box("fire", 0.5, (110, 105, 210, 205))      # same area, moved a bit
FAR = Box("fire", 0.5, (400, 400, 450, 450))
CPS = 5


def run(filter_, seq):
    return [filter_.update(i / CPS, boxes) for i, boxes in enumerate(seq)]


def drive(seq, answer, latency=2.0, note=False, **em_kw):
    """Feed boxes per check; answer(action) -> verdict string, delivered `latency` seconds later.
    note: the initial check sends the note (as the pipeline does), so NORMAL and "closed" edit it."""
    f, em = PersistenceFilter(3, 0.8), EventManager(**em_kw)
    pending, notices = [], []
    for i, boxes in enumerate(seq):
        t = i / CPS
        for due, act, v in [x for x in pending if x[0] <= t]:
            pending.remove((due, act, v))
            if n := em.on_verdict(act, Verdict(v, 80, v.lower(), "", latency), t):
                notices.append((round(t, 1), n.kind, n.event.n))
        for n in em.poll(t):
            notices.append((round(t, 1), n.kind, n.event.n))
        if act := em.on_check(t, i, f.update(t, boxes), boxes):
            if act.purpose == "initial" and note:
                act.event.early_t = t
            if act.purpose == "retrip":
                notices.append((round(t, 1), "alert", act.event.n))     # the pipeline sends the possible fire
            if act.ask:
                pending.append((t + latency, act, answer(act)))
    return em, notices


def test_iou():
    assert iou(A.xyxy, A.xyxy) == 1
    assert iou(A.xyxy, FAR.xyxy) == 0
    assert 0.6 < iou(A.xyxy, A2.xyxy) < 0.9


def test_passes_only_after_full_window_and_ratio():
    out = run(PersistenceFilter(window_s=3, min_ratio=0.8), [[A]] * 20)
    first = next(p.t for p in out if p.passed)
    assert 2.7 <= first <= 3.0                      # needs ~3 s of checks, not the first hit


def test_gaps_lower_the_ratio():
    seq = [[A], [A], []] * 10                        # 2 of every 3 checks = 0.67
    assert not any(p.passed for p in run(PersistenceFilter(3, 0.8), seq))
    assert any(p.passed for p in run(PersistenceFilter(3, 0.6), seq))


def test_same_area_required_unless_iou_zero():
    seq = [[A] if i % 2 else [FAR] for i in range(30)]   # alternating places
    assert not any(p.passed for p in run(PersistenceFilter(3, 0.8, iou=0.3), seq))
    assert any(p.passed for p in run(PersistenceFilter(3, 0.8, iou=0), seq))


def test_confirmed_then_cooldown_then_still_detected():
    em, notices = drive([[A2 if i % 2 else A] for i in range(5 * 140)], lambda a: "CONFIRMED")
    assert [k for _, k, _ in notices] == ["alert", "alert", "alert"]
    assert [e.kind for e in em.events] == ["new", "still", "still"]
    assert all(e.state == "confirmed" for e in em.events)
    assert 60 < notices[1][0] - notices[0][0] < 64          # 60 s cooldown after the alert, then 3 s + Qwen


def test_new_after_fire_goes_away():
    seq = [[A]] * 50 + [[]] * 400 + [[A]] * 50        # 10 s fire, 80 s nothing, fire again
    em, _ = drive(seq, lambda a: "CONFIRMED")
    assert [e.kind for e in em.events] == ["new", "new"]


def test_normal_watches_the_spot_without_new_calls_while_it_stays_the_same():
    seq = [[A]] * (5 * 100)                            # red jacket standing still for 100 s
    em, notices = drive(seq, lambda a: "NORMAL")
    assert notices == []                               # phone stays silent
    assert [e.state for e in em.events] == ["dismissed"] and len(em.events[0].calls) == 1   # no call a minute
    assert len(em.spots) == 1                          # watched, not muted


def test_comes_back_after_normal_alerts_at_once_and_qwen_can_confirm():
    # the real test of 2026-10-13: small flame, out, lit again bigger (the bag fire at 39 s and 73 s)
    seq = [[A]] * 25 + [[]] * 75 + [[A]] * 25          # 5 s fire, 15 s nothing, fire again
    answers = iter(["NORMAL", "CONFIRMED"])
    em, notices = drive(seq, lambda a: next(answers), note=True)
    ev = em.events[0]
    assert [k for _, k, _ in notices] == ["dismissed", "alert", "upgrade"]   # note edited, possible at once, fire
    assert [c["purpose"] for c in ev.calls] == ["initial", "retrip"] and len(em.events) == 1
    assert ev.state == "confirmed" and 20 <= ev.retrip_t <= 23


def test_a_spot_called_normal_twice_stops_alerting_at_once_when_it_flickers_back():
    # morning fog on a patch of ground, 2026-10-14: it flickers back every ~80 s, Qwen says NORMAL every time
    seq = ([[A]] * 25 + [[]] * 375) * 5                # 5 s on, 75 s off, five times
    em, notices = drive(seq, lambda a: "NORMAL", note=True)
    assert [k for _, k, _ in notices].count("alert") == 1          # the first re-trip only: the second NORMAL ends it
    assert len(em.events) == 1 and len(em.events[0].calls) <= 4


def test_weak_smoke_coming_back_after_normal_only_asks_qwen():
    # daytime shadows, 2026-10-14 10:45: smoke 0.41, NORMAL, back 14 s later at 0.38 -> it was a ⚠️ at once
    weak = Box("smoke", 0.4, A.xyxy)
    seq = [[weak]] * 25 + [[]] * 125 + [[weak]] * 150      # back after 25 s: past min_call_gap_s, Qwen is asked
    em, notices = drive(seq, lambda a: "NORMAL", note=True, retrip_alert_conf={"fire": 0.35, "smoke": 0.65})
    ev = em.events[0]
    assert [k for _, k, _ in notices] == ["dismissed"] and ev.retrip_t is None and ev.state == "dismissed"
    assert [c["purpose"] for c in ev.calls] == ["initial", "recheck"]


def test_strong_smoke_or_fire_coming_back_after_normal_still_alerts_at_once():
    for box in (Box("smoke", 0.7, A.xyxy), A):
        seq = [[box]] * 25 + [[]] * 75 + [[box]] * 25
        em, notices = drive(seq, lambda a: "NORMAL", note=True, retrip_alert_conf={"fire": 0.35, "smoke": 0.65})
        assert [k for _, k, _ in notices] == ["dismissed", "alert"] and em.events[0].retrip_t is not None


def test_grows_after_normal_asks_again():
    big = Box("fire", 0.5, (90, 90, 230, 230))         # contains A, area ~2x
    seq = [[A]] * 50 + [[big]] * 150                   # same spot, twice as big from 10 s
    answers = iter(["NORMAL", "CONFIRMED"])
    em, notices = drive(seq, lambda a: next(answers))
    ev = em.events[0]
    assert [c["purpose"] for c in ev.calls] == ["initial", "recheck"]
    assert ev.calls[1]["t_answer"] - ev.calls[0]["t_answer"] >= 20          # min_call_gap_s
    assert ev.state == "confirmed" and [k for _, k, _ in notices] == ["alert"]


def test_stronger_after_normal_asks_again_once():
    strong = Box("fire", 0.8, A.xyxy)
    seq = [[A]] * 50 + [[strong]] * 150
    em, _ = drive(seq, lambda a: "NORMAL")
    assert [c["purpose"] for c in em.events[0].calls] == ["initial", "recheck"]   # then 0.8 is the new level


def test_calls_per_incident_are_capped():
    seq = ([[A]] * 20 + [[]] * 60) * 25                # flickers on the same spot for ~400 s
    em, _ = drive(seq, lambda a: "NORMAL")
    assert all(len(e.calls) <= 4 for e in em.events)


def test_quiet_watched_spot_is_closed():
    seq = [[A]] * 25 + [[]] * (5 * 130)
    em, notices = drive(seq, lambda a: "NORMAL", note=True)
    assert [k for _, k, _ in notices] == ["dismissed", "closed"] and em.events[0].state == "cleared"
    assert em.spots == []


def test_false_alarm_silences_the_spot_until_it_grows():
    big = Box("fire", 0.5, (90, 90, 230, 230))
    f, em = PersistenceFilter(3, 0.8), EventManager()
    actions = []
    for i, boxes in enumerate([[A]] * (5 * 120) + [[big]] * 50):
        t = i / CPS
        if act := em.on_check(t, i, f.update(t, boxes), boxes):
            actions.append((round(t), act.purpose, act.event.n))
            em.on_verdict(act, Verdict("UNCERTAIN", 60, "", "", 1.0), t)
            em.mark_false(act.event)                    # the customer presses "False alarm"
    assert [a[1:] for a in actions] == [("initial", 1), ("initial", 2)]   # unchanged: nothing more for 2 min
    assert actions[1][0] >= 120                         # it grew: checked again


def test_fire_elsewhere_caught_while_area_dismissed():
    seq = [[A]] * 50 + [[A, FAR]] * 50                 # jacket at A, then a real fire at FAR
    em, notices = drive(seq, lambda a: "NORMAL" if a.event.box == A else "CONFIRMED")
    assert [(e.box, e.state) for e in em.events] == [(A, "dismissed"), (FAR, "confirmed")]
    assert [k for _, k, _ in notices] == ["alert"]


def test_possible_upgraded_during_cooldown():
    answers = iter(["UNCERTAIN", "UNCERTAIN", "CONFIRMED"])
    em, notices = drive([[A]] * (5 * 50), lambda a: next(answers))
    assert [k for _, k, _ in notices] == ["alert", "upgrade"]
    ev = em.events[0]
    assert ev.state == "confirmed" and ev.verdict == "UNCERTAIN" and len(ev.calls) == 3
    assert [c["purpose"] for c in ev.calls] == ["initial", "upgrade", "upgrade"]
    assert len(em.events) == 1                         # no new event during the cooldown


def test_timeout_counts_as_possible_fire():
    em, notices = drive([[A]] * 30, lambda a: "TIMEOUT")
    assert em.events[0].state == "possible" and [k for _, k, _ in notices] == ["alert"]


def test_one_qwen_call_at_a_time():
    em, _ = drive([[A]] * 60, lambda a: "NORMAL", latency=30)   # slow Qwen, triggers keep coming
    assert len(em.events) == 1


def test_acknowledge_stops_reminders_until_fire_is_gone():
    em_holder = {}

    def answer(act):
        if act.event.n == 1:
            em_holder["ev"] = act.event
        return "CONFIRMED"

    f, em = PersistenceFilter(3, 0.8), EventManager()
    seq = [[A]] * (5 * 200) + [[]] * (5 * 70) + [[A]] * (5 * 10)   # 200 s fire, 70 s nothing, fire again
    pending, notices = [], []
    for i, boxes in enumerate(seq):
        t = i / CPS
        for due, act, v in [x for x in pending if x[0] <= t]:
            pending.remove((due, act, v))
            if n := em.on_verdict(act, Verdict(v, 80, "", "", 2.0), t):
                notices.append((round(t, 1), n.kind, n.event.n))
                if n.event.n == 1:
                    em.acknowledge(n.event)             # user presses Acknowledge on the first alert
        if act := em.on_check(t, i, f.update(t, boxes), boxes):
            pending.append((t + 2.0, act, answer(act)))
    assert [n for _, _, n in notices] == [1, 2]          # no "still detected" for 200 s, then the new fire
    assert notices[1][0] > 270 and em.events[1].kind == "new"
