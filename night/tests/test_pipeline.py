"""Step 3 pipeline: rule hit -> evidence -> Qwen (fast, then thinking if positive) -> alert policy (plan §7).
No API calls: a fake verifier answers from a script."""
from __future__ import annotations

from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

from night.alerts.telegram import TEXT, title
from night.events import RULES
from night.pipeline import Pipeline
from night.rules import Hit
from night.verify import Verdict

NIGHT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((NIGHT / "config.yaml").read_text(encoding="utf-8"))
THINK = {**CFG, "verify": {**CFG["verify"], "confirm_with_thinking": True}}   # the optional second call
FRAME = np.zeros((240, 320, 3), np.uint8)
JPG = cv2.imencode(".jpg", FRAME)[1].tobytes()


class FakeStream:
    live = False
    buffer_fps = 10

    def __init__(self, seconds: float = 20):
        self.n = int(seconds * 5)

    def frames(self, checks_per_s: float = 5):
        for i in range(self.n):
            yield i, i / 5, FRAME

    def clip(self, t_from, t_to):
        return [(i / 10, JPG) for i in range(int(t_from * 10), int(t_to * 10) + 1) if i >= 0]


class FakeRules:
    """Fires one loitering hit at t=5 s."""

    on: dict = {}

    def update(self, t, boxes):
        if abs(t - 5) < 1e-6:
            return [Hit("loitering", t, 1.0, (10, 10, 100, 200), {"x"}, "track 3 near 2 cars 4 s", [3])]
        return []


class ScriptVerifier:
    def __init__(self, *answers: str):
        self.answers = list(answers)
        self.asks = []

    def submit(self, frames, crop, ask, thinking=False):
        self.asks.append((ask, thinking, len(frames)))
        f = Future()
        f.set_result(Verdict(self.answers.pop(0), 80, "պատճառ", "", 0.0, "fake"))
        return f


class Recorder:
    def __init__(self):
        self.sent = []

    def notify(self, kind, event=None, **info):
        self.sent.append((kind, event.n if event else None, event.state if event else None))


def run(tmp_path, *answers, cfg=CFG):
    v, n = ScriptVerifier(*answers), Recorder()
    p = Pipeline(cfg, FakeStream(), verifier=v, notifier=n, out_dir=tmp_path)
    p.rules = FakeRules()
    p.run(boxes_for=lambda t: [])
    return p, v, n


def test_confirmed_asks_twice_and_alerts_after_the_clip(tmp_path):
    p, v, n = run(tmp_path, "CONFIRMED", "CONFIRMED", cfg=THINK)
    assert [th for _, th, _ in v.asks] == [False, True]
    ask = v.asks[0][0]
    assert ask.rule == "loitering" and ask.window_s == 4 and v.asks[0][2] == CFG["verify"]["frames"]
    ev = p.events[0]
    assert ev.state == "confirmed" and n.sent == [("alert", 1, "confirmed")]
    assert [c["purpose"] for c in ev.calls] == ["fast", "thinking"]
    assert (tmp_path / ev.files["clip"]).exists() and (tmp_path / ev.files["crop"]).exists()


def test_default_is_one_fast_call(tmp_path):
    p, v, n = run(tmp_path, "CONFIRMED")
    assert [th for _, th, _ in v.asks] == [False] and p.events[0].state == "confirmed"
    assert n.sent == [("alert", 1, "confirmed")]


def test_normal_is_dashboard_only(tmp_path):
    p, v, n = run(tmp_path, "NORMAL")
    assert len(v.asks) == 1 and p.events[0].state == "normal" and n.sent == []


def test_thinking_says_normal(tmp_path):
    p, v, n = run(tmp_path, "UNCERTAIN", "NORMAL", cfg=THINK)
    assert p.events[0].state == "normal" and n.sent == []


def test_failed_thinking_keeps_the_fast_answer(tmp_path):
    p, v, n = run(tmp_path, "UNCERTAIN", "TIMEOUT", cfg=THINK)
    assert p.events[0].state == "possible" and p.events[0].verdict == "UNCERTAIN"
    assert n.sent == [("alert", 1, "possible")]


def test_send_uncertain_off(tmp_path):
    cfg = {**CFG, "alerts": {**CFG["alerts"], "send_uncertain": False}}
    p, v, n = run(tmp_path, "UNCERTAIN", "UNCERTAIN", cfg=cfg)
    assert p.events[0].state == "possible" and n.sent == []


@pytest.mark.parametrize("rule", RULES)
def test_every_rule_has_a_prompt(rule):
    text = (NIGHT / "prompts" / f"{rule}.txt").read_text(encoding="utf-8")
    out = text.format(k=5, window="20", detail="test detail")
    assert "test detail" in out and "VERDICT:" in out and "Armenian" in out


@pytest.mark.parametrize("lang", ["hy", "en"])
def test_alert_titles(lang):
    for rule in RULES:
        for state in ("confirmed", "possible", "unverified"):
            t = title(SimpleNamespace(rule=rule, state=state), lang)
            assert TEXT[lang][rule] in t


def test_hits_on_the_same_person_are_one_incident():
    from night.pipeline import merge_hits
    a = Hit("intrusion", 5, 2, (0, 0, 1, 1), {"intrusion"}, "person 81 in the zone", [81])
    b = Hit("loitering", 5, 0, (0, 0, 2, 2), {"car:1"}, "person 81 near 2 cars", [81])
    c = Hit("crowd", 5, 0, (0, 0, 3, 3), {"crowd"}, "group of 5", [1, 2, 3, 4, 5])
    out = merge_hits([a, b, c])
    assert [h.rule for h in out] == ["loitering", "crowd"]
    assert "also intrusion" in out[0].detail
