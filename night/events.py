"""Night events (plan §7 "Alert policy"): one rule hit = one event, judged once by Qwen.

The rules engine already de-duplicates (cooldown_s per track / car / group, rules/__init__.py), so there are no
watched spots or re-trips here as in fire: every hit that gets through is a new incident.

States: checking -> confirmed | possible | normal        (unverified: Qwen not used, treated as an alert)
  CONFIRMED                 -> confirmed: Telegram "Suspicious"
  UNCERTAIN / TIMEOUT / ERROR -> possible: Telegram "Possible, please check"
  NORMAL                    -> normal: dashboard only, nothing is sent
Feedback (dashboard / Telegram buttons): real / false. It is only recorded for now (tuning, step 4).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

STATE_OF = {"CONFIRMED": "confirmed", "UNCERTAIN": "possible", "TIMEOUT": "possible", "ERROR": "possible",
            "NORMAL": "normal", "UNVERIFIED": "unverified"}
ALERT_STATES = {"confirmed", "possible", "unverified"}
RULES = ("intrusion", "loitering", "crowd", "escalation")


@dataclass
class Event:
    n: int
    rule: str                       # intrusion / loitering / crowd / escalation
    t: float                        # trigger time (video seconds)
    since: float                    # the rule's condition started here (video seconds)
    idx: int                        # frame index at the trigger
    box: tuple                      # flagged area (pixels): what the crop shows
    detail: str                     # the rule's one-line detail
    tracks: list[int] = field(default_factory=list)
    state: str = "checking"
    verdict: str | None = None
    confidence: int = 0
    reason: str = ""
    verdict_t: float | None = None  # video seconds the final verdict arrived
    calls: list[dict] = field(default_factory=list)     # every Qwen call: purpose, t_asked, t_answer, verdict...
    files: dict = field(default_factory=dict)           # snapshot / crop / clip paths
    sent: list[str] = field(default_factory=list)       # notices sent ("alert")
    feedback: str | None = None                         # real / false
    wall_time: str = ""                                 # live: clock time of the trigger
    trigger_time: float = 0.0                           # epoch seconds at the trigger: "sent +N s" in Telegram
    uid: str = ""                                       # unique id for Telegram buttons (n + start time)
    msg_ids: dict = field(default_factory=dict)         # unused (fire's note replies); kept for the notifier

    def to_dict(self) -> dict:
        d = asdict(self)
        d["box"] = [round(v) for v in self.box]
        return d


def decide(ev: Event, verdict, t: float) -> bool:
    """Apply the final verdict. True: the customer gets a Telegram alert."""
    ev.state = STATE_OF.get(verdict.verdict, "possible")
    ev.verdict, ev.confidence, ev.reason, ev.verdict_t = verdict.verdict, verdict.confidence, verdict.reason, t
    return ev.state in ALERT_STATES
