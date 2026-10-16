"""Night rules engine: one update per check -> new alerts (plan §7).

Order per check: zone filter (people whose foot point is outside the zone are ignored) -> parked cars ->
intrusion, loitering, crowd, escalation -> cooldown. A hit is dropped while any of its keys cools down
(cooldown_s per track / car / group, plan "2 min per track / per group"); intrusion, crowd and escalation use
one key per camera, so a group or a visitor is reported once, not once per track id.
The schedule (default 22:00-06:00) is checked live only; offline tests ignore it (plan §7).
"""
from __future__ import annotations

from datetime import datetime, time as dtime

from night.rules.common import Hit
from night.rules.crowd import Crowd
from night.rules.escalation import Escalation
from night.rules.geometry import in_polygon
from night.rules.intrusion import Intrusion
from night.rules.loitering import Loitering
from night.rules.parked import ParkedCars

__all__ = ["Rules", "Hit", "in_schedule"]


def in_schedule(now: datetime, start: str, end: str) -> bool:
    s, e = (dtime(*map(int, x.split(":"))) for x in (start, end))
    n = now.time()
    return (s <= n < e) if s < e else (n >= s or n < e)


class Rules:
    def __init__(self, cfg: dict, frame_size: tuple[int, int], *, use_schedule: bool = True):
        r = cfg["rules"]
        self.cfg = r
        self.w, self.h = frame_size
        self.use_schedule = use_schedule
        zone = r.get("zone")
        self.zone = [(x * self.w, y * self.h) for x, y in zone] if zone else None
        self.on = {k: r[k].get("enabled", True) for k in ("intrusion", "loitering", "crowd", "escalation")}
        opts = lambda k: {a: b for a, b in r[k].items() if a != "enabled"}
        self.parked = ParkedCars(**r["parked"])
        self.intrusion = Intrusion(**opts("intrusion"))
        self.loitering = Loitering(**opts("loitering"))
        self.crowd = Crowd(self.h, **opts("crowd"))
        self.escalation = Escalation(**opts("escalation"))
        self.cooldown_s = r["cooldown_s"]
        self.cool: dict[str, float] = {}            # key -> cooling down until (video time)
        self.people: list = []                      # last check, after the zone filter (for drawing)
        self.slots: list = []

    def active(self, now: datetime | None = None) -> bool:
        s = self.cfg.get("schedule") or {}
        if not self.use_schedule or not s.get("enabled", True):
            return True
        return in_schedule(now or datetime.now(), s["start"], s["end"])

    def update(self, t: float, boxes: list, now: datetime | None = None) -> list[Hit]:
        people = [b for b in boxes if b.cls == "person"]
        if self.zone:
            people = [p for p in people if in_polygon(p.foot, self.zone)]
        self.people = people
        self.slots = self.parked.update(t, boxes)
        hits: list[Hit] = []
        if self.on["intrusion"]:
            hits += self.intrusion.update(t, people)
        if self.on["loitering"]:
            hits += self.loitering.update(t, people, self.slots)
        crowd = self.crowd.update(t, people)             # always runs: escalation needs its groups
        if self.on["crowd"]:
            hits += crowd
        if self.on["escalation"]:
            hits += self.escalation.update(t, people, self.crowd.last_group)
        if not self.active(now):
            return []
        out = []
        for h in hits:
            if any(self.cool.get(k, -1e9) > t for k in h.keys):
                continue
            for k in h.keys:
                self.cool[k] = t + self.cooldown_s
            out.append(h)
        return out
