"""Intrusion after hours: a person inside the zone for at least min_s (any person; the schedule is checked by the engine).

min_s keeps one-check flickers (a shadow, a dog) out. Gaps shorter than max_gap_s don't restart the timer.
"""
from __future__ import annotations

from night.rules.common import Hit


class Intrusion:
    def __init__(self, min_s: float = 3, max_gap_s: float = 2):
        self.min_s, self.max_gap_s = min_s, max_gap_s
        self.first: dict[int, float] = {}       # track -> first seen in zone (this stay)
        self.last: dict[int, float] = {}

    def update(self, t: float, people: list) -> list[Hit]:
        hits = []
        for p in people:
            if p.tid is None:
                continue
            if t - self.last.get(p.tid, -1e9) > self.max_gap_s:
                self.first[p.tid] = t
            self.last[p.tid] = t
            if t - self.first[p.tid] >= self.min_s:
                hits.append(Hit("intrusion", t, self.first[p.tid], p.xyxy, {"intrusion"},
                                f"person {p.tid} in the zone for {t - self.first[p.tid]:.0f} s", [p.tid]))
        for tid in [k for k, v in self.last.items() if t - v > 60]:
            self.first.pop(tid, None), self.last.pop(tid, None)
        return hits[:1]
