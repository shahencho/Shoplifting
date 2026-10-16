"""Crowd gathering (plan §7): a group of >= min_group people standing together for min_s.

Group = people linked by foot-point distance < link x their average height (union-find), so it works at any
distance from the camera. Low-resolution cameras (frame height < low_res_below_h) use min_group_low_res: far
people are missed there, so 4 detected ~ 5 real.
Persistence like fire/temporal.py: in the last min_s seconds, >= min_ratio of the checks had such a group in the
same area (centre within same_area x person height of the current one), so one missed check does not reset it.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from night.rules.common import Hit
from night.rules.geometry import dist, union


@dataclass
class Group:
    t: float
    people: list                    # Box list
    center: tuple                   # mean foot point
    h: float                        # mean person height

    @property
    def box(self) -> tuple:
        return union([p.xyxy for p in self.people])


def groups(people: list, link: float) -> list[Group]:
    """All linked groups (size >= 2), biggest first."""
    n = len(people)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            a, b = people[i], people[j]
            if dist(a.foot, b.foot) < link * (a.height + b.height) / 2:
                parent[find(i)] = find(j)
    members: dict[int, list] = {}
    for i in range(n):
        members.setdefault(find(i), []).append(people[i])
    out = []
    for ps in members.values():
        if len(ps) >= 2:
            c = (sum(p.foot[0] for p in ps) / len(ps), sum(p.foot[1] for p in ps) / len(ps))
            out.append(Group(0.0, ps, c, sum(p.height for p in ps) / len(ps)))
    return sorted(out, key=lambda g: -len(g.people))


class Crowd:
    def __init__(self, frame_h: int, min_group: int = 5, min_group_low_res: int = 4, low_res_below_h: int = 400,
                 link: float = 1.5, min_s: float = 20, min_ratio: float = 0.7, same_area: float = 3.0):
        self.min_group = min_group_low_res if frame_h < low_res_below_h else min_group
        self.link, self.min_s, self.min_ratio, self.same_area = link, min_s, min_ratio, same_area
        self.hist: deque[tuple[float, Group | None]] = deque()
        self.t_first: float | None = None
        self.last_group: Group | None = None        # biggest group of this check (any size >= 2), for escalation
        self.last_big: Group | None = None          # last group with >= min_group people

    def update(self, t: float, people: list) -> list[Hit]:
        if self.t_first is None:
            self.t_first = t
        gs = groups(people, self.link)
        self.last_group = gs[0] if gs else None
        if self.last_group:
            self.last_group.t = t
        big = self.last_group if self.last_group and len(self.last_group.people) >= self.min_group else None
        if big:
            self.last_big = big
        self.hist.append((t, big))
        while self.hist and self.hist[0][0] < t - self.min_s:
            self.hist.popleft()
        if big is None or t - self.t_first < self.min_s * 0.95:
            return []
        same = [g for _, g in self.hist if g is not None and dist(g.center, big.center) < self.same_area * big.h]
        if len(same) / len(self.hist) < self.min_ratio:
            return []
        since = min(g.t for g in same)
        return [Hit("crowd", t, since, big.box, {"crowd"},
                    f"group of {len(big.people)} people for {t - since:.0f} s (min {self.min_group})",
                    [p.tid for p in big.people if p.tid is not None])]
