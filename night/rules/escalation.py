"""Escalation / possible fight (plan §7): a group, then several people in or near it suddenly move fast.

Speed per track in person heights per second (scale-free), over at least min_dt. Tracker artefacts look like
jumps, so a speed is only used when the track is at least min_track_age_s old (a new or switched id has no
speed) and below max_speed (an id jumping to another person). Spike = speed above spike_factor x the scene's
median speed (last median_window_s, at least median_floor) and above min_speed.
Fires when >= min_people different tracks spiked within within_s, each in or near (near_group x height) a group
of >= group_min people seen in the last group_recent_s. Qwen decides fight vs. normal (running for a bus).
"""
from __future__ import annotations

import statistics
from collections import deque

from night.rules.common import Hit
from night.rules.geometry import dist, inside, union


class Escalation:
    def __init__(self, group_min: int = 4, group_recent_s: float = 10, spike_factor: float = 3, min_speed: float = 1.0,
                 max_speed: float = 6, min_people: int = 2, within_s: float = 3, min_track_age_s: float = 1,
                 min_dt: float = 0.4, near_group: float = 2.0, median_window_s: float = 30, median_floor: float = 0.3):
        self.group_min, self.group_recent_s = group_min, group_recent_s
        self.spike_factor, self.min_speed, self.max_speed = spike_factor, min_speed, max_speed
        self.min_people, self.within_s, self.min_track_age_s = min_people, within_s, min_track_age_s
        self.min_dt, self.near_group = min_dt, near_group
        self.median_window_s, self.median_floor = median_window_s, median_floor
        self.pos: dict[int, deque] = {}                 # track -> (t, foot, h)
        self.first: dict[int, float] = {}
        self.speeds: deque[tuple[float, float]] = deque()   # (t, speed) of every track, for the median
        self.spikes: dict[int, tuple[float, object]] = {}   # track -> (t, box) of its last spike near a group
        self.group = None                                   # last group with >= group_min people
        self.speed: dict[int, float] = {}                   # current speed per track (for drawing)

    def update(self, t: float, people: list, group) -> list[Hit]:
        if group is not None and len(group.people) >= self.group_min:
            self.group = group
        recent = self.group if self.group is not None and t - self.group.t <= self.group_recent_s else None
        self.speed = {}
        for p in people:
            if p.tid is None:
                continue
            q = self.pos.setdefault(p.tid, deque())
            self.first.setdefault(p.tid, t)
            q.append((t, p.foot, p.height))
            while len(q) > 2 and t - q[1][0] >= self.min_dt:
                q.popleft()
            t0, f0, h0 = q[0]
            if t - t0 < self.min_dt or t - self.first[p.tid] < self.min_track_age_s:
                continue
            v = dist(p.foot, f0) / ((p.height + h0) / 2) / (t - t0)
            if v > self.max_speed:
                continue
            self.speed[p.tid] = v
            self.speeds.append((t, v))
        while self.speeds and self.speeds[0][0] < t - self.median_window_s:
            self.speeds.popleft()
        med = max(self.median_floor, statistics.median(v for _, v in self.speeds)) if self.speeds else self.median_floor
        limit = max(self.min_speed, self.spike_factor * med)
        if recent is not None:
            area = recent.box
            pad = self.near_group * recent.h
            area = (area[0] - pad, area[1] - pad, area[2] + pad, area[3] + pad)
            for p in people:
                if self.speed.get(p.tid, 0) > limit and inside(p.foot, area):
                    self.spikes[p.tid] = (t, p.xyxy)
        self.spikes = {k: v for k, v in self.spikes.items() if t - v[0] <= self.within_s}
        for tid in [k for k, q in self.pos.items() if t - q[-1][0] > 60]:
            self.pos.pop(tid), self.first.pop(tid, None)
        if len(self.spikes) < self.min_people or recent is None:
            return []
        boxes = [b for _, b in self.spikes.values()]
        return [Hit("escalation", t, min(s for s, _ in self.spikes.values()), union(boxes + [recent.box]),
                    {"escalation"},
                    f"{len(self.spikes)} people near a group of {len(recent.people)} sped up "
                    f"(> {limit:.1f} h/s, median {med:.2f})", sorted(self.spikes))]
