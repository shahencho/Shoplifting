"""Parked vehicles as "slots": a vehicle box that stays in one place.

Matched by position (IoU), not by track id: parked cars are still, and their ids switch whenever a person
walks in front of them. A slot is parked once it has been seen for min_s with its centre within max_drift
(x its height) of where it was first seen; if it moves more, it starts over (a car driving through never
becomes parked). A slot not seen for forget_s is dropped (a car hidden by a person for a while stays).
Plan §7 says ~30 s; min_s is shorter so clips that start with cars already parked work (tune on the golden set).
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import count

from night.rules.geometry import center, dist, iou

VEHICLES = ("car", "bus", "truck")


@dataclass
class Slot:
    id: int
    box: tuple                  # latest box
    anchor: tuple               # centre when it started standing still
    since: float                # standing still since
    last: float                 # last seen
    parked: bool = False


class ParkedCars:
    def __init__(self, min_s: float = 5, max_drift: float = 0.15, iou: float = 0.4, forget_s: float = 60):
        self.min_s, self.max_drift, self.iou, self.forget_s = min_s, max_drift, iou, forget_s
        self.slots: list[Slot] = []
        self._ids = count(1)

    def update(self, t: float, boxes: list) -> list[Slot]:
        """boxes: every detection of this check (non-vehicles are ignored). Returns the parked slots."""
        free = list(self.slots)
        for b in sorted((b for b in boxes if b.cls in VEHICLES), key=lambda b: -b.conf):
            best = max(free, key=lambda s: iou(s.box, b.xyxy), default=None)
            if best is not None and iou(best.box, b.xyxy) >= self.iou:
                free.remove(best)
                best.box, best.last = b.xyxy, t
                h = b.xyxy[3] - b.xyxy[1]
                if dist(center(b.xyxy), best.anchor) > self.max_drift * h:
                    best.anchor, best.since, best.parked = center(b.xyxy), t, False
                elif t - best.since >= self.min_s:
                    best.parked = True
            else:
                self.slots.append(Slot(next(self._ids), b.xyxy, center(b.xyxy), t, t))
        self.slots = [s for s in self.slots if t - s.last <= self.forget_s]
        return self.parked()

    def parked(self) -> list[Slot]:
        return [s for s in self.slots if s.parked]
