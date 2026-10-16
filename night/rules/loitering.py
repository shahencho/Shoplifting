"""Loitering near parked cars (plan §7).

"Near" = the person's foot point inside a parked car's box enlarged near_scale times.
Fires when, for one track:
  - its time near parked cars adds up to min_near_s (sum, not continuous), or
  - it spent at least min_visit_s near each of min_cars different cars (car to car, trying doors).
Track ids switch (a person behind a car comes back with a new id), so there is a fallback per car:
  - people (any ids) near the same car add up to slot_any_person_s; the sum restarts after forget_s with nobody near.
A person walking past several cars on the way to their own car stays under min_visit_s per car.
"""
from __future__ import annotations

from collections import defaultdict

from night.rules.common import Hit
from night.rules.geometry import inside, scale, union


class Loitering:
    def __init__(self, near_scale: float = 1.3, min_near_s: float = 20, min_cars: int = 2, min_visit_s: float = 3,
                 slot_any_person_s: float = 20, forget_s: float = 30, max_dt: float = 1.0):
        self.near_scale, self.min_near_s, self.min_cars, self.min_visit_s = near_scale, min_near_s, min_cars, min_visit_s
        self.slot_any_person_s, self.forget_s, self.max_dt = slot_any_person_s, forget_s, max_dt
        self.track_near: dict[int, dict[int, float]] = defaultdict(lambda: defaultdict(float))   # track -> slot -> s
        self.track_last: dict[int, float] = {}
        self.slot_near: dict[int, float] = defaultdict(float)        # slot -> s with anyone near
        self.slot_last: dict[int, float] = {}
        self.slot_since: dict[int, float] = {}
        self._t: float | None = None

    def near_slots(self, person, slots: list) -> list:
        return [s for s in slots if inside(person.foot, scale(s.box, self.near_scale))]

    def update(self, t: float, people: list, slots: list) -> list[Hit]:
        dt = 0.0 if self._t is None else min(self.max_dt, t - self._t)
        self._t = t
        hits, slots_hit = [], set()
        for p in people:
            near = self.near_slots(p, slots)
            for s in near:
                slots_hit.add(s.id)
                if p.tid is not None:
                    self.track_near[p.tid][s.id] += dt
                    self.track_last[p.tid] = t
            if p.tid is None or not near:
                continue
            visits = self.track_near[p.tid]
            total = sum(visits.values())
            cars = [sid for sid, v in visits.items() if v >= self.min_visit_s]
            if total >= self.min_near_s or len(cars) >= self.min_cars:
                why = (f"near {len(cars)} different cars" if len(cars) >= self.min_cars
                       else f"near parked cars for {total:.0f} s")
                hits.append(Hit("loitering", t, t - total, union([p.xyxy] + [s.box for s in near]),
                                {f"track:{p.tid}"} | {f"slot:{sid}" for sid in visits},
                                f"person {p.tid} {why} (cars {sorted(visits)})", [p.tid]))
        by_id = {s.id: s for s in slots}
        for sid in slots_hit:
            if t - self.slot_last.get(sid, -1e9) > self.forget_s:
                self.slot_near[sid], self.slot_since[sid] = 0.0, t
            self.slot_near[sid] += dt
            self.slot_last[sid] = t
            if self.slot_near[sid] >= self.slot_any_person_s and sid in by_id:
                who = [p for p in people if p.tid is not None and by_id[sid] in self.near_slots(p, slots)]
                hits.append(Hit("loitering", t, self.slot_since[sid], union([by_id[sid].box] + [p.xyxy for p in who]),
                                {f"slot:{sid}"} | {f"track:{p.tid}" for p in who},
                                f"people near car {sid} for {self.slot_near[sid]:.0f} s (any id)", [p.tid for p in who]))
        for tid in [k for k, v in self.track_last.items() if t - v > 120]:
            self.track_near.pop(tid, None), self.track_last.pop(tid, None)
        return hits
