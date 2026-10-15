"""People and vehicles with track ids, per frame: stock YOLO11n (COCO) + ByteTrack, one pass.

Classes: 0 person, 2 car, 5 bus, 7 truck. Vehicles are tracked too, so "parked" (a car box that barely moves)
can be decided per track later (plan §7). Person boxes shorter than min_person_h pixels are dropped: at night
they are mostly noise (rain, insects, IR glare).
Pose and object models from src/detect_track.py are not used here: the rules only need boxes and ids.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

NIGHT = Path(__file__).resolve().parent
COCO = {0: "person", 2: "car", 5: "bus", 7: "truck"}


@dataclass(frozen=True)
class Box:
    cls: str                                    # "person", "car", "bus" or "truck"
    conf: float
    xyxy: tuple[float, float, float, float]     # pixels
    tid: int | None = None                      # ByteTrack id (None: detected but not tracked yet)

    @property
    def foot(self) -> tuple[float, float]:
        """Bottom centre: where the person stands."""
        return ((self.xyxy[0] + self.xyxy[2]) / 2, self.xyxy[3])

    @property
    def height(self) -> float:
        return self.xyxy[3] - self.xyxy[1]


class DetectTrack:
    def __init__(self, weights: str, tracker: str, *, conf: float = 0.25, imgsz: int = 640, device: str = "cpu",
                 min_person_h: float = 25, classes: dict[int, str] = COCO):
        from ultralytics import YOLO   # imported here so tests of other modules don't need torch

        self._YOLO = YOLO
        self.weights = weights
        self.tracker = tracker
        self.conf = conf
        self.imgsz = imgsz
        self.device = device
        self.min_person_h = min_person_h
        self.classes = classes
        self.reset()

    def reset(self) -> None:
        """New video / reconnect: a fresh model is a fresh tracker state."""
        self.model = self._YOLO(self.weights)

    def step(self, frame: np.ndarray) -> list[Box]:
        r = self.model.track(frame, persist=True, tracker=self.tracker, conf=self.conf, imgsz=self.imgsz,
                             device=self.device, classes=list(self.classes), verbose=False)[0]
        b = r.boxes
        if b is None or len(b) == 0:
            return []
        ids = b.id.int().tolist() if b.id is not None else [None] * len(b)
        out = []
        for (x1, y1, x2, y2), c, k, tid in zip(b.xyxy.tolist(), b.conf.tolist(), b.cls.tolist(), ids):
            cls = self.classes[int(k)]
            if cls == "person" and y2 - y1 < self.min_person_h:
                continue
            out.append(Box(cls, round(c, 3), (x1, y1, x2, y2), tid))
        return out
