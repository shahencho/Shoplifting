"""Small geometry helpers on (x1, y1, x2, y2) boxes and (x, y) points, in pixels."""
from __future__ import annotations

import math


def iou(a: tuple, b: tuple) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def scale(box: tuple, k: float) -> tuple:
    """The box enlarged k times around its centre."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    hw, hh = (box[2] - box[0]) * k / 2, (box[3] - box[1]) * k / 2
    return (cx - hw, cy - hh, cx + hw, cy + hh)


def inside(p: tuple, box: tuple) -> bool:
    return box[0] <= p[0] <= box[2] and box[1] <= p[1] <= box[3]


def dist(p: tuple, q: tuple) -> float:
    return math.hypot(p[0] - q[0], p[1] - q[1])


def center(box: tuple) -> tuple:
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def union(boxes: list[tuple]) -> tuple:
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def in_polygon(p: tuple, poly: list[tuple]) -> bool:
    """Ray casting; poly in the same units as p."""
    x, y, hit = p[0], p[1], False
    for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            hit = not hit
    return hit
