"""Pure geometry / signal helpers (image coordinates: y grows downward)."""
from __future__ import annotations

import math
from typing import Sequence

Point = Sequence[float]


def angle_deg(a: Point, b: Point, c: Point) -> float:
    """Interior angle at vertex ``b`` formed by a-b-c, in degrees [0, 180]."""
    v1 = (a[0] - b[0], a[1] - b[1])
    v2 = (c[0] - b[0], c[1] - b[1])
    n1, n2 = math.hypot(*v1), math.hypot(*v2)
    if n1 == 0 or n2 == 0:
        raise ValueError("degenerate segment: zero-length limb")
    cos = (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def distance(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def moving_average(values: Sequence[float], window: int = 3) -> list[float]:
    """Centered moving average; edges use a shrunk window. window must be odd >= 1."""
    if window < 1 or window % 2 == 0:
        raise ValueError("window must be a positive odd integer")
    half = window // 2
    out = []
    for i in range(len(values)):
        lo, hi = max(0, i - half), min(len(values), i + half + 1)
        seg = values[lo:hi]
        out.append(sum(seg) / len(seg))
    return out
