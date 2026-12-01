"""Detect key serve phases from joint trajectories."""
from __future__ import annotations

from dataclasses import dataclass

from .geometry import angle_deg, moving_average


@dataclass(frozen=True)
class Phases:
    trophy: int   # deepest knee bend (loading phase) in the run-up to the toss peak
    toss_peak: int  # highest point of tossing hand
    contact: int  # highest point of hitting wrist


def knee_angles(frames: list[dict], side: str) -> list[float]:
    return [angle_deg(f[f"{side}_hip"], f[f"{side}_knee"], f[f"{side}_ankle"]) for f in frames]


def detect_phases(frames: list[dict], hand: str = "right", smooth: int = 3,
                  window: int | None = None) -> Phases:
    """``window``: if given, the trophy is the deepest knee bend within ``window`` frames before to
    ``window // 2`` frames after the toss peak (never after contact). Without it the whole run-up to
    contact is searched, which can pick an earlier, unrelated knee dip."""
    hit = hand[0]
    toss = "l" if hit == "r" else "r"
    wrist_y = moving_average([f[f"{hit}_wrist"][1] for f in frames], smooth)
    contact = min(range(len(frames)), key=lambda i: wrist_y[i])  # smallest y = highest
    toss_y = moving_average([f[f"{toss}_wrist"][1] for f in frames], smooth)
    toss_peak = min(range(len(frames)), key=lambda i: toss_y[i])
    knees = moving_average(knee_angles(frames, hit), smooth)

    lo, hi = 0, max(contact, 1)
    if window is not None:
        lo = max(0, toss_peak - window)
        hi = min(max(contact, 1), toss_peak + window // 2 + 1)
        if hi <= lo:  # toss peak is after contact (odd clip): fall back to the whole run-up
            lo, hi = 0, max(contact, 1)
    trophy = min(range(lo, hi), key=lambda i: knees[i])
    return Phases(trophy=trophy, toss_peak=toss_peak, contact=contact)
