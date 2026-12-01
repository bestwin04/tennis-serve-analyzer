"""Detect key serve phases from joint trajectories."""
from __future__ import annotations

from dataclasses import dataclass

from .geometry import angle_deg, moving_average


@dataclass(frozen=True)
class Phases:
    trophy: int   # deepest knee bend before contact
    toss_peak: int  # highest point of tossing hand
    contact: int  # highest point of hitting wrist


def knee_angles(frames: list[dict], side: str) -> list[float]:
    return [angle_deg(f[f"{side}_hip"], f[f"{side}_knee"], f[f"{side}_ankle"]) for f in frames]


def detect_phases(frames: list[dict], hand: str = "right", smooth: int = 3) -> Phases:
    hit = hand[0]
    toss = "l" if hit == "r" else "r"
    wrist_y = moving_average([f[f"{hit}_wrist"][1] for f in frames], smooth)
    contact = min(range(len(frames)), key=lambda i: wrist_y[i])  # smallest y = highest
    knees = moving_average(knee_angles(frames, hit), smooth)
    window = range(0, max(contact, 1))
    trophy = min(window, key=lambda i: knees[i])
    toss_y = moving_average([f[f"{toss}_wrist"][1] for f in frames], smooth)
    toss_peak = min(range(len(frames)), key=lambda i: toss_y[i])
    return Phases(trophy=trophy, toss_peak=toss_peak, contact=contact)
