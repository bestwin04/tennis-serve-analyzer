"""Biomechanics metrics derived from phases."""
from __future__ import annotations

from dataclasses import dataclass, asdict

from .geometry import angle_deg
from .phases import Phases, knee_angles


@dataclass(frozen=True)
class Metrics:
    knee_bend_deg: float          # minimum knee angle at trophy (lower = deeper bend)
    elbow_extension_deg: float    # elbow angle at contact (180 = fully straight)
    contact_height_ratio: float   # contact reach above ground / standing shoulder height
    toss_height_ratio: float      # toss hand peak above ground / standing shoulder height
    toss_to_contact_s: float      # time between toss peak and contact (seconds)
    trophy_to_contact_s: float    # time from deepest bend to contact (seconds)

    def as_dict(self) -> dict:
        return {k: round(v, 3) for k, v in asdict(self).items()}


def compute_metrics(frames: list[dict], phases: Phases, hand: str = "right", fps: float = 30.0) -> Metrics:
    if fps <= 0:
        raise ValueError("fps must be positive")
    hit = hand[0]
    toss = "l" if hit == "r" else "r"
    f0 = frames[0]
    ground_y = max(f0[f"{hit}_ankle"][1], 1e-9)
    standing_h = f0[f"{hit}_ankle"][1] - f0[f"{hit}_shoulder"][1]
    if standing_h <= 0:
        raise ValueError("first frame must show an upright athlete (ankle below shoulder)")

    c = frames[phases.contact]
    elbow = angle_deg(c[f"{hit}_shoulder"], c[f"{hit}_elbow"], c[f"{hit}_wrist"])
    knee = knee_angles(frames, hit)[phases.trophy]
    contact_h = (ground_y - c[f"{hit}_wrist"][1]) / standing_h
    toss_h = (ground_y - frames[phases.toss_peak][f"{toss}_wrist"][1]) / standing_h
    return Metrics(
        knee_bend_deg=knee,
        elbow_extension_deg=elbow,
        contact_height_ratio=contact_h,
        toss_height_ratio=toss_h,
        toss_to_contact_s=abs(phases.contact - phases.toss_peak) / fps,
        trophy_to_contact_s=(phases.contact - phases.trophy) / fps,
    )
