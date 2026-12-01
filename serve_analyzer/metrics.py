"""Biomechanics metrics derived from phases.

Heights are normalised *per frame* by the athlete's own body span (ankle to shoulder line in that
frame), so camera tilt, zoom and jumping do not distort them.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

from .geometry import angle_deg
from .phases import Phases, knee_angles


@dataclass(frozen=True)
class Metrics:
    knee_bend_deg: float          # minimum knee angle at trophy (lower = deeper bend)
    elbow_extension_deg: float    # elbow angle at contact (180 = fully straight)
    contact_height_ratio: float   # hitting wrist height above ankles / body span, at contact
    toss_height_ratio: float      # tossing wrist height above ankles / body span, at toss peak
    toss_to_contact_s: float      # real-time seconds between toss-hand peak and contact
    trophy_to_contact_s: float    # real-time seconds from deepest knee bend to contact

    def as_dict(self) -> dict:
        return {k: round(v, 3) for k, v in asdict(self).items()}


def _height_ratio(frame: dict, wrist_key: str, hit: str, toss: str) -> float:
    ankle_y = frame[f"{hit}_ankle"][1]
    shoulder_y = (frame[f"{hit}_shoulder"][1] + frame[f"{toss}_shoulder"][1]) / 2
    span = ankle_y - shoulder_y
    if span <= 0:
        raise ValueError("athlete not upright in this frame (shoulders below ankles)")
    return (ankle_y - frame[wrist_key][1]) / span


def compute_metrics(frames: list[dict], phases: Phases, hand: str = "right",
                    fps: float = 30.0, slowmo: float = 1.0) -> Metrics:
    """``slowmo`` = how many times slower than real time the footage is (10 for 10x slow motion)."""
    if fps <= 0:
        raise ValueError("fps must be positive")
    if slowmo <= 0:
        raise ValueError("slowmo must be positive")
    hit = hand[0]
    toss = "l" if hit == "r" else "r"
    seconds_per_frame = 1.0 / (fps * slowmo)

    c = frames[phases.contact]
    elbow = angle_deg(c[f"{hit}_shoulder"], c[f"{hit}_elbow"], c[f"{hit}_wrist"])
    knee = knee_angles(frames, hit)[phases.trophy]
    return Metrics(
        knee_bend_deg=knee,
        elbow_extension_deg=elbow,
        contact_height_ratio=_height_ratio(c, f"{hit}_wrist", hit, toss),
        toss_height_ratio=_height_ratio(frames[phases.toss_peak], f"{toss}_wrist", hit, toss),
        toss_to_contact_s=abs(phases.contact - phases.toss_peak) * seconds_per_frame,
        trophy_to_contact_s=(phases.contact - phases.trophy) * seconds_per_frame,
    )
