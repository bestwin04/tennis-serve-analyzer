"""Pose sequence loading and validation."""
from __future__ import annotations

import json
from pathlib import Path

from .errors import InvalidPoseData

ARM_JOINTS = ("shoulder", "elbow", "wrist")
LEG_JOINTS = ("hip", "knee", "ankle")
MIN_FRAMES = 10


def required_joints(hand: str) -> list[str]:
    if hand not in ("right", "left"):
        raise InvalidPoseData(f"hand must be 'right' or 'left', got {hand!r}")
    hit = hand[0]
    toss = "l" if hit == "r" else "r"
    names = [f"{hit}_{j}" for j in ARM_JOINTS + LEG_JOINTS]
    names += [f"{toss}_shoulder", f"{toss}_wrist"]
    return names


def validate(frames: list[dict], hand: str = "right") -> None:
    if not isinstance(frames, list) or len(frames) < MIN_FRAMES:
        raise InvalidPoseData(f"need a list of at least {MIN_FRAMES} frames")
    need = required_joints(hand)
    for i, fr in enumerate(frames):
        if not isinstance(fr, dict):
            raise InvalidPoseData(f"frame {i} is not an object")
        for name in need:
            pt = fr.get(name)
            if pt is None:
                raise InvalidPoseData(f"frame {i} missing joint '{name}'")
            if len(pt) < 2 or not all(isinstance(v, (int, float)) for v in pt[:2]):
                raise InvalidPoseData(f"frame {i} joint '{name}' has invalid coordinates")


def load_frames(path: str | Path) -> list[dict]:
    try:
        data = json.loads(Path(path).read_text())
    except json.JSONDecodeError as e:
        raise InvalidPoseData(f"invalid JSON: {e}") from e
    if isinstance(data, dict) and "frames" in data:
        data = data["frames"]
    return data


def load_fps(path: str | Path, default: float = 30.0) -> float:
    """fps stored in a keypoint JSON written by ``extract`` (else ``default``)."""
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return default
    fps = data.get("fps") if isinstance(data, dict) else None
    return float(fps) if isinstance(fps, (int, float)) and fps > 0 else default
