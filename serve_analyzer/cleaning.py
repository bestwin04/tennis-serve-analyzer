"""Temporal clean-up of raw pose keypoints.

Single-camera pose trackers occasionally swap left/right limbs (arms crossing, body turned away) or
produce one-frame outliers. A real limb cannot move a large fraction of the frame in 1/25 s, so we:

1. undo left/right swaps by comparing each frame with the previous *cleaned* frame,
2. hold joints that still jump implausibly at their last good position *relative to their parent joint*
   (for a few frames),
3. lightly smooth with a moving average.

Frames that are ``None`` (pose not found) are passed through unchanged.
"""
from __future__ import annotations

import math
from collections import defaultdict

# trackers relabel whole limb chains at once, so each chain is swapped as a unit
GROUPS = (("shoulder", "elbow", "wrist"), ("hip", "knee", "ankle"))


def _d(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


# child -> parent along each limb chain; outliers are judged relative to the parent so that a held
# joint still moves with the body and bones keep their length
PARENT = {"elbow": "shoulder", "wrist": "elbow", "knee": "hip", "ankle": "knee"}
ORDER = ("shoulder", "hip", "elbow", "knee", "wrist", "ankle")  # parents before children


def _hold_outliers(prev: dict, cur: dict, held: dict, max_jump: float, max_hold: int) -> None:
    for j in ORDER:
        for side in "lr":
            key = f"{side}_{j}"
            if key not in cur or key not in prev:
                continue
            parent = f"{side}_{PARENT[j]}" if j in PARENT else None
            if parent and parent in cur and parent in prev:
                rel_prev = (prev[key][0] - prev[parent][0], prev[key][1] - prev[parent][1])
                rel_cur = (cur[key][0] - cur[parent][0], cur[key][1] - cur[parent][1])
                bad = math.hypot(rel_cur[0] - rel_prev[0], rel_cur[1] - rel_prev[1]) > max_jump
                fixed = [cur[parent][0] + rel_prev[0], cur[parent][1] + rel_prev[1]]
            else:
                bad = _d(prev[key], cur[key]) > max_jump
                fixed = list(prev[key])
            if bad and held[key] < max_hold:
                cur[key] = fixed
                held[key] += 1
            else:
                held[key] = 0


def _undo_swaps(prev: dict, cur: dict, min_cost: float) -> dict:
    cur = dict(cur)
    for group in GROUPS:
        joints = [j for j in group if f"l_{j}" in prev and f"r_{j}" in prev and f"l_{j}" in cur and f"r_{j}" in cur]
        if not joints:
            continue
        keep = sum(_d(prev[f"l_{j}"], cur[f"l_{j}"]) + _d(prev[f"r_{j}"], cur[f"r_{j}"]) for j in joints)
        swap = sum(_d(prev[f"l_{j}"], cur[f"r_{j}"]) + _d(prev[f"r_{j}"], cur[f"l_{j}"]) for j in joints)
        if keep > min_cost and swap < 0.6 * keep:
            for j in joints:
                cur[f"l_{j}"], cur[f"r_{j}"] = cur[f"r_{j}"], cur[f"l_{j}"]
    return cur


def _smooth(frames: list, window: int) -> list:
    if window <= 1:
        return frames
    half = window // 2
    out = []
    for i, f in enumerate(frames):
        if f is None:
            out.append(None)
            continue
        nb = [frames[k] for k in range(max(0, i - half), min(len(frames), i + half + 1)) if frames[k] is not None]
        out.append({j: [sum(n[j][0] for n in nb if j in n) / sum(1 for n in nb if j in n),
                        sum(n[j][1] for n in nb if j in n) / sum(1 for n in nb if j in n)] for j in f})
    return out


def clean_keypoints(frames: list, max_jump: float = 0.08, max_hold: int = 5, window: int = 5) -> list:
    """Return a cleaned copy of ``frames`` (list of joint dicts / None). ``max_jump`` is in
    normalised image units per frame; ``window`` must be a positive odd integer (1 = no smoothing)."""
    if max_jump <= 0 or max_hold < 0:
        raise ValueError("max_jump must be > 0 and max_hold >= 0")
    if window < 1 or window % 2 == 0:
        raise ValueError("window must be a positive odd integer")

    out: list = []
    prev = None
    held: dict[str, int] = defaultdict(int)
    for f in frames:
        if f is None:
            out.append(None)
            continue
        cur = {k: [float(v[0]), float(v[1])] for k, v in f.items()
               if isinstance(v, (list, tuple)) and len(v) >= 2 and all(isinstance(x, (int, float)) for x in v[:2])}
        if prev is not None:
            cur = _undo_swaps(prev, cur, min_cost=max_jump)
            _hold_outliers(prev, cur, held, max_jump, max_hold)  # implausible jumps: hold last good pose
        out.append(cur)
        prev = cur
    return _smooth(out, window)
