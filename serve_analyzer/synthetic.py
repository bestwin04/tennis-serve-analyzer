"""Generate synthetic serve keypoints with controllable biomechanics (for demos and tests)."""
from __future__ import annotations

import math

THIGH, SHIN, TORSO, UPPER, FORE = 0.25, 0.25, 0.30, 0.17, 0.15


def _lerp(a, b, t):
    return a + (b - a) * t


def _knee_pose(theta_deg: float, ground_y: float = 1.0, x: float = 0.0):
    """Ankle on ground; return hip & knee for a knee angle theta (forward = +x)."""
    th = math.radians(theta_deg)
    d = math.sqrt(THIGH**2 + SHIN**2 - 2 * THIGH * SHIN * math.cos(th))  # ankle->hip
    ankle = (x, ground_y)
    hip = (x, ground_y - d)
    # knee lies forward of the ankle-hip line; angle at ankle between shin and ankle->hip
    cos_a = (SHIN**2 + d**2 - THIGH**2) / (2 * SHIN * d)
    a = math.acos(max(-1, min(1, cos_a)))
    knee = (x + SHIN * math.sin(a), ground_y - SHIN * math.cos(a))
    return ankle, knee, hip


def _arm(shoulder, upper_dir_deg: float, elbow_deg: float):
    """upper_dir_deg: direction of upper arm, 0 = straight up, 90 = forward, 180 = down.
    elbow_deg: interior elbow angle (180 = straight)."""
    u = math.radians(upper_dir_deg)
    elbow = (shoulder[0] + UPPER * math.sin(u), shoulder[1] - UPPER * math.cos(u))
    # forearm direction: continue upper direction, bent by (180 - elbow) toward the head
    f = u - math.radians(180 - elbow_deg)
    wrist = (elbow[0] + FORE * math.sin(f), elbow[1] - FORE * math.cos(f))
    return elbow, wrist


def make_serve(
    n_frames: int = 60,
    hand: str = "right",
    knee_min: float = 125.0,
    elbow_contact: float = 175.0,
    toss_height: float = 1.45,
    contact_upper_dir: float = 8.0,
    trophy_t: float = 0.45,
    toss_t: float = 0.55,
    contact_t: float = 0.70,
) -> list[dict]:
    """Return per-frame joints. Serve direction is +x; image y grows downward."""
    hit = hand[0]
    toss = "l" if hit == "r" else "r"
    frames = []
    for i in range(n_frames):
        t = i / (n_frames - 1)
        if t <= trophy_t:
            knee = _lerp(175, knee_min, t / trophy_t)
            upper = _lerp(170, 95, t / trophy_t)
            elbow_a = _lerp(170, 90, t / trophy_t)
        elif t <= contact_t:
            k = (t - trophy_t) / (contact_t - trophy_t)
            knee = _lerp(knee_min, 178, k)
            upper = _lerp(95, contact_upper_dir, k)
            elbow_a = _lerp(90, elbow_contact, k)
        else:
            k = min(1.0, (t - contact_t) / (1 - contact_t))
            knee = 178
            upper = _lerp(contact_upper_dir, 150, k)
            elbow_a = _lerp(elbow_contact, 120, k)
        ankle, kn, hip = _knee_pose(knee)
        shoulder = (hip[0] + 0.02, hip[1] - TORSO)
        elbow, wrist = _arm(shoulder, upper, elbow_a)

        # tossing arm: rises to toss_height (ratio of standing shoulder height) then drops
        standing_h = 1.0 - (1.0 - (SHIN + THIGH) - TORSO)  # ankle y - shoulder y when straight
        peak_y = 1.0 - toss_height * standing_h
        base_y = shoulder[1] + 0.2
        if t <= toss_t:
            ty = _lerp(base_y, peak_y, t / toss_t)
        else:
            ty = _lerp(peak_y, base_y, min(1.0, (t - toss_t) / (1 - toss_t) * 2))
        toss_wrist = (shoulder[0] + 0.05, ty)

        frames.append({
            f"{hit}_shoulder": list(shoulder), f"{hit}_elbow": list(elbow), f"{hit}_wrist": list(wrist),
            f"{hit}_hip": list(hip), f"{hit}_knee": list(kn), f"{hit}_ankle": list(ankle),
            f"{toss}_shoulder": [shoulder[0], shoulder[1]], f"{toss}_wrist": list(toss_wrist),
        })
    return frames
