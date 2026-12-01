"""Render the tracked skeleton and detected serve phases onto a video (needs opencv)."""
from __future__ import annotations

import json
from pathlib import Path

from .analyzer import analyze_serve
from .cleaning import clean_keypoints

BONES = [("shoulder", "elbow"), ("elbow", "wrist"), ("hip", "knee"), ("knee", "ankle"), ("shoulder", "hip")]
LABELS = {"trophy": "MAX KNEE BEND", "toss_peak": "TOSS PEAK", "contact": "CONTACT"}


def draw_skeleton(img, frame: dict, hit: str):
    import cv2
    h, w = img.shape[:2]
    for side in ("l", "r"):
        color = (0, 200, 255) if side == hit else (255, 160, 0)  # hitting side highlighted
        for a, b in BONES:
            pa, pb = frame.get(f"{side}_{a}"), frame.get(f"{side}_{b}")
            if pa is None or pb is None:  # synthetic data only carries some joints
                continue
            cv2.line(img, (int(pa[0] * w), int(pa[1] * h)), (int(pb[0] * w), int(pb[1] * h)), color, 3)
        for j in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle"):
            p = frame.get(f"{side}_{j}")
            if p is None:
                continue
            cv2.circle(img, (int(p[0] * w), int(p[1] * h)), 5, (255, 255, 255), -1)


def render_overlay(video: str, keypoints: str, out: str, hand: str = "right", hold: int = 12,
                   slowmo: float = 1.0) -> str:
    import cv2
    import numpy as np

    data = json.loads(Path(keypoints).read_text())
    frames = data["frames"] if isinstance(data, dict) else data
    frames = clean_keypoints(frames)  # draw exactly what the analysis sees
    report = analyze_serve(frames, hand, data.get("fps", 30.0) if isinstance(data, dict) else 30.0, slowmo, clean=False)
    phases = report["phases"]

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    keyshots = {}
    i = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if i < len(frames) and frames[i] is not None:
            draw_skeleton(img, frames[i], hand[0])
        near = [(abs(i - v), k) for k, v in phases.items() if abs(i - v) <= hold]
        label = LABELS[min(near)[1]] if near else None  # nearest phase wins when windows overlap
        cv2.putText(img, f"frame {i}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        if label:
            cv2.putText(img, label, (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 255), 4)
        for k, v in phases.items():
            if i == v:
                keyshots[k] = img.copy()
        writer.write(img)
        i += 1
    cap.release()
    writer.release()

    if keyshots:  # side-by-side strip of the key moments, handy for a README
        order = [k for k in ("trophy", "toss_peak", "contact") if k in keyshots]
        small = [cv2.resize(keyshots[k], (w // 2, h // 2)) for k in order]
        cv2.imwrite(str(Path(out).with_name(Path(out).stem + "_phases.png")), np.hstack(small))
    return f"wrote {out} ({i} frames); trophy={phases['trophy']} toss_peak={phases['toss_peak']} contact={phases['contact']}"
