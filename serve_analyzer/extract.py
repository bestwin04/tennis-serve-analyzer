"""Optional: extract keypoints from a video with MediaPipe Pose.

Install extras:  pip install mediapipe opencv-python
Output is the same JSON structure that ``analyze`` consumes.
"""
from __future__ import annotations

import json
from pathlib import Path

LANDMARKS = {
    "shoulder": ("LEFT_SHOULDER", "RIGHT_SHOULDER"), "elbow": ("LEFT_ELBOW", "RIGHT_ELBOW"),
    "wrist": ("LEFT_WRIST", "RIGHT_WRIST"), "hip": ("LEFT_HIP", "RIGHT_HIP"),
    "knee": ("LEFT_KNEE", "RIGHT_KNEE"), "ankle": ("LEFT_ANKLE", "RIGHT_ANKLE"),
}


def extract_video(video_path: str, out_json: str) -> int:
    import cv2  # lazy imports keep the core package dependency-free
    import mediapipe as mp

    pose = mp.solutions.pose
    names = pose.PoseLandmark
    frames = []
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    with pose.Pose(model_complexity=1) as p:
        while True:
            ok, img = cap.read()
            if not ok:
                break
            res = p.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            if not res.pose_landmarks:
                continue
            lm = res.pose_landmarks.landmark
            fr = {}
            for joint, (left, right) in LANDMARKS.items():
                fr[f"l_{joint}"] = [lm[names[left]].x, lm[names[left]].y]
                fr[f"r_{joint}"] = [lm[names[right]].x, lm[names[right]].y]
            frames.append(fr)
    cap.release()
    Path(out_json).write_text(json.dumps({"fps": fps, "frames": frames}))
    return len(frames)
