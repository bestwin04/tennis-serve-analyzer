"""Optional: extract keypoints from a video with MediaPipe's PoseLandmarker (Tasks API).

Install extras:  pip install -r requirements-video.txt
The first run downloads a ~9 MB pose model to ~/.cache/serve_analyzer/ (or pass --model PATH).
Output is the JSON that ``analyze`` consumes: {"fps": ..., "frames": [...]}.
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_full/float16/latest/pose_landmarker_full.task")
DEFAULT_MODEL = Path.home() / ".cache" / "serve_analyzer" / "pose_landmarker_full.task"

# MediaPipe pose landmark indices (stable across versions)
LANDMARK_INDEX = {
    "l_shoulder": 11, "r_shoulder": 12, "l_elbow": 13, "r_elbow": 14,
    "l_wrist": 15, "r_wrist": 16, "l_hip": 23, "r_hip": 24,
    "l_knee": 25, "r_knee": 26, "l_ankle": 27, "r_ankle": 28,
}


def landmarks_to_frame(landmarks) -> dict:
    """Convert one pose's landmark list (objects with .x/.y) to our joint dict."""
    return {name: [float(landmarks[i].x), float(landmarks[i].y)] for name, i in LANDMARK_INDEX.items()}


def ensure_model(path: str | Path | None = None) -> Path:
    p = Path(path) if path else DEFAULT_MODEL
    if p.exists():
        return p
    if path:
        raise FileNotFoundError(f"model file not found: {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading pose model to {p} ...")
    urllib.request.urlretrieve(MODEL_URL, p)
    return p


def extract_video(video_path: str, out_json: str, model_path: str | None = None) -> int:
    import cv2  # lazy imports keep the core package dependency-free
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    if not Path(video_path).exists():
        raise FileNotFoundError(f"video not found: {video_path}")
    model = ensure_model(model_path)
    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    )
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames, total, i = [], 0, 0
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            total += 1
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(image, int(i * 1000 / fps))
            i += 1
            # keep None for undetected frames so indices stay aligned with video frames
            frames.append(landmarks_to_frame(result.pose_landmarks[0]) if result.pose_landmarks else None)
    cap.release()
    Path(out_json).write_text(json.dumps({"fps": fps, "frames": frames}))
    found = sum(f is not None for f in frames)
    print(f"pose found in {found}/{total} frames (video fps={fps:.1f})")
    return found
