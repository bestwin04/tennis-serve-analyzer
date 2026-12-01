import json
from types import SimpleNamespace
import pytest
from serve_analyzer.extract import LANDMARK_INDEX, ensure_model, extract_video, landmarks_to_frame
from serve_analyzer.pose import load_fps
from serve_analyzer.cli import main
from serve_analyzer.synthetic import make_serve


def _fake_landmarks():
    return [SimpleNamespace(x=i / 100, y=i / 50) for i in range(33)]

def test_landmarks_to_frame_maps_indices():
    f = landmarks_to_frame(_fake_landmarks())
    assert set(f) == set(LANDMARK_INDEX)
    assert f["r_wrist"] == [0.16, 0.32] and f["l_ankle"] == [0.27, 0.54]

def test_mediapipe_indices_are_correct():
    assert LANDMARK_INDEX["l_shoulder"] == 11 and LANDMARK_INDEX["r_shoulder"] == 12
    assert LANDMARK_INDEX["r_hip"] == 24 and LANDMARK_INDEX["r_ankle"] == 28

def test_extracted_frames_are_analyzable():
    # frame dict shape produced by extraction passes validation
    from serve_analyzer.pose import validate
    frames = [landmarks_to_frame(_fake_landmarks())] * 12
    validate(frames, "right")

def test_ensure_model_missing_explicit_path(tmp_path):
    with pytest.raises(FileNotFoundError):
        ensure_model(tmp_path / "nope.task")

def test_ensure_model_existing_path(tmp_path):
    p = tmp_path / "m.task"; p.write_bytes(b"x")
    assert ensure_model(p) == p

def test_extract_missing_video(tmp_path):
    pytest.importorskip("cv2"); pytest.importorskip("mediapipe")
    with pytest.raises(FileNotFoundError):
        extract_video(str(tmp_path / "no.mp4"), str(tmp_path / "o.json"))

def test_load_fps(tmp_path):
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"fps": 25.0, "frames": []}))
    assert load_fps(p) == 25.0
    p.write_text(json.dumps({"frames": []}))
    assert load_fps(p) == 30.0
    assert load_fps(tmp_path / "missing.json") == 30.0

def test_cli_uses_fps_from_file(tmp_path, capsys):
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"fps": 60.0, "frames": make_serve()}))
    assert main(["analyze", str(p)]) == 0
    t60 = json.loads(capsys.readouterr().out)["metrics"]["trophy_to_contact_s"]
    assert main(["analyze", str(p), "--fps", "30"]) == 0
    t30 = json.loads(capsys.readouterr().out)["metrics"]["trophy_to_contact_s"]
    assert t30 == pytest.approx(2 * t60, rel=0.01)
