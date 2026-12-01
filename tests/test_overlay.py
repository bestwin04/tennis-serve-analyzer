import json
import pytest
from serve_analyzer.synthetic import make_serve

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")


def _make_video(path, n, w=320, h=240, fps=25):
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert wr.isOpened()
    for _ in range(n):
        wr.write(np.full((h, w, 3), 80, dtype=np.uint8))
    wr.release()


def test_overlay_writes_video_and_phase_strip(tmp_path):
    from serve_analyzer.overlay import render_overlay
    frames = make_serve(n_frames=60)
    vid, kp, out = tmp_path / "in.mp4", tmp_path / "kp.json", tmp_path / "out.mp4"
    _make_video(vid, 60)
    kp.write_text(json.dumps({"fps": 25, "frames": frames}))
    msg = render_overlay(str(vid), str(kp), str(out))
    assert out.exists() and out.stat().st_size > 0
    assert (tmp_path / "out_phases.png").exists()
    cap = cv2.VideoCapture(str(out))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 60
    assert "contact=" in msg

def test_overlay_missing_video(tmp_path):
    from serve_analyzer.overlay import render_overlay
    kp = tmp_path / "kp.json"
    kp.write_text(json.dumps({"fps": 25, "frames": make_serve()}))
    with pytest.raises(FileNotFoundError):
        render_overlay(str(tmp_path / "nope.mp4"), str(kp), str(tmp_path / "o.mp4"))

def test_overlay_cli_error_returns_2(tmp_path):
    from serve_analyzer.cli import main
    kp = tmp_path / "kp.json"
    kp.write_text(json.dumps({"fps": 25, "frames": make_serve()}))
    assert main(["overlay", str(tmp_path / "nope.mp4"), str(kp), str(tmp_path / "o.mp4")]) == 2


def test_overlay_and_analyze_agree_on_phases(tmp_path):
    from serve_analyzer.overlay import render_overlay
    from serve_analyzer.analyzer import analyze_serve
    frames = make_serve(n_frames=80)
    vid, kp = tmp_path / "in.mp4", tmp_path / "kp.json"
    _make_video(vid, 80)
    kp.write_text(json.dumps({"fps": 25, "frames": frames}))
    msg = render_overlay(str(vid), str(kp), str(tmp_path / "o.mp4"), slowmo=4)
    ph = analyze_serve(frames, fps=25, slowmo=4)["phases"]
    assert f"trophy={ph['trophy']}" in msg and f"contact={ph['contact']}" in msg
