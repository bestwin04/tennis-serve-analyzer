import pytest
from serve_analyzer.geometry import angle_deg
from serve_analyzer.phases import detect_phases, knee_angles
from serve_analyzer.synthetic import make_serve


@pytest.mark.parametrize("knee", [100, 125, 150])
def test_synthetic_knee_matches_requested(knee):
    frames = make_serve(knee_min=knee)
    assert min(knee_angles(frames, "r")) == pytest.approx(knee, abs=2.5)

def test_synthetic_elbow_at_contact():
    frames = make_serve(elbow_contact=160)
    ph = detect_phases(frames)
    f = frames[ph.contact]
    assert angle_deg(f["r_shoulder"], f["r_elbow"], f["r_wrist"]) == pytest.approx(160, abs=3)

def test_phase_order():
    ph = detect_phases(make_serve())
    assert ph.trophy < ph.contact
    assert ph.toss_peak <= ph.contact + 5

def test_contact_is_near_requested_time():
    n = 60
    ph = detect_phases(make_serve(n_frames=n, contact_t=0.7))
    assert abs(ph.contact - int(0.7 * (n - 1))) <= 3

def test_trophy_near_requested_time():
    n = 60
    ph = detect_phases(make_serve(n_frames=n, trophy_t=0.4, toss_t=0.5, contact_t=0.7))
    assert abs(ph.trophy - int(0.4 * (n - 1))) <= 3

def test_left_handed_works():
    frames = make_serve(hand="left")
    assert "l_wrist" in frames[0] and "r_wrist" in frames[0]
    ph = detect_phases(frames, "left")
    assert ph.trophy < ph.contact
