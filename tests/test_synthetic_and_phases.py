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


def _with_early_knee_dip(frames):
    """Add a deeper, unrelated knee bend long before the toss peak (e.g. a pre-serve bounce)."""
    out = [{k: list(v) for k, v in f.items()} for f in frames]
    for i in range(3, 8):
        out[i]["r_knee"][0] += 0.25       # push the knee forward -> much smaller knee angle
    return out

def test_early_knee_dip_fools_unwindowed_search():
    frames = _with_early_knee_dip(make_serve())
    assert detect_phases(frames).trophy < 10            # documents the failure mode

def test_toss_anchored_window_ignores_early_dip():
    frames = _with_early_knee_dip(make_serve())
    clean = detect_phases(make_serve(), window=9).trophy
    assert abs(detect_phases(frames, window=9).trophy - clean) <= 2

def test_window_never_extends_past_contact():
    ph = detect_phases(make_serve(), window=500)
    assert ph.trophy < ph.contact

def test_tiny_window_still_returns_valid_phase():
    ph = detect_phases(make_serve(), window=1)
    assert 0 <= ph.trophy < ph.contact
