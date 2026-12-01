import math
import random
import pytest
from serve_analyzer.cleaning import clean_keypoints
from serve_analyzer.analyzer import analyze_serve
from serve_analyzer.synthetic import make_serve

JOINTS = ["shoulder", "elbow", "wrist", "hip", "knee", "ankle"]


def two_sided(n=40):
    """Smoothly moving two-armed, two-legged figure; l on the left (x small), r on the right."""
    frames = []
    for i in range(n):
        t = i / (n - 1)
        f = {}
        for side, x0 in (("l", 0.35), ("r", 0.65)):
            for k, j in enumerate(JOINTS):
                f[f"{side}_{j}"] = [x0 + 0.02 * math.sin(t * 3 + k), 0.2 + 0.12 * k + 0.05 * t]
        frames.append(f)
    return frames


def swap_arms(f):
    g = {k: list(v) for k, v in f.items()}
    for j in ("shoulder", "elbow", "wrist"):
        g[f"l_{j}"], g[f"r_{j}"] = g[f"r_{j}"], g[f"l_{j}"]
    return g


def err(a, b):
    return max(math.hypot(a[k][0] - b[k][0], a[k][1] - b[k][1]) for k in a)


def test_clean_input_unchanged_without_smoothing():
    f = two_sided()
    out = clean_keypoints(f, window=1)
    assert all(err(a, b) < 1e-9 for a, b in zip(f, out))

def test_arm_swap_is_undone():
    f = two_sided()
    bad = list(f)
    for i in range(10, 16):
        bad[i] = swap_arms(f[i])
    out = clean_keypoints(bad, window=1)
    assert max(err(a, b) for a, b in zip(f, out)) < 0.02

def test_leg_swap_is_undone():
    f = two_sided()
    bad = [dict(x) for x in f]
    for i in range(5, 12):
        for j in ("hip", "knee", "ankle"):
            bad[i][f"l_{j}"], bad[i][f"r_{j}"] = f[i][f"r_{j}"], f[i][f"l_{j}"]
    out = clean_keypoints(bad, window=1)
    assert max(err(a, b) for a, b in zip(f, out)) < 0.02

def test_single_frame_outlier_removed():
    f = two_sided()
    bad = [dict(x) for x in f]
    bad[20]["r_wrist"] = [0.0, 0.0]
    out = clean_keypoints(bad, window=1)
    assert err(out[20], f[20]) < 0.05

def test_persistent_move_is_eventually_accepted():
    f = two_sided()
    bad = [dict(x) for x in f]
    for i in range(20, 40):
        bad[i]["r_wrist"] = [0.9, 0.9]       # tracker (or athlete) really is somewhere else now
    out = clean_keypoints(bad, max_hold=3, window=1)
    assert out[39]["r_wrist"] == [0.9, 0.9]  # not held forever

def test_none_frames_preserved_and_do_not_break():
    f = two_sided()
    f[7] = None
    f[8] = None
    out = clean_keypoints(f)
    assert out[7] is None and out[8] is None and len(out) == len(f)

def test_smoothing_reduces_jitter():
    rng = random.Random(0)
    f = two_sided()
    noisy = [{k: [v[0] + rng.gauss(0, 0.01), v[1] + rng.gauss(0, 0.01)] for k, v in fr.items()} for fr in f]
    out = clean_keypoints(noisy, window=5)
    def jitter(fs):
        return sum(math.hypot(fs[i + 1]["r_wrist"][0] - fs[i]["r_wrist"][0], fs[i + 1]["r_wrist"][1] - fs[i]["r_wrist"][1])
                   for i in range(len(fs) - 1))
    assert jitter(out) < 0.6 * jitter(noisy)

def test_input_not_mutated():
    f = two_sided()
    snapshot = [{k: list(v) for k, v in x.items()} for x in f]
    clean_keypoints(f)
    assert f == snapshot

def test_partial_joint_frames_supported():
    out = clean_keypoints(make_serve())            # synthetic frames lack several joints
    assert len(out) == 60 and "l_elbow" not in out[0]

@pytest.mark.parametrize("kwargs", [{"max_jump": 0}, {"max_hold": -1}, {"window": 4}, {"window": 0}])
def test_invalid_params(kwargs):
    with pytest.raises(ValueError):
        clean_keypoints(two_sided(), **kwargs)

def test_analysis_robust_to_injected_swaps_and_dropouts():
    base = analyze_serve(make_serve())
    frames = make_serve()
    for i in (30, 31, 32):                          # tracker teleports the hitting wrist for 3 frames
        frames[i]["r_wrist"] = [0.0, 0.9]
    r = analyze_serve(frames)
    assert abs(r["phases"]["contact"] - base["phases"]["contact"]) <= 3
    assert r["metrics"]["contact_height_ratio"] == pytest.approx(base["metrics"]["contact_height_ratio"], abs=0.1)

def test_clean_false_skips_cleaning():
    frames = make_serve()
    for i in (30, 31, 32):
        frames[i]["r_wrist"] = [0.0, 5.0]           # absurdly low "wrist" spike
    raw = analyze_serve(frames, clean=False)
    cleaned = analyze_serve(frames, clean=True)
    assert raw["metrics"] != cleaned["metrics"] or raw["phases"] != cleaned["phases"]
