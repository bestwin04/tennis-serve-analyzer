import json
import pytest
from serve_analyzer import analyze_serve, InvalidPoseData
from serve_analyzer.report import score_metric, grade
from serve_analyzer.synthetic import make_serve


def test_good_serve_scores_high():
    r = analyze_serve(make_serve())
    assert r["overall_score"] >= 85 and r["grade"] in ("A", "B")

def test_shallow_knees_penalized_and_advised():
    good = analyze_serve(make_serve(knee_min=125))
    bad = analyze_serve(make_serve(knee_min=170))
    assert bad["overall_score"] < good["overall_score"]
    msgs = " ".join(f["message"] for f in bad["findings"] if f["metric"] == "knee_bend_deg")
    assert "Bend your knees more" in msgs

def test_bent_elbow_penalized():
    bad = analyze_serve(make_serve(elbow_contact=120))
    f = next(x for x in bad["findings"] if x["metric"] == "elbow_extension_deg")
    assert f["score"] < 0.5

def test_low_toss_flagged():
    r = analyze_serve(make_serve(toss_height=0.9))
    f = next(x for x in r["findings"] if x["metric"] == "toss_height_ratio")
    assert f["score"] < 1 and "raise the toss arm" in f["message"].lower()

def test_fps_scales_timing():
    a = analyze_serve(make_serve(), fps=30)["metrics"]["trophy_to_contact_s"]
    b = analyze_serve(make_serve(), fps=60)["metrics"]["trophy_to_contact_s"]
    assert a == pytest.approx(2 * b, rel=0.01)

def test_report_is_json_serializable():
    json.dumps(analyze_serve(make_serve()))

def test_left_hand_matches_right_hand_scores():
    r = analyze_serve(make_serve(hand="right"), "right")["overall_score"]
    l = analyze_serve(make_serve(hand="left"), "left")["overall_score"]
    assert r == pytest.approx(l, abs=0.1)

@pytest.mark.parametrize("value,expected", [(120, 1.0), (105, 1.0), (140, 1.0), (170, 0.0), (122.5, 1.0), (87.5, 0.4167)])
def test_score_metric(value, expected):
    low, high, tol = 105.0, 140.0, 30.0
    assert score_metric(value, low, high, tol) == pytest.approx(expected, abs=1e-3)

@pytest.mark.parametrize("s,g", [(95, "A"), (80, "B"), (65, "C"), (45, "D"), (10, "F"), (90, "A"), (75, "B")])
def test_grade_boundaries(s, g):
    assert grade(s) == g

# --- validation ---
def test_too_few_frames():
    with pytest.raises(InvalidPoseData):
        analyze_serve(make_serve()[:5])

def test_missing_joint():
    frames = make_serve()
    del frames[3]["r_knee"]
    with pytest.raises(InvalidPoseData, match="r_knee"):
        analyze_serve(frames)

def test_bad_coordinates():
    frames = make_serve()
    frames[0]["r_wrist"] = ["a", "b"]
    with pytest.raises(InvalidPoseData):
        analyze_serve(frames)

def test_bad_hand():
    with pytest.raises(InvalidPoseData):
        analyze_serve(make_serve(), hand="both")

def test_non_list_input():
    with pytest.raises(InvalidPoseData):
        analyze_serve("nope")


# --- real-footage regressions ---
def _shift_scale(frames, dy=0.0, scale=1.0):
    return [{k: [v[0] * scale, v[1] * scale + dy] for k, v in f.items()} for f in frames]

def test_heights_invariant_to_camera_tilt_and_zoom():
    base = analyze_serve(make_serve())["metrics"]
    moved = analyze_serve(_shift_scale(make_serve(), dy=0.3, scale=0.6))["metrics"]
    assert moved["contact_height_ratio"] == pytest.approx(base["contact_height_ratio"], abs=0.01)
    assert moved["toss_height_ratio"] == pytest.approx(base["toss_height_ratio"], abs=0.01)

def test_clip_ending_before_contact_is_rejected():
    # a clip that stops before the arm goes overhead must not produce a confident score
    with pytest.raises(InvalidPoseData, match="no overhead contact"):
        analyze_serve(make_serve(n_frames=60)[:22])

def test_slowmo_scales_timing_but_not_angles():
    a = analyze_serve(make_serve(), slowmo=1)["metrics"]
    b = analyze_serve(make_serve(), slowmo=10)["metrics"]
    assert b["trophy_to_contact_s"] == pytest.approx(a["trophy_to_contact_s"] / 10, rel=0.02)
    assert b["knee_bend_deg"] == a["knee_bend_deg"]

@pytest.mark.parametrize("bad", [0, -2])
def test_invalid_slowmo(bad):
    with pytest.raises(InvalidPoseData):
        analyze_serve(make_serve(), slowmo=bad)

def test_missing_frames_are_skipped_and_indices_map_back():
    frames = make_serve()
    clean = analyze_serve(frames)["phases"]
    gappy = list(frames)
    for i in (2, 5, 6):
        gappy[i] = None
    r = analyze_serve(gappy)
    assert r["frames_used"] == len(frames) - 3 and r["frames_total"] == len(frames)
    assert abs(r["phases"]["contact"] - clean["contact"]) <= 1  # indices refer to the original video

def test_too_many_missing_frames_rejected():
    frames = [None] * 55 + make_serve()[:5]
    with pytest.raises(InvalidPoseData):
        analyze_serve(frames)
