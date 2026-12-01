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
