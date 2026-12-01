"""Score metrics against reference ranges and produce coaching feedback."""
from __future__ import annotations

from dataclasses import dataclass

from .metrics import Metrics

# metric -> (low, high, tolerance, label, advice_if_low, advice_if_high)
RUBRIC = {
    "knee_bend_deg": (105.0, 150.0, 30.0, "Knee bend",
                      "Bend the knees less aggressively; excessive flexion costs timing.",
                      "Bend your knees more at the trophy position to load the legs."),
    "elbow_extension_deg": (165.0, 180.0, 40.0, "Elbow extension at contact",
                            "Reach up and extend the arm fully at contact.",
                            "Elbow is fully extended: good."),
    "contact_height_ratio": (1.30, 1.65, 0.30, "Contact height",
                             "Make contact higher: extend through the legs and reach up.",
                             "Contact point is unusually high; check tracking quality."),
    "toss_height_ratio": (1.25, 1.75, 0.35, "Toss height",
                          "Toss is low; raise the toss arm higher.",
                          "Toss is very high; it may hurt timing."),
    "toss_to_contact_s": (0.20, 0.60, 0.25, "Toss-to-contact time",
                          "Contact comes too soon after the toss peak; let the ball drop slightly.",
                          "Waiting too long after the toss peak; swing earlier."),
}


@dataclass(frozen=True)
class Finding:
    metric: str
    value: float
    score: float  # 0..1
    message: str


def score_metric(value: float, low: float, high: float, tol: float) -> float:
    """1.0 inside [low, high]; decays linearly to 0 at ``tol`` outside the range."""
    if low <= value <= high:
        return 1.0
    gap = low - value if value < low else value - high
    return max(0.0, 1.0 - gap / tol)


def build_report(m: Metrics) -> dict:
    findings = []
    for key, (lo, hi, tol, label, low_msg, high_msg) in RUBRIC.items():
        v = getattr(m, key)
        s = score_metric(v, lo, hi, tol)
        if s == 1.0:
            msg = f"{label}: {v:.2f} is in the target range ({lo}-{hi})."
        else:
            msg = f"{label}: {v:.2f} (target {lo}-{hi}). " + (low_msg if v < lo else high_msg)
        findings.append(Finding(key, v, s, msg))
    overall = round(100 * sum(f.score for f in findings) / len(findings), 1)
    return {
        "overall_score": overall,
        "grade": grade(overall),
        "metrics": m.as_dict(),
        "findings": [{"metric": f.metric, "score": round(f.score, 2), "message": f.message} for f in findings],
    }


def grade(score: float) -> str:
    for cutoff, g in ((90, "A"), (75, "B"), (60, "C"), (40, "D")):
        if score >= cutoff:
            return g
    return "F"
