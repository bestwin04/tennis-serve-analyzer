from __future__ import annotations

from .errors import InvalidPoseData
from .metrics import compute_metrics
from .phases import detect_phases
from .pose import validate
from .report import build_report

MIN_CONTACT_RATIO = 1.15  # contact must be clearly above the shoulders to count as a serve


def analyze_serve(frames: list, hand: str = "right", fps: float = 30.0, slowmo: float = 1.0) -> dict:
    """Analyze one serve (a list of per-frame joint dicts; ``None`` = pose not detected).

    Returned ``phases`` are indices into the *original* list (i.e. video frame numbers).
    """
    if not isinstance(frames, list):
        raise InvalidPoseData("frames must be a list")
    idx = [i for i, f in enumerate(frames) if f is not None]
    compact = [frames[i] for i in idx]
    validate(compact, hand)

    phases = detect_phases(compact, hand)
    try:
        metrics = compute_metrics(compact, phases, hand, fps, slowmo)
    except ValueError as e:
        raise InvalidPoseData(str(e)) from e
    if metrics.contact_height_ratio < MIN_CONTACT_RATIO:
        raise InvalidPoseData(
            f"no overhead contact found: the hitting wrist peaks at only {metrics.contact_height_ratio:.2f}x "
            f"body span (need >= {MIN_CONTACT_RATIO}). The clip probably ends before contact.")

    report = build_report(metrics)
    report["phases"] = {"trophy": idx[phases.trophy], "toss_peak": idx[phases.toss_peak], "contact": idx[phases.contact]}
    report["frames_used"] = len(compact)
    report["frames_total"] = len(frames)
    return report
