from __future__ import annotations

from .cleaning import clean_keypoints
from .errors import InvalidPoseData
from .metrics import compute_metrics
from .phases import detect_phases
from .pose import validate
from .report import build_report

MIN_CONTACT_RATIO = 1.15  # contact must be clearly above the shoulders to count as a serve


def analyze_serve(frames: list, hand: str = "right", fps: float = 30.0, slowmo: float = 1.0,
                  clean: bool = True) -> dict:
    """Analyze one serve (a list of per-frame joint dicts; ``None`` = pose not detected).

    ``clean=True`` first undoes left/right swaps and smooths tracker noise (see ``cleaning.py``).
    Returned ``phases`` are indices into the *original* list (i.e. video frame numbers).
    """
    if not isinstance(frames, list):
        raise InvalidPoseData("frames must be a list")
    validate([f for f in frames if f is not None], hand)  # reject malformed input before touching it
    if clean:
        frames = clean_keypoints(frames)
    idx = [i for i, f in enumerate(frames) if f is not None]
    compact = [frames[i] for i in idx]

    # loading phase = deepest knee bend in the ~1 s (real time) leading up to the toss peak
    phases = detect_phases(compact, hand, window=max(5, round(1.0 * fps * slowmo)))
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
