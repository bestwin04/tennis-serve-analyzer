from __future__ import annotations

from .metrics import compute_metrics
from .phases import detect_phases
from .pose import validate
from .report import build_report


def analyze_serve(frames: list[dict], hand: str = "right", fps: float = 30.0) -> dict:
    """Analyze one serve (a list of per-frame joint dicts) and return a report dict."""
    validate(frames, hand)
    phases = detect_phases(frames, hand)
    metrics = compute_metrics(frames, phases, hand, fps)
    report = build_report(metrics)
    report["phases"] = {"trophy": phases.trophy, "toss_peak": phases.toss_peak, "contact": phases.contact}
    return report
