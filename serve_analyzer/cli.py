from __future__ import annotations

import argparse
import json
import sys

from .analyzer import analyze_serve
from .errors import InvalidPoseData
from .pose import load_fps, load_frames
from .synthetic import make_serve


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="serve-analyzer")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze", help="analyze a keypoint JSON file")
    a.add_argument("file")
    a.add_argument("--hand", default="right", choices=["right", "left"])
    a.add_argument("--fps", type=float, default=None, help="default: fps stored in the JSON, else 30")
    a.add_argument("--raw", action="store_true", help="skip swap-fixing / smoothing of the keypoints")
    a.add_argument("--slowmo", type=float, default=1.0, help="footage is Nx slower than real time (e.g. 10)")
    d = sub.add_parser("demo", help="analyze a generated demo serve")
    d.add_argument("--knee-min", type=float, default=125.0)
    d.add_argument("--elbow", type=float, default=175.0)
    o = sub.add_parser("overlay", help="draw the tracked skeleton and detected phases onto the video")
    o.add_argument("video")
    o.add_argument("keypoints", help="JSON from `extract`")
    o.add_argument("out", help="output .mp4 (a *_phases.png strip is written next to it)")
    o.add_argument("--hand", default="right", choices=["right", "left"])
    o.add_argument("--slowmo", type=float, default=1.0, help="same value you pass to `analyze`")
    e = sub.add_parser("extract", help="video -> keypoint JSON (needs mediapipe)")
    e.add_argument("video")
    e.add_argument("out")
    e.add_argument("--model", help="path to a pose_landmarker .task file (default: auto-download)")
    args = p.parse_args(argv)

    try:
        if args.cmd == "analyze":
            fps = args.fps or load_fps(args.file)
            print(json.dumps(analyze_serve(load_frames(args.file), args.hand, fps, args.slowmo, clean=not args.raw), indent=2))
        elif args.cmd == "demo":
            print(json.dumps(analyze_serve(make_serve(knee_min=args.knee_min, elbow_contact=args.elbow)), indent=2))
        elif args.cmd == "overlay":
            from .overlay import render_overlay
            print(render_overlay(args.video, args.keypoints, args.out, args.hand, slowmo=args.slowmo))
        else:
            from .extract import extract_video
            print(f"wrote {extract_video(args.video, args.out, args.model)} frames to {args.out}")
    except (InvalidPoseData, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
