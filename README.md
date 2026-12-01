# Tennis Serve Analyzer

Turns pose keypoints from a serve into biomechanics metrics, a 0-100 score, and coaching feedback. The analysis core is pure Python with no dependencies; an optional MediaPipe step extracts keypoints from video.

## What it measures
| Metric | Meaning |
|---|---|
| `knee_bend_deg` | smallest knee angle at the trophy position (lower = deeper bend) |
| `elbow_extension_deg` | elbow angle at contact (180 = fully straight) |
| `contact_height_ratio` | hitting-wrist height above the ankles at contact, divided by the athlete's body span (ankles to shoulders) **in that same frame**, so camera tilt, zoom and jumping don't distort it |
| `toss_height_ratio` | same measure for the tossing hand at its peak |
| `toss_to_contact_s`, `trophy_to_contact_s` | real-time seconds; pass `--slowmo N` for N-times slow-motion footage |

Phases are detected automatically: **contact** = highest hitting wrist, **toss peak** = highest tossing wrist, **trophy** (labelled "max knee bend" on the overlay) = deepest knee flexion in the ~1 s (real time) before the toss peak, i.e. the loading phase. It is a knee-angle proxy for the trophy position, not a pose classifier. Left and right-handed players are supported.

## Usage
```bash
python -m serve_analyzer.cli demo                      # synthetic serve
python -m serve_analyzer.cli demo --knee-min 170       # stiff legs -> lower score and advice
python -m serve_analyzer.cli analyze serve.json --hand right --fps 60

# from video (optional):  pip install -r requirements-video.txt
python -m serve_analyzer.cli extract my_serve.mp4 serve.json          # video -> keypoints (MediaPipe)
python -m serve_analyzer.cli analyze serve.json --hand right --slowmo 10
python -m serve_analyzer.cli overlay my_serve.mp4 serve.json out.mp4 --slowmo 10   # skeleton + phase labels on the video
```
`overlay` also writes `out_phases.png`, a strip of the trophy / toss-peak / contact frames, so you can see what was detected.

**Input clip requirements:** exactly one serve, from the ready position through contact; the whole body in frame; ideally a side or slightly oblique view. A clip that ends before contact is rejected with an error rather than scored.
Input JSON: `{"frames": [{"r_shoulder":[x,y], "r_elbow":[x,y], ... }, ...]}` with joints `{l,r}_{shoulder,elbow,wrist,hip,knee,ankle}` in image coordinates (y downward).

## Tests
```bash
pytest -q   # 87 tests
```
Tests use a forward-kinematics **synthetic serve generator** with known knee/elbow/toss values, so metric extraction is verified against ground truth (e.g. a requested 125 degree knee bend is recovered within 2.5 degrees).

## Keypoint clean-up
Single-camera trackers swap left/right limbs when arms cross or the body turns, which makes a skeleton overlay flicker. `cleaning.py` undoes swaps by comparing each frame to the previous cleaned frame, holds the last good position for physically impossible jumps (a few frames at most) and applies a light moving average. Analysis and overlay both use the cleaned data (`--raw` on `analyze` disables it).

## Tested on real footage
Run on a real 33-second slow-motion serve (825 frames, oblique camera that tilts, player jumps): the pose was found in every frame, trophy / toss peak / contact were detected at the right moments (verified against the overlay), and a 7-second slice that ended before contact was rejected. See `tests/` for the automated suite (87 tests).

## Limitations
Reference ranges are reasonable heuristics, not coaching-certified norms, and 2D keypoints from a single camera angle are approximate.

- When the legs cross (both ankles at the same x) a single-camera tracker cannot tell which leg is which; the cleaner keeps whichever labelling is continuous, so after such a crossing the left/right *colours* of the legs may be swapped. Elbow, wrist and phase detection are unaffected; `knee_bend_deg` reads the labelled hitting-side knee, so treat it as approximate on oblique views.
- Slow-motion factor is not detected automatically; pass `--slowmo`. Angles and heights don't depend on it.
- MediaPipe can swap left/right limbs when the player turns away from the camera; phase detection uses extremes (highest wrist, deepest knee bend), which is robust to brief swaps but not to long ones.
- Please don't commit third-party match footage or frames of real players to a public repo; use your own clips for demos.
