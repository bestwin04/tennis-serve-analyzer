# Tennis Serve Analyzer

Turns pose keypoints from a serve into biomechanics metrics, a 0-100 score, and coaching feedback. The analysis core is pure Python with no dependencies; an optional MediaPipe step extracts keypoints from video.

## What it measures
| Metric | Meaning |
|---|---|
| `knee_bend_deg` | smallest knee angle at the trophy position (lower = deeper bend) |
| `elbow_extension_deg` | elbow angle at contact (180 = fully straight) |
| `contact_height_ratio` | contact height above ground / standing shoulder height |
| `toss_height_ratio` | peak toss-hand height, same scale |
| `toss_to_contact_s`, `trophy_to_contact_s` | timing, from `--fps` |

Phases are detected automatically: **contact** = highest hitting wrist, **trophy** = deepest knee flexion before contact, **toss peak** = highest tossing wrist. Left and right-handed players are supported.

## Usage
```bash
python -m serve_analyzer.cli demo                      # synthetic serve
python -m serve_analyzer.cli demo --knee-min 170       # stiff legs -> lower score and advice
python -m serve_analyzer.cli analyze serve.json --hand right --fps 60

# from video (optional):  pip install -r requirements-video.txt
python -m serve_analyzer.cli extract my_serve.mp4 serve.json
```
Input JSON: `{"frames": [{"r_shoulder":[x,y], "r_elbow":[x,y], ... }, ...]}` with joints `{l,r}_{shoulder,elbow,wrist,hip,knee,ankle}` in image coordinates (y downward).

## Tests
```bash
pytest -q   # 49 tests
```
Tests use a forward-kinematics **synthetic serve generator** with known knee/elbow/toss values, so metric extraction is verified against ground truth (e.g. a requested 125 degree knee bend is recovered within 2.5 degrees).

## Limitations
Reference ranges are reasonable heuristics, not coaching-certified norms, and 2D keypoints from a single camera angle are approximate.
