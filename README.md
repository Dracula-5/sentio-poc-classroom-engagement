# Classroom Engagement Heatmap & Group Analysis
**Sentio Mind · POC Assignment · Project 3 · Version 2**

Branch `Prudhvi_B23416` · upstream: https://github.com/Sentiodirector/sentio-poc-classroom-engagement · V1 as submitted: tag [`v1-submitted`](https://github.com/Dracula-5/sentio-poc-classroom-engagement/tree/v1-submitted)

`solution.py` reads a classroom video and measures how engaged the class is as a group. It scores every face in each 6-second window from gaze, eye openness and head pose, follows students across the video, maps engagement onto a 4×6 grid of the camera frame, and writes:

- `engagement_output.json`: the per-window scores, gaze split, zones, peak, trough and the three worst windows
- `engagement_report.html`: a dashboard that works offline: summary, engagement timeline, gaze chart, zone heatmap with the likely teacher zone, and face thumbnails for the three worst windows

`README_V2.md` lists every change from V1, with the reason for each and all test results.

## Quick start

Python 3.10 or 3.11 (MediaPipe has no wheel for newer versions).

```bash
python -m venv .venv
source .venv/bin/activate                     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install face_recognition==1.3.0 --no-deps  # dlib comes prebuilt from dlib-bin

python solution.py                            # analyses video_sample_1.mov in this folder
python solution.py path/to/any_video.mp4      # or any other video (.mov, .mp4, .avi)
python -m pytest -q                           # 30 tests
```

The JSON's `"video"` field records which file was analysed. `video_sample_1.mov` is not in the repository; it comes from the assignment's dataset link.

## How it works

1. **Sampling.** Every 15th frame is analysed (2 fps for a 30 fps video), grouped into 6-second windows.
2. **Face detection.** MediaPipe face detection, then the face_recognition HOG detector when MediaPipe finds nothing, then MTCNN if it is installed, plus a filtered Haar cascade. Overlapping boxes are merged.
3. **Face landmarks.** One MediaPipe Face Mesh pass per face gives the iris and eye points used for the next three signals.
4. **Signals.** Gaze from the iris position between the eye corners, plus the nose position for "down". Eye openness from the eye aspect ratio. Head pose from the nose offset between the eyes.
5. **Score.** Each face gets `forward_gaze × 40 + eye_openness × 0.25 + head_pose × 35` (0–100). A window's score is the mean of its faces, or 0 when no face is seen.
6. **Tracking.** A 128-number face embedding identifies each student across frames, so the person count reflects distinct people.
7. **Zones and teacher.** Each face is placed in a 4×6 zone (`R1C1`–`R4C6`). The likely teacher zone is the one with the most detections plus the most movement.

The brief writes `head_pose × 0.35`, which would make head pose worth at most 0.35 points. V2 uses `× 35`, as V1 did, so the three parts add up to 100.

## What changed from V1

| Area | V1 | V2 |
|---|---|---|
| Face detection | Haar cascade only | MediaPipe → HOG → MTCNN cascade, plus Haar; finds about twice as many faces |
| Gaze | Brightness of image halves (measured lighting) | Iris position from Face Mesh |
| Eye openness | Edge density | Eye aspect ratio from Face Mesh |
| Head pose | Copied from gaze | Its own measurement from landmarks |
| Person tracking | Position only, never expired (61 persons for 13–24 per window) | Face embeddings; tracks expire |
| Frame sampling | Accidentally sampled twice (about 1 fps) | Once, at a stated rate |
| Report | Chart.js from a CDN (blank offline) | Inline SVG and CSS; no scripts or external links |
| Video input | Fixed file name | Optional path argument |
| Tests | None | 30 pytest tests |

## Results

The assignment video was not available when V2 was finished, so the committed `engagement_output.json` and `engagement_report.html` come from a free stock clip ([Pexels 10602890](https://www.pexels.com/video/students-in-class-10602890/)). Running `python solution.py` on `video_sample_1.mov` replaces both files.

V2 was also compared with V1 on longer free stock sessions. Each one joins clips a single creator filmed in one room with the same students.

| Session | Length | V1 overall · score range · windows with no face found | V2 overall · score range · windows with no face found |
|---|---|---|---|
| University lecture | 2:33 | 72 · 44–100 · 0 | 64 · 41–87 · 0 |
| Exam room | 1:44 | 49 · 0–100 · 3 | 53 · 38–70 · 0 |
| High-school class | 2:35 | 37 · 0–100 · 9 | 60 · 35–84 · 0 |

V2's timeline follows what happens in the room. In the lecture it scores 76–78 while the professor talks and 70–84 while hands are up, then drops to 47–62 during laptop work and group chat. V1 found no face in 9 of the 26 high-school windows and scored each of them 0. The full comparison, including five shorter clips, is in `README_V2.md`.

**Speed.** On a 6-core laptop, V2 takes about 3–4 times the video's length on these sessions (the two 2.5-minute sessions took 8.3 and 9.2 minutes). Most of that time goes to face embeddings. V1 took seconds, but it missed many faces.

**Accuracy (hand-checked sample).** No labelled data came with the assignment, so 12 frames from these videos (62 visible faces) were checked by hand. Indicative only:

| | V1 | V2 |
|---|---|---|
| Face detection precision | 85% | 87% |
| Face detection recall | 37% | 63% |
| "Looking down": precision / recall | 67% / 12% | 100% / 53% |
| Gaze accuracy (forward / down / left / right) | 36% | 38% |
| Latency: face detection per frame | 96 ms | 102 ms median |
| Latency: whole video | 0.3–0.7× its length | 1.5–4× its length |

Method, per-direction results and the latency breakdown are in `README_V2.md` under Evaluation.

## The brief, point by point

| Requirement | Status |
|---|---|
| `python solution.py` writes the report and the JSON | Yes |
| JSON follows `classroom_engagement.json` | Every schema key is present, and `worst_3_windows` matches exactly. Kept from V1: `peak_window` and `trough_window` are full window objects (`engagement_score` rather than `score`, no `dominant_gaze`), and there are extra keys (`teacher_zone`, per-window zone counts and motion) |
| Function names unchanged | All 8 public functions keep their names and signatures |
| Score formula, window mean, 0 when no faces | Yes (head pose × 35, see above) |
| Zone formula with clamping | Yes, `get_zone` is unchanged |
| Report: summary, timeline with green/amber/red bands, 4×6 heatmap, worst-3 evidence | Yes |
| Works offline, no CDN | Yes: no scripts or external links (checked by a test) |
| Window size configurable, default 6 s | `WINDOW_SEC = 6` |
| Python 3.9+, no notebooks | Python 3.10 or 3.11, scripts only |
| mediapipe 0.10.14 | 0.10.18, because PyPI no longer serves 0.10.14 |
| Bonus: mark the teacher zone | Outlined and labelled in the heatmap. It is unreliable (see below) |

## Known limits

- **No validated accuracy.** The only check is the small hand-labelled sample above, so the scores show relative engagement over time, not a validated measure.
- **Left/right gaze misses head turns.** Gaze comes from the eyes alone, so a student who turns their head to look sideways is labelled "forward" (left/right recall 16%, V1 47%). The head turn is measured, and it lowers the score, but it is not used for the gaze label.
- **The teacher zone is usually wrong.** It is built from faces, and a teacher facing the class has their back to the camera. On the stock clips it picked a student zone every time a teacher was visible.
- **"Down" depends on the camera angle.** The `GAZE_V_THRESH` threshold sits close to the value a face looking straight ahead gives. On crops from the assignment video about half the students were labelled "down", while on the eye-level stock clips no face was wrongly called "down".
- **Person counts drift.** They run high when students turn or move a lot, and across camera cuts. They run low when students face away.
- **Zones are parts of the image, not seats.**

## Files

| File | What |
|---|---|
| `solution.py` | The pipeline. Settings are at the top of the file |
| `tests/test_solution.py` | 30 tests: maths, scoring, tracking, end-to-end runs |
| `README_V2.md` | Every V1 → V2 change with reasons, and all results |
| `requirements.txt` | Pinned libraries and install order |
| `engagement_output.json`, `engagement_report.html` | Output of the stock-clip run |
| `demo.mp4` | V1 screen recording |

*Sentio Mind · 2026*
