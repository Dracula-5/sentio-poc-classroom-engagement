# Classroom Engagement: V2

V2 upgrades the V1 CPU-only OpenCV baseline (tag `v1-submitted`). The inputs and outputs are unchanged: `python solution.py` reads `video_sample_1.mov` and writes `engagement_output.json` (same keys as V1) and `engagement_report.html`. No function was renamed and no signature changed; all new code is in private `_helpers`.

## What changed

| Area | V1 | V2 | Why |
|---|---|---|---|
| Frame sampling | Every 5th frame in `__main__`, then every 5th of those again in `process_window` (about 1 fps by accident) | Sampled once in `__main__` with `SAMPLE_EVERY_N = 15` (2 fps at 30 fps). `process_window` uses every frame it gets. The effective fps is printed at startup | Fixes the double-sampling bug and makes the rate explicit |
| Face detection | Haar cascade + 5 filters | MediaPipe Face Detection (full range) → face_recognition HOG (only if MediaPipe found nothing) → MTCNN ≥ 0.85 (only if both found nothing, skipped if not installed), plus the filtered Haar cascade as a supplement. Boxes merged with IoU-NMS at 0.40, ranked by area | Haar misses turned and small faces. The detectors' confidences aren't comparable, so NMS ranks by box area |
| Face crop | Exact box | `bbox` stays the detector box (used for zones). `face_crop` is padded 15 % per side | Face Mesh and dlib need some context around the face |
| Gaze | Brightness of the left/right/top/bottom halves | Face Mesh iris position (468/473) between the eye corners, averaged over both eyes. Nose-tip position between forehead and chin for "down". V1 method kept as fallback | V1 produced a lopsided split (1,080 left vs 269 right) that measured lighting, not gaze |
| Eye openness | Canny edge density | Eye Aspect Ratio from 6 Face Mesh points per eye, mapped `EAR 0.10 → 0`, `0.35 → 100`. V1 method kept as fallback | The brief asks for openness "from face mesh" |
| Head pose | Copied from gaze (`gaze == "forward"`) | Yaw = nose offset from the eye-corner midpoint ÷ eye distance. Facing = \|yaw\| < 0.30 and not tilted down. Falls back to gaze when there are no landmarks | Head pose is now an independent signal |
| Landmarks | none | One Face Mesh pass per face, cached by crop hash and shared by gaze, EAR and head pose | Avoids running Face Mesh three times per face |
| Identity tracking | Centroid within 60 px. The observation index reset every window, so tracks never expired | 128-d face_recognition embedding, L2 < 0.55 (centroid ≤ 60 px fallback when either side has no embedding). Embedding updated as `0.7·old + 0.3·new`. Global sampled-frame counter, tracks expire after 12 sampled frames | V1 reported 61 persons while each window saw 13–24 |
| Motion | Distance between any two faces in the same zone | Distance each matched person moved since last seen, added to their zone | Measures actual movement, not distance between different people |
| Teacher zone | Most detections, motion only as tie-break | `detections/max + mean_motion_var/max_mean_motion_var` over the 24 zones. `None` if nothing was detected | The brief says "most detections **and** highest motion variance" |
| Report | Chart.js from a CDN (blank offline) | Inline SVG timeline (minutes on x, 0–100 on y, green/amber/red bands) and stacked gaze bars, with hover tooltips and a data table. Zones that never had a face show grey "no faces". Worst windows show m:ss, score and face collage. No scripts, no external URLs | Brief: "must work offline, no CDN" |
| Emotion | none | Optional DeepFace boost (+15 happy/surprise, −10 sad/angry/disgust/fear), off by default (`USE_EMOTION = False`) | Experimental. Needs TensorFlow |
| Speed | n/a | Embeddings run in a small process pool (`EMBED_WORKERS`, default min(6, CPUs − 1)) while Face Mesh scores the same frame | The `dlib-bin` wheel is built without BLAS (~0.4 s per face) and holds the GIL. Results are identical to serial |
| Robustness | n/a | Every estimator returns a safe value on empty, tiny or noise crops. The video is read to the end even when the container misreports its frame count. A leftover tail under half a window joins the previous window, and a tail with no sampled frame is dropped | Never crash mid-video; no 1-second or empty "window" can become the peak or trough |
| Tests | none | `tests/test_solution.py`: 30 pytest tests (zones, NMS, EAR/iris maths, score formula, tracking, teacher zone, synthetic end-to-end runs, real-face checks) | Regression safety |

## Score formula

```
face_engagement = forward_gaze × 40 + eye_openness × 0.25 + head_pose × 35   (clipped to 0–100)
forward_gaze = 1 if gaze == "forward" else 0.25
head_pose    = 1.0 if the head faces the camera else 0.3
```

The brief writes `head_pose × 0.35`. That would make head pose worth at most 0.35 points, so V2 uses **× 35**, which makes the three terms sum to 100 (40 + 25 + 35). V1 used × 35 as well. A window's score is the mean of all face scores in it, or 0 when no face was seen.

## Run

Python 3.10 or 3.11 (MediaPipe has no wheel for 3.13).

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install face_recognition==1.3.0 --no-deps             # dlib comes from dlib-bin
python solution.py                                        # needs video_sample_1.mov in this folder
python solution.py path/to/any_video.mp4                  # or analyse any other video
```

Any format OpenCV can read works (`.mov`, `.mp4`, `.avi`). The outputs are always `engagement_output.json` and `engagement_report.html`, and the JSON `"video"` field records which file was analysed.

Optional: `pip install mtcnn deepface` (needs TensorFlow) enables the third detector and, with `USE_EMOTION = True`, the emotion boost. Without them the code skips both.

Main settings at the top of `solution.py`: `WINDOW_SEC` (6), `SAMPLE_EVERY_N` (15), `FACE_CROP_PAD`, `GAZE_H_THRESH`, `GAZE_V_THRESH`, `HEAD_YAW_THRESH`, `EMBED_MATCH_THRESH`, `CENTROID_MATCH_PX`, `NMS_IOU_THRESH`, `EMBED_WORKERS`, `USE_EMOTION`.

## Sample run (stand-in video)

The committed `engagement_output.json` and `engagement_report.html` come from a free stock clip, not from `video_sample_1.mov`: [Pexels video 10602890, "Students in class"](https://www.pexels.com/video/students-in-class-10602890/) (Pexels licence, free to use). It is 30 s at 1280×720 from a fixed front camera, with about 12–13 students visible; around 0:27 the class ends and students stand up. Running the real video replaces both files.

```bash
mkdir sample_videos
curl -L -o sample_videos/pexels_students_in_class_10602890.mp4 https://videos.pexels.com/video-files/10602890/10602890-hd_1280_720_30fps.mp4
python solution.py sample_videos/pexels_students_in_class_10602890.mp4
```

| On this clip | V1 | V2 |
|---|---|---|
| Overall engagement | 58 | 50 |
| Peak window | W2 @ 0:06, 70.37 | W5 @ 0:24, 74.07 (students standing, facing camera) |
| Trough window | W4 @ 0:18, 50.98 | W4 @ 0:18, 43.20 |
| Face detections (all windows) | 108 | 237 |
| Total persons | 19 | 22 (8–13 per window) |
| Gaze forward / down / left / right | 30 / 21 / 46 / 11 | 83 / 60 / 77 / 17 |
| Teacher zone | R2C1 | R2C1 |
| Run time (6-core laptop) | 7 s | 43–79 s |

V2 finds more than twice as many faces. Its total-persons count is still above the true number: students who stand up and move more than 60 px without a usable embedding get a new ID.

### Five more clips

Free stock clips from [Pexels](https://www.pexels.com/) and [Mixkit](https://mixkit.co/free-stock-video/class-room/), run with V1 and V2. "Visible" counts people by eye from frames across each clip.

| Clip | Length | Visible | V1 overall / persons / faces | V2 overall / persons / faces | V2 teacher zone (teacher actually at) | V2 run time |
|---|---|---|---|---|---|---|
| Lecture hall (Pexels 8196812) | 25 s | 6 students + teacher | 85 / 8 / 74 | 77 / 8 / 154 | R2C5 (C1, back to camera) | 73–93 s |
| Tiered seats (Pexels 8198513) | 16 s | 5 students | 71 / 7 / 61 | 47 / 10 / 111 | R1C4 (C5–C6, back to camera) | 61 s |
| Anatomy lecture (Mixkit 24259) | 16 s | ~7 students + teacher | 45 / 4 / 42 | 81 / 10 / 123 | R3C2 (C4–C5) | 56 s |
| Side angle (Pexels 32113820) | 8 s | ~8 students | 55 / 6 / 33 | 67 / 8 / 71 | R2C3 (no teacher in frame) | 39 s |
| Kids from behind (Mixkit 35954) | 21 s | ~12 children, mostly backs, + teacher | 0 / 0 / 0 | 53 / 5 / 47 | R2C1 (C5, at the board) | 103 s |

- V2 detects about twice as many faces as V1 on every clip. V1 found no face at all in the from-behind clip.
- Person totals are right or within 1 for the lecture hall and side angle. They are 2–5 too high for tiered seats and anatomy, where students turn and laugh and get a new ID. They are too low from behind, where most children show no face.
- V1's brightness gaze put all 42 anatomy faces at "right". V2 puts 96 of 123 at "forward", which matches students watching the lecture.
- Tiered seats has the biggest drop (71 → 47): 63 of 111 faces are "down". The students are writing, but part of this is the tight `GAZE_V_THRESH` (see Known limits).
- The teacher zone was wrong on all four clips that show a teacher. "Most detections + motion" picks the busiest student zone, and a teacher who faces the class has their back to the camera, so their face is never detected.

### Longer sessions

Pexels has no long classroom video, so three 1.5–2.5 minute sessions were made by joining, in order, the clips one creator filmed in one room with the same students. The camera cuts between clips.

| Session | Length (windows) | V1 overall · range · windows with no face | V2 overall · range · windows with no face | V2 run time |
|---|---|---|---|---|
| University lecture (8 clips, yankrukov) | 2:33 (25) | 72 · 44–100 · 0 | 64 · 41–87 · 0 | 8.3 min |
| Exam room (6 clips, andy-barbour) | 1:44 (17) | 49 · 0–100 · 3 | 53 · 38–70 · 0 | 4.8 min |
| High-school class (4 clips, cottonbro) | 2:35 (26) | 37 · 0–100 · 9 | 60 · 35–84 · 0 | 9.2 min |

V2 follows what happens in the room. In the lecture it scores 76–78 while the professor talks and 70–84 while hands are up, then drops to 47–62 during laptop work, group study and high-fives. V1 found no face in 9 of the 26 high-school windows, and each of those scored 0. Windows where V2 sees only 1–3 faces swing most. Total persons (43, 21, 32) are well above the 6–10 people in each room, because every camera cut changes the angle and breaks tracking.

## Evaluation (hand-checked sample)

No labelled data came with the assignment, so V1 and V2 were checked by hand on 12 frames taken from the stock videos above: 1 frame from each of the six single clips and 2 from each session. Those frames hold 62 visible faces (eyes and nose showing, front or profile; backs of heads not counted). Every box either version drew was judged a face or a false alarm. The 39 real faces V2 found were then labelled by viewing direction ("forward" means toward the camera; left and right are in image coordinates), and both versions' gaze functions were run on those same faces. One person labelled everything, six gaze labels were borderline, and the sample is small, so treat these numbers as indicative.

**Face detection**

| | V1 | V2 |
|---|---|---|
| Precision | 85% (23 of 27 boxes) | 87% (39 of 45) |
| Recall | 37% (23 of 62 faces) | 63% (39 of 62) |
| F1 | 0.52 | 0.73 |

Four of V2's six false alarms (a hand, a desk, a brick wall, a blurred head) are boxes that V1's Haar detector also drew; V2 keeps Haar as a supplement. Both versions miss faces turned far away or bowed over a desk.

**Gaze** (39 faces: 17 down, 13 right, 6 left, 3 forward)

| | V1 | V2 |
|---|---|---|
| Accuracy (4 directions) | 36% | 38% |
| "Down": precision / recall | 67% / 12% | 100% / 53% |
| Left and right: recall | 47% (9 of 19) | 16% (3 of 19) |
| Faces called "forward" | 13 | 24 (3 really forward) |

V2 reads gaze from the iris position inside the eye. Students mostly turn their whole head to look at someone, so the iris stays centred and V2 says "forward". The head turn V2 already measures separates the directions: average yaw −0.19 for faces looking left, +0.02 for forward, +0.20 for right. Using it for left/right whenever the eyes say "forward" raises accuracy to 46% on this sample, with the current `HEAD_YAW_THRESH`. The score already includes a head-pose term, so a turned head still lowers the engagement score even when the gaze label says "forward".

**Latency** (6-core laptop, models loaded)

| Step | V1 | V2 |
|---|---|---|
| Detect faces, per frame | 96 ms | 102 ms median, 183 ms mean, 626 ms max (when the HOG detector runs) |
| Gaze, eye openness and head pose, per face | under 1 ms | 8 ms |
| Identity embedding, per face | none | 331 ms (spread over `EMBED_WORKERS` processes) |
| Whole video | 0.3–0.7× its length | 1.5–4× its length |

**Person count.** On the six single clips, the average error against the people visible is 4.8 people for V1 and 4.3 for V2, so there is no clear gain on these clips.

**Not measured:** the accuracy of the engagement score itself. That needs people to rate how engaged each student actually was.

## Test

```bash
python -m pytest -q
SENTIO_FACE_IMAGE=/path/to/face.jpg python -m pytest -q   # also run the real-face tests
```

The two real-face tests use the image in `SENTIO_FACE_IMAGE`, or the middle frame of `video_sample_1.mov` if it is in the repo root. Otherwise they are skipped.

## Known limits

- **No validated accuracy.** The only check is the small hand-labelled sample above. Scores show relative engagement over time, not a validated measure.
- **Left/right gaze ignores head turns.** Gaze comes from the eyes alone, so a student who turns their head to look sideways is labelled "forward" (see Evaluation).
- **Back-of-head views are still undetected**: students looking down at a desk or turned away often produce no face, which lowers the person count instead of lowering the score.
- **Zones are image regions, not seats.** The 4×6 grid splits the camera frame, so a zone can mix rows of students and a moving student changes zone.
- **The teacher zone is unreliable.** It is built only from detected faces, and a teacher facing the class has their back to the camera. On five stock clips it picked a student zone every time a teacher was visible. Body or person detection, not faces, would be needed to locate the teacher.
- **Thresholds are untuned.** For a frontal face the nose-position ratio already sits near +0.09, so `GAZE_V_THRESH = 0.12` leaves little margin. On 24 face crops from the assignment's classroom video, about half the students were labelled "down". On the eye-level stock clips, no face was wrongly called "down", so the camera angle probably matters. `EMBED_MATCH_THRESH = 0.55` can also merge different students when face crops are small and blurry (around 60 px).
- MediaPipe's full-range detector runs on a 192 px input, so small faces in a wide classroom shot are often missed. When it finds nothing, the slower HOG detector runs on that frame.
- Runtime is dominated by dlib embeddings: about 0.4 s per face per CPU core with the `dlib-bin` wheel.
