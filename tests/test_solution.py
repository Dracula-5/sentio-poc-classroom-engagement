"""
Tests for solution.py (V2).  Run from the repo root:  python -m pytest -q

Real-face tests use the image in env SENTIO_FACE_IMAGE, or the middle frame of
video_sample_1.mov when it is present in the repo root; otherwise they skip.
"""

import os
import sys
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import solution as S  # noqa: E402

# Key sets recorded from the V1 engagement_output.json (tag v1-submitted).
V1_TOP_KEYS = {
    "source", "video", "date", "session_duration_sec", "window_size_sec",
    "total_persons_detected", "overall_engagement_score", "peak_window",
    "trough_window", "worst_3_windows", "time_windows", "session_spatial_heatmap",
    "teacher_zone",
}
V1_WINDOW_KEYS = {
    "window_id", "start_sec", "end_sec", "engagement_score", "persons_count",
    "gaze_distribution", "spatial_zones", "zone_detection_counts", "zone_motion_variance",
}
V1_WORST_KEYS = {"window_id", "start_sec", "end_sec", "score", "thumbnail_collage_b64"}
V1_HEATMAP_VALUE_KEYS = {"score", "is_teacher"}
V1_GAZE_KEYS = {"forward", "down", "left", "right", "unknown"}


@pytest.fixture(autouse=True)
def reset_state(monkeypatch):
    monkeypatch.setattr(S, "_TRACKED_PERSONS", {})
    monkeypatch.setattr(S, "_NEXT_PERSON_ID", 1)
    monkeypatch.setattr(S, "_OBS_COUNTER", 0)
    S._LANDMARK_CACHE["key"] = None
    S._LANDMARK_CACHE["value"] = None
    yield


# ---------------------------------------------------------------------------
# 1. Zones
# ---------------------------------------------------------------------------

def test_get_zone_corners_centre_and_clamping():
    assert S.get_zone((0, 0, 10, 10), 600, 400) == "R1C1"
    assert S.get_zone((590, 390, 10, 10), 600, 400) == "R4C6"
    assert S.get_zone((290, 190, 20, 20), 600, 400) == "R3C4"
    assert S.get_zone((-80, -80, 10, 10), 600, 400) == "R1C1"
    assert S.get_zone((900, 700, 10, 10), 600, 400) == "R4C6"


# ---------------------------------------------------------------------------
# 2. IoU / NMS
# ---------------------------------------------------------------------------

def test_iou_identical_and_disjoint():
    assert S._iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert S._iou((0, 0, 10, 10), (20, 20, 10, 10)) == 0.0
    assert S._iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(50 / 150)


def test_nms_merges_overlap_keeps_separate_box():
    boxes = [(5, 5, 100, 100), (0, 0, 110, 110), (300, 300, 50, 50)]
    kept = S._nms_bboxes(boxes, 0.4)
    assert len(kept) == 2
    assert (300, 300, 50, 50) in kept
    assert (0, 0, 110, 110) in kept          # ranked by area, not input order


# ---------------------------------------------------------------------------
# 3. Landmark geometry
# ---------------------------------------------------------------------------

OPEN_EYE = [(0, 0), (10, -5), (20, -5), (30, 0), (20, 5), (10, 5)]
CLOSED_EYE = [(0, 0), (10, -1), (20, -1), (30, 0), (20, 1), (10, 1)]


def test_eye_aspect_ratio_open_closed_and_degenerate():
    assert S._eye_aspect_ratio(OPEN_EYE) == pytest.approx(1 / 3, abs=1e-3)
    assert S._eye_aspect_ratio(CLOSED_EYE) < 0.15
    assert S._eye_aspect_ratio([(0, 0)] * 6) == pytest.approx(0.3)
    assert S._ear_to_openness(0.35) == pytest.approx(100.0)
    assert S._ear_to_openness(0.05) == 0.0


def test_iris_ratio_centred_zero_width_and_clipped():
    assert S._iris_ratio((15, 0), (0, 0), (30, 0)) == pytest.approx(0.5)
    assert S._iris_ratio((15, 0), (30, 0), (0, 0)) == pytest.approx(0.5)   # corner order irrelevant
    assert S._iris_ratio((15, 0), (10, 0), (10, 0)) == 0.5                 # zero-width eye
    assert S._iris_ratio((-50, 0), (0, 0), (30, 0)) == 0.0


def _fake_landmarks(iris_shift=0.0, nose_y=45.0, nose_x=45.0):
    """Minimal landmark dict: eyes at x 0-30 and 60-90, forehead y=0, chin y=100."""
    lm = {
        33: (0.0, 30.0), 133: (30.0, 30.0), 362: (60.0, 30.0), 263: (90.0, 30.0),
        468: (15.0 + iris_shift, 30.0), 473: (75.0 + iris_shift, 30.0),
        10: (45.0, 0.0), 152: (45.0, 100.0), 1: (nose_x, nose_y),
    }
    for i, (x, y) in zip(S._EAR_LEFT, [(0, 30), (10, 25), (20, 25), (30, 30), (20, 35), (10, 35)]):
        lm[i] = (float(x), float(y))
    for i, (x, y) in zip(S._EAR_RIGHT, [(90, 30), (80, 25), (70, 25), (60, 30), (70, 35), (80, 35)]):
        lm[i] = (float(x), float(y))
    return lm


def test_gaze_and_head_pose_from_landmarks():
    assert S._gaze_from_landmarks(_fake_landmarks()) == "forward"
    assert S._gaze_from_landmarks(_fake_landmarks(nose_y=70)) == "down"
    assert S._gaze_from_landmarks(_fake_landmarks(iris_shift=-10)) == "left"
    assert S._gaze_from_landmarks(_fake_landmarks(iris_shift=+10)) == "right"
    assert S._head_yaw(_fake_landmarks()) == pytest.approx(0.0)
    assert abs(S._head_yaw(_fake_landmarks(nose_x=75))) > S.HEAD_YAW_THRESH


# ---------------------------------------------------------------------------
# 4. Score formula
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("gaze, openness, facing, expected", [
    ("forward", 100.0, True, 100.0),
    ("forward", 0.0, True, 75.0),
    ("down", 0.0, False, 20.5),
    ("left", 100.0, False, 45.5),
])
def test_score_formula(monkeypatch, gaze, openness, facing, expected):
    monkeypatch.setattr(S, "estimate_gaze", lambda c: gaze)
    monkeypatch.setattr(S, "estimate_eye_openness", lambda c: openness)
    monkeypatch.setattr(S, "_estimate_head_facing", lambda c: facing)
    result = S.score_face(np.zeros((50, 50, 3), np.uint8))
    assert result["score"] == pytest.approx(expected)
    assert set(result) == {"score", "gaze", "eye_openness"}


def test_score_head_pose_falls_back_to_gaze(monkeypatch):
    monkeypatch.setattr(S, "estimate_gaze", lambda c: "forward")
    monkeypatch.setattr(S, "estimate_eye_openness", lambda c: 0.0)
    monkeypatch.setattr(S, "_estimate_head_facing", lambda c: None)
    assert S.score_face(np.zeros((50, 50, 3), np.uint8))["score"] == pytest.approx(75.0)


def test_emotion_boost_off_by_default():
    assert S.USE_EMOTION is False
    assert S._get_emotion_boost(np.zeros((50, 50, 3), np.uint8)) == 0.0


# ---------------------------------------------------------------------------
# 5. Robustness
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("crop", [
    None,
    np.zeros((0, 0, 3), np.uint8),
    np.zeros((5, 5, 3), np.uint8),
    np.random.default_rng(0).integers(0, 256, (120, 120, 3), dtype=np.uint8),
    np.random.default_rng(1).integers(0, 256, (64, 64), dtype=np.uint8),
])
def test_estimators_never_raise(crop):
    gaze = S.estimate_gaze(crop)
    assert gaze in V1_GAZE_KEYS
    assert 0.0 <= S.estimate_eye_openness(crop) <= 100.0
    assert S._estimate_head_facing(crop) in (True, False, None)
    assert 0.0 <= S.score_face(crop)["score"] <= 100.0


def test_blank_and_invalid_frames_give_no_faces():
    assert S.detect_faces(np.full((240, 320, 3), 128, np.uint8)) == []
    assert S.detect_faces(None) == []
    assert S.detect_faces(np.zeros((0, 0, 3), np.uint8)) == []


# ---------------------------------------------------------------------------
# 6. Tracking inside process_window
# ---------------------------------------------------------------------------

def _install_fakes(monkeypatch, embeddings):
    """
    A fake "frame" is a list of (bbox, identity). detect_faces returns one face per
    entry; the crop is filled with the identity so the fake embedder can read it.
    """
    def fake_detect(frame):
        return [{"bbox": bbox, "face_crop": np.full((40, 40, 3), ident, np.uint8)}
                for bbox, ident in frame]

    def fake_embed(crop):
        return embeddings.get(int(crop[0, 0, 0]))

    monkeypatch.setattr(S, "detect_faces", fake_detect)
    monkeypatch.setattr(S, "score_face", lambda c: {"score": 80.0, "gaze": "forward", "eye_openness": 70.0})
    monkeypatch.setattr(S, "_get_face_embedding", fake_embed)


def test_same_embedding_moved_200px_is_one_person(monkeypatch):
    e = np.zeros(128, np.float32)
    _install_fakes(monkeypatch, {1: e})
    S.process_window([(0, 0.0, [((50, 50, 40, 40), 1)])], 600, 400)
    w2 = S.process_window([(15, 0.5, [((250, 50, 40, 40), 1)])], 600, 400)
    assert len(S._TRACKED_PERSONS) == 1
    person = next(iter(S._TRACKED_PERSONS.values()))
    assert person["hits"] == 2 and person["confirmed"]
    assert w2["persons_count"] == 1


def test_different_embeddings_are_two_people(monkeypatch):
    _install_fakes(monkeypatch, {1: np.zeros(128, np.float32), 2: np.full(128, 0.1, np.float32)})
    S.process_window([(0, 0.0, [((50, 50, 40, 40), 1)])], 600, 400)
    S.process_window([(15, 0.5, [((55, 50, 40, 40), 2)])], 600, 400)   # same spot, other face
    assert len(S._TRACKED_PERSONS) == 2


def test_centroid_fallback_and_track_expiry(monkeypatch):
    _install_fakes(monkeypatch, {})                       # no embeddings at all
    S.process_window([(0, 0.0, [((50, 50, 40, 40), 1)])], 600, 400)
    S.process_window([(15, 0.5, [((70, 50, 40, 40), 1)])], 600, 400)   # 20 px -> same
    assert len(S._TRACKED_PERSONS) == 1
    S.process_window([(30, 1.0, [((300, 50, 40, 40), 1)])], 600, 400)  # 230 px -> new
    assert len(S._TRACKED_PERSONS) == 2
    # 13 empty sampled frames: the global counter makes tracks expire across windows
    S.process_window([(i, 0.0, []) for i in range(13)], 600, 400)
    S.process_window([(99, 9.0, [((300, 50, 40, 40), 1)])], 600, 400)
    assert len(S._TRACKED_PERSONS) == 3


def test_process_window_uses_every_frame_and_motion(monkeypatch):
    _install_fakes(monkeypatch, {1: np.zeros(128, np.float32)})
    frames = [(i, i / 2.0, [((50 + 10 * i, 50, 40, 40), 1)]) for i in range(10)]
    w = S.process_window(frames, 600, 400)
    assert sum(w["gaze_distribution"].values()) == 10      # no inner sub-sampling
    assert S._OBS_COUNTER == 10
    assert w["persons_count"] == 1
    assert w["zone_motion_variance"] and all(v >= 0 for v in w["zone_motion_variance"].values())


def test_window_without_faces_scores_zero(monkeypatch):
    _install_fakes(monkeypatch, {})
    w = S.process_window([(0, 0.0, []), (15, 0.5, [])], 600, 400)
    assert w["engagement_score"] == 0
    assert w["persons_count"] == 0
    assert set(w["gaze_distribution"]) == V1_GAZE_KEYS


# ---------------------------------------------------------------------------
# 7. Teacher zone
# ---------------------------------------------------------------------------

def test_teacher_zone_prefers_motion_with_similar_detections():
    counts = {"R1C1": 100, "R2C5": 90, "R4C6": 10}
    variances = {"R1C1": [1.0, 1.0], "R2C5": [40.0, 60.0], "R4C6": [0.0]}
    assert S._pick_teacher_zone(counts, variances) == "R2C5"


def test_teacher_zone_empty_input_is_none():
    assert S._pick_teacher_zone({}, {}) is None
    assert S._pick_teacher_zone({"R1C1": 0}, {"R1C1": [5.0]}) is None


# ---------------------------------------------------------------------------
# 8. End to end on a synthetic video
# ---------------------------------------------------------------------------

def _write_synthetic_video(path: Path, seconds=13, fps=30, size=(320, 240), n_frames=None):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert writer.isOpened(), "OpenCV could not open a video writer"
    rng = np.random.default_rng(7)
    for i in range(n_frames if n_frames is not None else int(seconds * fps)):
        frame = np.full((size[1], size[0], 3), 90, np.uint8)
        frame += rng.integers(0, 20, frame.shape, dtype=np.uint8)
        x = 20 + (i * 3) % (size[0] - 80)
        cv2.rectangle(frame, (x, 80), (x + 60, 140), (40, 160, 220), -1)
        cv2.circle(frame, (size[0] - x // 2, 190), 18, (200, 200, 40), -1)
        writer.write(frame)
    writer.release()


def test_end_to_end_synthetic_video(tmp_path):
    # 16 s -> two 6 s windows plus a 4 s tail (over half a window, so it stays a window)
    _write_synthetic_video(tmp_path / "video_sample_1.mov", seconds=16)
    shutil.copy(ROOT / "solution.py", tmp_path / "solution.py")
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    proc = subprocess.run([sys.executable, "solution.py"], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]

    data = json.loads((tmp_path / "engagement_output.json").read_text(encoding="utf-8"))
    assert set(data) == V1_TOP_KEYS
    assert len(data["time_windows"]) == 3
    for w in data["time_windows"]:
        assert set(w) - {"thumbnail_collage_b64"} == V1_WINDOW_KEYS
        assert set(w["gaze_distribution"]) == V1_GAZE_KEYS
    assert set(data["peak_window"]) - {"thumbnail_collage_b64"} == V1_WINDOW_KEYS
    assert len(data["session_spatial_heatmap"]) == 24
    for zone in data["session_spatial_heatmap"].values():
        assert set(zone) == V1_HEATMAP_VALUE_KEYS
    assert len(data["worst_3_windows"]) == 3
    for w in data["worst_3_windows"]:
        assert set(w) == V1_WORST_KEYS

    page = (tmp_path / "engagement_report.html").read_text(encoding="utf-8")
    assert "<svg" in page
    assert "http://" not in page and "https://" not in page and "<script src" not in page


def test_no_empty_tail_window_and_video_path_argument(tmp_path):
    # 29.97 fps -> 179 frames per 6 s window. Frame 179 is left over but is not a sampled
    # frame (179 % 15 != 0), so it must not become an extra 0-score window.
    _write_synthetic_video(tmp_path / "clip.mp4", fps=29.97, n_frames=180)
    shutil.copy(ROOT / "solution.py", tmp_path / "solution.py")
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    proc = subprocess.run([sys.executable, "solution.py", "clip.mp4"], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]

    data = json.loads((tmp_path / "engagement_output.json").read_text(encoding="utf-8"))
    assert data["video"] == "clip.mp4"
    assert len(data["time_windows"]) == 1


def test_short_tail_merges_into_previous_window(tmp_path):
    # 13 s at 30 fps -> windows 0-6 s, 6-12 s and a 1 s tail. The tail is under half a
    # window, so it joins the second window instead of standing alone as a 1 s "window".
    _write_synthetic_video(tmp_path / "clip.mov", seconds=13)
    shutil.copy(ROOT / "solution.py", tmp_path / "solution.py")
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    proc = subprocess.run([sys.executable, "solution.py", "clip.mov"], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]

    windows = json.loads((tmp_path / "engagement_output.json").read_text(encoding="utf-8"))["time_windows"]
    assert [w["window_id"] for w in windows] == [1, 2]
    assert windows[0]["start_sec"] == 0.0 and windows[0]["end_sec"] == pytest.approx(5.97, abs=0.05)
    assert windows[1]["start_sec"] == pytest.approx(6.0, abs=0.05)
    assert windows[1]["end_sec"] == pytest.approx(12.97, abs=0.05)


# ---------------------------------------------------------------------------
# 9. Real faces (skipped when no image / video is available)
# ---------------------------------------------------------------------------

def _load_real_image():
    env_path = os.environ.get("SENTIO_FACE_IMAGE")
    if env_path and Path(env_path).exists():
        return cv2.imread(env_path)
    video = ROOT / "video_sample_1.mov"
    if video.exists():
        cap = cv2.VideoCapture(str(video))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n // 2))
        ok, frame = cap.read()
        cap.release()
        if ok:
            return frame
    return None


@pytest.fixture(scope="module")
def real_image():
    img = _load_real_image()
    if img is None:
        pytest.skip("set SENTIO_FACE_IMAGE or add video_sample_1.mov to run real-face tests")
    return img


def test_real_faces_detected_landmarked_and_scored(real_image):
    faces = S.detect_faces(real_image)
    assert len(faces) >= 1
    assert any(S._face_landmarks(f["face_crop"]) is not None for f in faces)
    for f in faces:
        assert 0.0 <= S.score_face(f["face_crop"])["score"] <= 100.0


def test_real_face_embedding_stable_under_brightness(real_image):
    if S.face_recognition is None:
        pytest.skip("face_recognition not installed")
    faces = S.detect_faces(real_image)
    assert faces
    crop = max(faces, key=lambda f: f["bbox"][2] * f["bbox"][3])["face_crop"]
    brighter = cv2.convertScaleAbs(crop, alpha=1.0, beta=25)
    e1, e2 = S._get_face_embedding(crop), S._get_face_embedding(brighter)
    assert e1 is not None and e2 is not None
    assert float(np.linalg.norm(e1 - e2)) < S.EMBED_MATCH_THRESH
