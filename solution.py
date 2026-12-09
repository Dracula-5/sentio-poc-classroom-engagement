"""
solution.py
Sentio Mind · Classroom Engagement Heatmap & Group Analysis  (V2)

Per sampled frame:
  detect_faces    MediaPipe full-range -> face_recognition HOG -> MTCNN (each only if the
                  previous found nothing), plus a filtered Haar supplement, merged with NMS.
  score_face      one MediaPipe Face Mesh pass per face -> iris gaze, eye aspect ratio,
                  head yaw/pitch. V1's brightness/edge heuristics remain as fallbacks.
  process_window  face_recognition embeddings (centroid fallback) for identity tracking.

Writes engagement_output.json (same keys as V1) and an offline engagement_report.html.
"""

import os
import sys
import cv2
import json
import html
import math
import time
import base64
import hashlib
import warnings
import numpy as np
from pathlib import Path
from datetime import date
from collections import defaultdict

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("GLOG_minloglevel", "2")

try:
    import mediapipe as mp
except Exception:
    mp = None

try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import face_recognition
except (Exception, SystemExit):  # face_recognition calls quit() when its models are missing
    face_recognition = None

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
VIDEO_PATH      = Path("video_sample_1.mov")
REPORT_HTML_OUT = Path("engagement_report.html")
OUTPUT_JSON     = Path("engagement_output.json")

WINDOW_SEC      = 6       # seconds per analysis window
GRID_ROWS       = 4
GRID_COLS       = 6

SAMPLE_EVERY_N     = 15     # analyse every Nth frame, sampled ONCE in __main__ (2 fps at 30 fps)
USE_EMOTION        = False  # DeepFace emotion boost, off by default
FACE_CROP_PAD      = 0.15   # pad each face box by 15% before landmarking/embedding
GAZE_H_THRESH      = 0.15   # iris ratio deviation from 0.5 to call left/right
GAZE_V_THRESH      = 0.12   # nose-position deviation to call "down"
HEAD_YAW_THRESH    = 0.30   # |nose offset| / eye distance beyond which the head is turned
EMBED_MATCH_THRESH = 0.55   # face_recognition L2 distance for "same person"
CENTROID_MATCH_PX  = 60     # fallback when no embedding
NMS_IOU_THRESH     = 0.40

MIN_FACE_PX        = 20     # boxes / crops smaller than this are ignored
MTCNN_MIN_CONF     = 0.85
# Worker processes for face_recognition embeddings. The dlib-bin wheel has no BLAS
# (~0.4 s per face) and holds the GIL, so threads don't help. 1 = serial.
EMBED_WORKERS      = max(1, min(6, (os.cpu_count() or 2) - 1))

# ---------------------------------------------------------------------------
# GLOBAL STATE (models are lazy-loaded; False = unavailable, don't retry)
# ---------------------------------------------------------------------------
_FACE_CASCADE = None
_TRACKED_PERSONS = {}
_NEXT_PERSON_ID = 1

_MP_FACE_MESH = None
_MP_FACE_DETECTION = None
_MTCNN_DETECTOR = None
_DEEPFACE = None
_EMBED_POOL = None                                 # only started in __main__
_OBS_COUNTER = 0                                  # global sampled-frame counter
_LANDMARK_CACHE = {"key": None, "value": None}     # last Face Mesh result

# Face Mesh landmark indices (refine_landmarks=True adds iris points 468-477)
_EAR_LEFT      = [33, 160, 158, 133, 153, 144]
_EAR_RIGHT     = [263, 387, 385, 362, 380, 373]
_IRIS_LEFT     = 468
_IRIS_RIGHT    = 473
_CORNERS_LEFT  = (33, 133)
_CORNERS_RIGHT = (362, 263)
_NOSE_TIP      = 1
_CHIN          = 152
_FOREHEAD      = 10


# ---------------------------------------------------------------------------
# SMALL HELPERS
# ---------------------------------------------------------------------------

def _to_rgb(img: np.ndarray) -> np.ndarray:
    """BGR / BGRA / grayscale -> contiguous uint8 RGB."""
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    else:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb)


def _valid_crop(face_crop) -> bool:
    return (
        isinstance(face_crop, np.ndarray)
        and face_crop.ndim in (2, 3)
        and face_crop.size > 0
        and face_crop.shape[0] >= MIN_FACE_PX
        and face_crop.shape[1] >= MIN_FACE_PX
    )


def _clamp_box(x, y, w, h, frame_w, frame_h):
    """Clamp an (x, y, w, h) box to the frame. Returns None if nothing is left."""
    x1 = max(0, int(round(x)))
    y1 = max(0, int(round(y)))
    x2 = min(int(frame_w), int(round(x + w)))
    y2 = min(int(frame_h), int(round(y + h)))
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2 - x1, y2 - y1)


# ---------------------------------------------------------------------------
# LAZY MODEL LOADERS
# ---------------------------------------------------------------------------

def _get_face_detection():
    global _MP_FACE_DETECTION
    if _MP_FACE_DETECTION is None:
        try:
            _MP_FACE_DETECTION = mp.solutions.face_detection.FaceDetection(
                model_selection=1, min_detection_confidence=0.4)
        except Exception:
            _MP_FACE_DETECTION = False
    return _MP_FACE_DETECTION or None


def _get_face_mesh():
    global _MP_FACE_MESH
    if _MP_FACE_MESH is None:
        try:
            _MP_FACE_MESH = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.4,
            )
        except Exception:
            _MP_FACE_MESH = False
    return _MP_FACE_MESH or None


def _get_mtcnn():
    global _MTCNN_DETECTOR
    if _MTCNN_DETECTOR is None:
        try:
            from mtcnn import MTCNN  # needs TensorFlow; optional
            _MTCNN_DETECTOR = MTCNN()
        except (Exception, SystemExit):
            _MTCNN_DETECTOR = False
    return _MTCNN_DETECTOR or None


def _get_haar():
    global _FACE_CASCADE
    if _FACE_CASCADE is None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        _FACE_CASCADE = cv2.CascadeClassifier(cascade_path)
    return _FACE_CASCADE


# ---------------------------------------------------------------------------
# FACE MESH LANDMARKS (one pass per face, shared by gaze / EAR / head pose)
# ---------------------------------------------------------------------------

def _face_landmarks(face_crop: np.ndarray):
    """
    Run Face Mesh once on a face crop. Returns {index: (x_px, y_px)} or None.
    The last result is cached so gaze, eye openness and head pose share one call.
    """
    try:
        if not _valid_crop(face_crop):
            return None
        key = f"{face_crop.shape}-{hashlib.md5(face_crop[::4, ::4].tobytes()).hexdigest()}"
        if _LANDMARK_CACHE["key"] == key:
            return _LANDMARK_CACHE["value"]

        value = None
        mesh = _get_face_mesh()
        if mesh is not None:
            h, w = face_crop.shape[:2]
            res = mesh.process(_to_rgb(face_crop))
            if res.multi_face_landmarks:
                lms = res.multi_face_landmarks[0].landmark
                if len(lms) > _IRIS_RIGHT:
                    value = {i: (lm.x * w, lm.y * h) for i, lm in enumerate(lms)}

        _LANDMARK_CACHE["key"] = key
        _LANDMARK_CACHE["value"] = value
        return value
    except Exception:
        return None


def _iris_ratio(iris, corner_a, corner_b) -> float:
    """Horizontal iris position inside the eye: 0 = left corner, 1 = right corner."""
    xa, xb = float(corner_a[0]), float(corner_b[0])
    left, width = min(xa, xb), abs(xb - xa)
    if width < 1e-6:
        return 0.5
    return float(np.clip((float(iris[0]) - left) / width, 0.0, 1.0))


def _vertical_ratio(lm: dict) -> float:
    """Nose tip between forehead (0) and chin (1), minus 0.5. Positive = head tilted down."""
    top, bottom = lm[_FOREHEAD][1], lm[_CHIN][1]
    span = bottom - top
    if abs(span) < 1e-6:
        return 0.0
    return float((lm[_NOSE_TIP][1] - top) / span - 0.5)


def _horizontal_ratio(lm: dict) -> float:
    left = _iris_ratio(lm[_IRIS_LEFT], lm[_CORNERS_LEFT[0]], lm[_CORNERS_LEFT[1]])
    right = _iris_ratio(lm[_IRIS_RIGHT], lm[_CORNERS_RIGHT[0]], lm[_CORNERS_RIGHT[1]])
    return (left + right) / 2.0


def _gaze_from_landmarks(lm: dict) -> str:
    h = _horizontal_ratio(lm)
    v = _vertical_ratio(lm)
    dh = abs(h - 0.5)
    if dh >= GAZE_H_THRESH and dh >= abs(v):
        return "left" if h < 0.5 else "right"
    if v >= GAZE_V_THRESH:
        return "down"
    return "forward"


def _eye_aspect_ratio(points) -> float:
    """EAR = (|p2-p6| + |p3-p5|) / (2·|p1-p4|) for six eye points p1..p6."""
    p = [np.asarray(q, dtype=np.float64) for q in points]
    width = float(np.linalg.norm(p[0] - p[3]))
    if width < 1e-6:
        return 0.3
    return float((np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])) / (2.0 * width))


def _ear_to_openness(ear: float) -> float:
    return float(np.clip((ear - 0.10) / 0.25 * 100.0, 0.0, 100.0))


def _head_yaw(lm: dict):
    """(nose_x - midpoint of outer eye corners) / distance between those corners."""
    a = np.asarray(lm[33], dtype=np.float64)
    b = np.asarray(lm[263], dtype=np.float64)
    dist = float(np.linalg.norm(a - b))
    if dist < 1e-6:
        return None
    mid_x = (a[0] + b[0]) / 2.0
    return float((lm[_NOSE_TIP][0] - mid_x) / dist)


# ---------------------------------------------------------------------------
# GAZE & EYE OPENNESS
# ---------------------------------------------------------------------------

def _gaze_brightness_fallback(face_crop: np.ndarray) -> str:
    """V1 method: darker half of the eye band = iris side."""
    h, w = face_crop.shape[:2]
    gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY) if face_crop.ndim == 3 else face_crop

    eye_top    = int(h * 0.20)
    eye_bottom = int(h * 0.55)
    eye_region = gray[eye_top:eye_bottom, :]
    if eye_region.size == 0:
        return "unknown"

    mid_x = w // 2
    mid_y = (eye_bottom - eye_top) // 2

    mean_left   = np.mean(eye_region[:, :mid_x])
    mean_right  = np.mean(eye_region[:, mid_x:])
    mean_top    = np.mean(eye_region[:mid_y, :])
    mean_bottom = np.mean(eye_region[mid_y:, :])

    h_diff = mean_left - mean_right
    v_diff = mean_top - mean_bottom
    threshold = 8.0

    if abs(h_diff) < threshold and abs(v_diff) < threshold:
        return "forward"
    elif abs(v_diff) >= abs(h_diff):
        return "down" if mean_bottom < mean_top else "forward"
    else:
        return "left" if mean_right < mean_left else "right"


def estimate_gaze(face_crop: np.ndarray) -> str:
    """
    Estimate gaze direction from a face crop.

    With Face Mesh landmarks: average horizontal iris ratio of both eyes, plus the
    vertical nose position between forehead and chin. Without landmarks: V1's
    brightness-gradient heuristic.

    Returns one of: "forward", "down", "left", "right", "unknown"
    """
    try:
        if not _valid_crop(face_crop):
            return "unknown"
        lm = _face_landmarks(face_crop)
        if lm is not None:
            return _gaze_from_landmarks(lm)
        return _gaze_brightness_fallback(face_crop)
    except Exception:
        return "unknown"


def _eye_openness_edge_fallback(face_crop: np.ndarray) -> float:
    """V1 method: Canny edge density in the eye band as an openness proxy."""
    h, w = face_crop.shape[:2]
    gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY) if face_crop.ndim == 3 else face_crop
    eye_region = gray[int(h * 0.20):int(h * 0.50), int(w * 0.1):int(w * 0.9)]
    if eye_region.size == 0:
        return 50.0
    edges = cv2.Canny(eye_region, 30, 80)
    edge_density = np.sum(edges > 0) / edges.size
    return round(float(np.clip(edge_density * 600, 10, 100)), 2)


def estimate_eye_openness(face_crop: np.ndarray) -> float:
    """
    Estimate eye openness scaled 0-100.

    With Face Mesh landmarks: Eye Aspect Ratio averaged over both eyes, mapped
    linearly so EAR 0.10 -> 0 and EAR 0.35 -> 100. Without landmarks: V1's Canny
    edge-density proxy. Returns 50.0 for unusable crops.
    """
    try:
        if not _valid_crop(face_crop):
            return 50.0
        lm = _face_landmarks(face_crop)
        if lm is not None:
            ear_l = _eye_aspect_ratio([lm[i] for i in _EAR_LEFT])
            ear_r = _eye_aspect_ratio([lm[i] for i in _EAR_RIGHT])
            return round(_ear_to_openness((ear_l + ear_r) / 2.0), 2)
        return _eye_openness_edge_fallback(face_crop)
    except Exception:
        return 50.0


def _estimate_head_facing(face_crop: np.ndarray):
    """
    True if the head roughly faces the camera (|yaw| < HEAD_YAW_THRESH and not
    tilted down past GAZE_V_THRESH), False if turned, None without landmarks.
    """
    try:
        if not _valid_crop(face_crop):
            return None
        lm = _face_landmarks(face_crop)
        if lm is None:
            return None
        yaw = _head_yaw(lm)
        if yaw is None:
            return None
        return bool(abs(yaw) < HEAD_YAW_THRESH and _vertical_ratio(lm) < GAZE_V_THRESH)
    except Exception:
        return None


def _get_emotion_boost(face_crop: np.ndarray) -> float:
    """DeepFace emotion: +15 happy/surprise, -10 sad/angry/disgust/fear, else 0."""
    global _DEEPFACE
    if not USE_EMOTION:
        return 0.0
    if _DEEPFACE is None:
        try:
            from deepface import DeepFace  # needs TensorFlow; optional
            _DEEPFACE = DeepFace
        except (Exception, SystemExit):
            _DEEPFACE = False
    if not _DEEPFACE or not _valid_crop(face_crop):
        return 0.0
    try:
        res = _DEEPFACE.analyze(face_crop, actions=["emotion"],
                                enforce_detection=False, silent=True)
        if isinstance(res, list):
            res = res[0] if res else {}
        emotion = str(res.get("dominant_emotion", "")).lower()
        if emotion in ("happy", "surprise"):
            return 15.0
        if emotion in ("sad", "angry", "disgust", "fear"):
            return -10.0
    except Exception:
        pass
    return 0.0


# ---------------------------------------------------------------------------
# PER-FACE ENGAGEMENT SCORE
# ---------------------------------------------------------------------------

def score_face(face_crop: np.ndarray) -> dict:
    """
    Compute engagement score for one detected face.

    Formula:
      face_engagement = (forward_gaze × 40) + (eye_openness × 0.25) + (head_pose × 35)
      forward_gaze = 1 if gaze == "forward" else 0.25
      head_pose    = 1.0 if the head faces the camera (Face Mesh yaw/pitch) else 0.3;
                     falls back to (gaze == "forward") when there are no landmarks.
    """
    gaze         = estimate_gaze(face_crop)
    eye_openness = estimate_eye_openness(face_crop)
    facing       = _estimate_head_facing(face_crop)
    if facing is None:
        facing = (gaze == "forward")

    forward_gaze = 1.0 if gaze == "forward" else 0.25
    head_pose    = 1.0 if facing else 0.3

    # The brief writes "head_pose × 0.35". That would cap the term at 0.35 points,
    # so × 35 is used instead: the three terms then sum to 40 + 25 + 35 = 100.
    score = (forward_gaze * 40) + (eye_openness * 0.25) + (head_pose * 35)
    score += _get_emotion_boost(face_crop)
    score = float(np.clip(score, 0, 100))

    return {
        "score":        round(score, 2),
        "gaze":         gaze,
        "eye_openness": eye_openness,
    }


# ---------------------------------------------------------------------------
# SPATIAL ZONE
# ---------------------------------------------------------------------------

def get_zone(bbox: tuple, frame_w: int, frame_h: int) -> str:
    """
    Map face bounding box to a spatial zone ID like "R2C3".
    Uses face centre coordinates.
    """
    x, y, w, h = bbox
    cx = x + w / 2
    cy = y + h / 2

    zone_col = int((cx / frame_w) * GRID_COLS)
    zone_row = int((cy / frame_h) * GRID_ROWS)

    # Clamp to valid range
    zone_col = max(0, min(GRID_COLS - 1, zone_col))
    zone_row = max(0, min(GRID_ROWS - 1, zone_row))

    return f"R{zone_row + 1}C{zone_col + 1}"


# ---------------------------------------------------------------------------
# FACE DETECTION IN ONE FRAME
# ---------------------------------------------------------------------------

def _detect_mediapipe(frame: np.ndarray) -> list:
    """MediaPipe Face Detection, full-range model. Returns pixel boxes clamped to the frame."""
    try:
        detector = _get_face_detection()
        if detector is None:
            return []
        fh, fw = frame.shape[:2]
        res = detector.process(_to_rgb(frame))
        boxes = []
        for det in (res.detections or []):
            rb = det.location_data.relative_bounding_box
            box = _clamp_box(rb.xmin * fw, rb.ymin * fh, rb.width * fw, rb.height * fh, fw, fh)
            if box:
                boxes.append(box)
        return boxes
    except Exception:
        return []


def _detect_face_recognition(frame: np.ndarray) -> list:
    """face_recognition (dlib) HOG detector."""
    try:
        if face_recognition is None:
            return []
        fh, fw = frame.shape[:2]
        locations = face_recognition.face_locations(
            _to_rgb(frame), number_of_times_to_upsample=1, model="hog")
        boxes = []
        for (top, right, bottom, left) in locations:
            box = _clamp_box(left, top, right - left, bottom - top, fw, fh)
            if box:
                boxes.append(box)
        return boxes
    except Exception:
        return []


def _detect_mtcnn(frame: np.ndarray) -> list:
    """MTCNN, confidence >= 0.85. Silently empty when mtcnn/TensorFlow is missing."""
    try:
        detector = _get_mtcnn()
        if detector is None:
            return []
        fh, fw = frame.shape[:2]
        boxes = []
        for r in detector.detect_faces(_to_rgb(frame)) or []:
            if float(r.get("confidence", 0.0)) < MTCNN_MIN_CONF:
                continue
            x, y, w, h = r["box"]
            box = _clamp_box(x, y, w, h, fw, fh)
            if box:
                boxes.append(box)
        return boxes
    except Exception:
        return []


def _detect_haar(frame: np.ndarray) -> list:
    """V1 Haar cascade on CLAHE grayscale, with V1's five false-positive filters."""
    try:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray_eq = clahe.apply(gray)

        faces = _get_haar().detectMultiScale(
            gray_eq,
            scaleFactor=1.1,
            minNeighbors=6,
            minSize=(40, 40),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )

        fh, fw = frame.shape[:2]
        boxes = []
        for (x, y, w, h) in faces:
            # Aspect ratio filter to reject non-face shapes
            if w / h < 0.6 or w / h > 1.5:
                continue
            face_crop = frame[y:y + h, x:x + w]
            if face_crop.size == 0:
                continue
            # Reject very dark or very bright regions
            mean_val = np.mean(face_crop)
            if mean_val < 30 or mean_val > 220:
                continue
            # Edge density filter to reject ladder-like structures
            edges = cv2.Canny(face_crop, 50, 150)
            if np.sum(edges > 0) / edges.size > 0.2:
                continue
            # Texture filter to reject flat regions
            if cv2.Laplacian(gray_eq[y:y + h, x:x + w], cv2.CV_64F).var() < 20:
                continue
            # Skin colour filter
            hsv = cv2.cvtColor(face_crop, cv2.COLOR_BGR2HSV)
            skin_mask = cv2.inRange(hsv, np.array([0, 20, 70], dtype=np.uint8),
                                    np.array([20, 255, 255], dtype=np.uint8))
            if np.sum(skin_mask > 0) / skin_mask.size < 0.3:
                continue
            box = _clamp_box(x, y, w, h, fw, fh)
            if box:
                boxes.append(box)
        return boxes
    except Exception:
        return []


def _iou(a, b) -> float:
    """Intersection-over-union of two (x, y, w, h) boxes."""
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax1 + aw, bx1 + bw), min(ay1 + ah, by1 + bh)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return float(inter / union) if union > 0 else 0.0


def _nms_bboxes(boxes: list, iou_thresh: float = None) -> list:
    """
    Greedy NMS ranked by box AREA (largest first): detector confidences from
    MediaPipe / dlib / MTCNN / Haar are not on a comparable scale.
    """
    if iou_thresh is None:
        iou_thresh = NMS_IOU_THRESH
    kept = []
    for box in sorted(boxes, key=lambda b: b[2] * b[3], reverse=True):
        if all(_iou(box, k) < iou_thresh for k in kept):
            kept.append(tuple(int(v) for v in box))
    return kept


def detect_faces(frame: np.ndarray) -> list:
    """
    Detect all faces in a frame.
    Cascade: MediaPipe (always) -> face_recognition HOG (only if MediaPipe found
    nothing) -> MTCNN (only if both found nothing); Haar always runs as a
    supplement. Boxes are merged with area-ranked NMS.
    Returns: [{"bbox": (x,y,w,h), "face_crop": ndarray}, ...]
    `bbox` is the detector box (used for zones); `face_crop` is cut from the box
    padded by FACE_CROP_PAD on each side, clamped to the frame.
    """
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        return []
    try:
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        fh, fw = frame.shape[:2]

        primary = _detect_mediapipe(frame)
        if not primary:
            primary = _detect_face_recognition(frame)
        if not primary:
            primary = _detect_mtcnn(frame)

        boxes = list(primary) + _detect_haar(frame)
        boxes = [b for b in boxes if b[2] >= MIN_FACE_PX and b[3] >= MIN_FACE_PX]
        boxes = _nms_bboxes(boxes, NMS_IOU_THRESH)

        detections = []
        for (x, y, w, h) in boxes:
            pad_x = int(round(w * FACE_CROP_PAD))
            pad_y = int(round(h * FACE_CROP_PAD))
            x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
            x2, y2 = min(fw, x + w + pad_x), min(fh, y + h + pad_y)
            face_crop = frame[y1:y2, x1:x2]
            if face_crop.size == 0:
                continue
            detections.append({
                "bbox":      (int(x), int(y), int(w), int(h)),
                "face_crop": face_crop,
            })
        return detections
    except Exception:
        return []


# ---------------------------------------------------------------------------
# IDENTITY TRACKING
# ---------------------------------------------------------------------------

def _get_face_embedding(face_crop: np.ndarray):
    """128-d face_recognition embedding of the whole crop, or None."""
    try:
        if face_recognition is None or not _valid_crop(face_crop):
            return None
        rgb = _to_rgb(face_crop)
        h, w = rgb.shape[:2]
        # Pass the crop's own box: re-detecting inside a tight crop often fails.
        encodings = face_recognition.face_encodings(
            rgb, known_face_locations=[(0, w, h, 0)], num_jitters=1)
        if not encodings:
            return None
        return np.asarray(encodings[0], dtype=np.float32)
    except Exception:
        return None


def _start_embed_pool():
    """Start the embedding process pool (called from __main__ only)."""
    global _EMBED_POOL
    if _EMBED_POOL is None:
        _EMBED_POOL = False
        if EMBED_WORKERS > 1 and face_recognition is not None:
            try:
                from concurrent.futures import ProcessPoolExecutor
                _EMBED_POOL = ProcessPoolExecutor(max_workers=EMBED_WORKERS)
            except Exception:
                _EMBED_POOL = False
    return _EMBED_POOL or None


def _submit_embeddings(crops: list):
    """
    Start computing embeddings for all face crops of one frame. Returns a callable
    that gives the list of embeddings (same order). Uses the worker pool when it
    is running, otherwise computes serially on collect.
    """
    pool = _EMBED_POOL or None
    if pool is not None and len(crops) > 1:
        try:
            futures = [pool.submit(_get_face_embedding, c) for c in crops]

            def collect():
                out = []
                for fut, crop in zip(futures, crops):
                    try:
                        out.append(fut.result())
                    except Exception:
                        out.append(_get_face_embedding(crop))
                return out
            return collect
        except Exception:
            pass
    return lambda: [_get_face_embedding(c) for c in crops]


def _match_or_register_person(center, embedding, observation_idx, matched_ids_in_frame,
                              max_misses=12, confirmation_hits=2):
    """
    Match a face to a tracked person (embedding L2 when both sides have one,
    otherwise centroid distance) or register a new ID.
    Returns (person_id, moved_px) where moved_px is None for a new person.
    """
    global _NEXT_PERSON_ID
    center = np.asarray(center, dtype=np.float32)

    best_id, best_key = None, None
    for person_id, person in _TRACKED_PERSONS.items():
        if person_id in matched_ids_in_frame:
            continue
        if observation_idx - person["last_seen_observation"] > max_misses:
            continue
        if embedding is not None and person.get("embedding") is not None:
            dist = float(np.linalg.norm(embedding - person["embedding"]))
            if dist >= EMBED_MATCH_THRESH:
                continue
            key = (0, dist)          # identity evidence ranks before position
        else:
            dist = float(np.linalg.norm(center - person["center"]))
            if dist > CENTROID_MATCH_PX:
                continue
            key = (1, dist)
        if best_key is None or key < best_key:
            best_id, best_key = person_id, key

    if best_id is None:
        person_id = _NEXT_PERSON_ID
        _NEXT_PERSON_ID += 1
        _TRACKED_PERSONS[person_id] = {
            "center": center,
            "embedding": embedding,
            "hits": 1,
            "confirmed": False,
            "last_seen_observation": observation_idx,
            "max_face_size": 0.0,
        }
        matched_ids_in_frame.add(person_id)
        return person_id, None

    person = _TRACKED_PERSONS[best_id]
    moved = float(np.linalg.norm(center - person["center"]))
    if embedding is not None:
        if person.get("embedding") is None:
            person["embedding"] = embedding
        else:
            person["embedding"] = (0.7 * person["embedding"] + 0.3 * embedding).astype(np.float32)
    person["center"] = center
    person["last_seen_observation"] = observation_idx
    person["hits"] += 1
    if person["hits"] >= confirmation_hits:
        person["confirmed"] = True
    matched_ids_in_frame.add(best_id)
    return best_id, moved


# ---------------------------------------------------------------------------
# PROCESS ONE TIME WINDOW
# ---------------------------------------------------------------------------

def process_window(frames_in_window: list, frame_w: int, frame_h: int) -> dict:
    """
    Process a list of (frame_idx, timestamp_sec, ndarray) tuples.
    Every frame received is analysed (sampling happens once, in __main__).
    Returns aggregated metrics for the window.
    """
    global _OBS_COUNTER

    person_confirmation_hits = 2
    person_max_misses = 12          # sampled frames (6 s at 2 fps)

    all_scores      = []
    gaze_counts     = {"forward": 0, "down": 0, "left": 0, "right": 0, "unknown": 0}
    zone_scores_map = defaultdict(list)
    zone_detection_counts = defaultdict(int)
    zone_motion_samples = defaultdict(list)
    face_crops_list = []
    window_person_ids = set()

    for (frame_idx, ts, frame) in frames_in_window:
        _OBS_COUNTER += 1
        observation_idx = _OBS_COUNTER
        detections = detect_faces(frame)
        matched_ids_in_frame = set()
        # Embeddings run (in worker processes if enabled) while Face Mesh scores the faces.
        collect_embeddings = _submit_embeddings([d["face_crop"] for d in detections])
        results = [score_face(d["face_crop"]) for d in detections]
        embeddings = collect_embeddings()

        for det, result, embedding in zip(detections, results, embeddings):
            score  = result["score"]
            gaze   = result["gaze"]
            x, y, w, h = det["bbox"]

            all_scores.append(score)
            gaze_counts[gaze] = gaze_counts.get(gaze, 0) + 1

            zone_id = get_zone(det["bbox"], frame_w, frame_h)
            zone_scores_map[zone_id].append(score)
            zone_detection_counts[zone_id] += 1

            center = np.array([x + (w / 2.0), y + (h / 2.0)], dtype=np.float32)
            person_id, moved = _match_or_register_person(
                center, embedding, observation_idx, matched_ids_in_frame,
                max_misses=person_max_misses, confirmation_hits=person_confirmation_hits)
            _TRACKED_PERSONS[person_id]["max_face_size"] = max(
                _TRACKED_PERSONS[person_id].get("max_face_size", 0.0),
                float(max(w, h))
            )
            # Motion = how far this person moved since they were last seen.
            if moved is not None:
                zone_motion_samples[zone_id].append(moved)
            window_person_ids.add(person_id)

            # Collect a few face crops for thumbnail collage
            if len(face_crops_list) < 8:
                face_crops_list.append(det["face_crop"].copy())

    # Aggregate
    group_score = float(np.mean(all_scores)) if all_scores else 0.0
    spatial_zones = {
        zid: round(float(np.mean(scores)), 2)
        for zid, scores in zone_scores_map.items()
    }
    zone_motion_variance = {
        zid: round(float(np.var(samples)), 4) if samples else 0.0
        for zid, samples in zone_motion_samples.items()
    }

    return {
        "engagement_score":  round(group_score, 2),
        "persons_count":     len(window_person_ids),
        "gaze_distribution": gaze_counts,
        "spatial_zones":     spatial_zones,
        "zone_detection_counts": dict(zone_detection_counts),
        "zone_motion_variance": zone_motion_variance,
        "face_crops":        face_crops_list,   # stripped before writing JSON
    }


# ---------------------------------------------------------------------------
# TEACHER ZONE
# ---------------------------------------------------------------------------

def _pick_teacher_zone(zone_detection_counts: dict, zone_motion_variances: dict):
    """
    Teacher zone = most detections AND highest motion variance. Each of the 24
    zones scores detections/max_detections + mean_motion_var/max_mean_motion_var.
    Returns the top zone ID, or None when nothing was detected.
    """
    zones = [f"R{r + 1}C{c + 1}" for r in range(GRID_ROWS) for c in range(GRID_COLS)]
    counts = {z: float((zone_detection_counts or {}).get(z, 0)) for z in zones}
    max_count = max(counts.values()) if counts else 0.0
    if max_count <= 0:
        return None

    mean_var = {}
    for z in zones:
        v = (zone_motion_variances or {}).get(z, [])
        if isinstance(v, (int, float)):
            v = [v]
        mean_var[z] = float(np.mean(v)) if len(v) else 0.0
    max_var = max(mean_var.values())

    def zone_score(z):
        s = counts[z] / max_count
        if max_var > 0:
            s += mean_var[z] / max_var
        return s

    candidates = [z for z in zones if counts[z] > 0]
    return max(candidates, key=lambda z: (zone_score(z), counts[z]))


# ---------------------------------------------------------------------------
# COLLAGE HELPER
# ---------------------------------------------------------------------------

def make_collage_b64(face_crops: list, cell: int = 60) -> str:
    """
    Stack face crops horizontally into a small JPEG collage.
    Returns base64-encoded string, or empty string if no crops.
    """
    if not face_crops:
        return ""

    resized = []
    for crop in face_crops:
        try:
            if crop is None or crop.size == 0:
                continue
            r = cv2.resize(crop, (cell, cell), interpolation=cv2.INTER_AREA)
            resized.append(r)
        except Exception:
            continue

    if not resized:
        return ""

    collage = np.hstack(resized)
    success, buf = cv2.imencode(".jpg", collage, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not success:
        return ""

    return base64.b64encode(buf.tobytes()).decode("utf-8")


# ---------------------------------------------------------------------------
# HTML REPORT (fully offline: inline SVG, no scripts, no external assets)
# ---------------------------------------------------------------------------

_BAND_COLOR = {"good": "#0ca30c", "warn": "#fab219", "crit": "#d03b3b"}
_BAND_TINT  = {"good": "rgba(12,163,12,0.16)", "warn": "rgba(250,178,25,0.24)",
               "crit": "rgba(208,59,59,0.18)"}
_BAND_LABEL = {"good": "Engaged (≥ 70)", "warn": "Partial (50–70)", "crit": "Low (< 50)"}
_GAZE_ORDER = ["forward", "down", "left", "right", "unknown"]
_GAZE_COLOR = {"forward": "#2a78d6", "down": "#eb6834", "left": "#1baf7a",
               "right": "#eda100", "unknown": "#8a8a85"}


def _band(score: float) -> str:
    if score >= 70:
        return "good"
    if score >= 50:
        return "warn"
    return "crit"


def _fmt_mmss(sec: float) -> str:
    total = int(round(max(0.0, float(sec))))
    return f"{total // 60}:{total % 60:02d}"


def _nice_minute_step(span_min: float, max_ticks: int = 9) -> float:
    for step in (0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 240, 480):
        if span_min / step + 1 <= max_ticks:
            return step
    return 10 ** math.ceil(math.log10(max(span_min, 1)))


def _nice_count_step(vmax: float, max_ticks: int = 6) -> int:
    if vmax <= 0:
        return 1
    raw = vmax / max_ticks
    mag = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 5, 10):
        if m * mag >= raw:
            return max(1, int(m * mag))
    return max(1, int(10 * mag))


def _svg_timeline(windows: list, duration_sec: float) -> str:
    W, H = 900, 300
    L, R, T, B = 50, 18, 14, 46
    pw, ph = W - L - R, H - T - B
    end_sec = max([duration_sec] + [w["end_sec"] for w in windows]) if windows else duration_sec
    span_min = max(end_sec / 60.0, 1e-3)

    def X(m):
        return L + (m / span_min) * pw

    def Y(s):
        return T + (1 - s / 100.0) * ph

    out = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" '
           f'aria-label="Group engagement score per window over time in minutes">']
    for lo, hi, band in ((70, 100, "good"), (50, 70, "warn"), (0, 50, "crit")):
        out.append(f'<rect x="{L}" y="{Y(hi):.1f}" width="{pw}" height="{Y(lo) - Y(hi):.1f}" '
                   f'fill="{_BAND_COLOR[band]}" fill-opacity="0.09"/>')
    for v in range(0, 101, 10):
        cls = "grid strong" if v in (50, 70) else "grid"
        out.append(f'<line class="{cls}" x1="{L}" x2="{L + pw}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/>')
        out.append(f'<text class="tick" x="{L - 8}" y="{Y(v) + 4:.1f}" text-anchor="end">{v}</text>')

    step = _nice_minute_step(span_min)
    k = 0
    while k * step <= span_min + 1e-9:
        m = k * step
        out.append(f'<line class="axis" x1="{X(m):.1f}" x2="{X(m):.1f}" y1="{T + ph}" y2="{T + ph + 5}"/>')
        out.append(f'<text class="tick" x="{X(m):.1f}" y="{T + ph + 19}" text-anchor="middle">'
                   f'{round(m, 2):g}</text>')
        k += 1
    out.append(f'<line class="axis" x1="{L}" x2="{L + pw}" y1="{T + ph}" y2="{T + ph}"/>')
    out.append(f'<text class="title" x="{L + pw / 2}" y="{H - 6}" text-anchor="middle">Time (minutes)</text>')
    out.append(f'<text class="title" x="14" y="{T + ph / 2}" text-anchor="middle" '
               f'transform="rotate(-90 14 {T + ph / 2})">Engagement (0–100)</text>')

    pts = []
    for w in windows:
        mid_min = (w["start_sec"] + w["end_sec"]) / 2.0 / 60.0
        pts.append((X(mid_min), Y(float(w["engagement_score"])), w))
    if len(pts) > 1:
        d = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y, _) in enumerate(pts))
        out.append(f'<path class="line" d="{d}"/>')
    for x, y, w in pts:
        s = float(w["engagement_score"])
        tip = (f'Window {w["window_id"]} · {_fmt_mmss(w["start_sec"])}–{_fmt_mmss(w["end_sec"])} · '
               f'score {s:.1f} · {w.get("persons_count", 0)} persons · {_BAND_LABEL[_band(s)]}')
        out.append(f'<g class="pt"><title>{html.escape(tip)}</title>'
                   f'<circle cx="{x:.1f}" cy="{y:.1f}" r="11" fill="transparent"/>'
                   f'<circle class="dot" cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{_BAND_COLOR[_band(s)]}"/></g>')
    out.append("</svg>")
    return "".join(out)


def _svg_gaze(windows: list) -> str:
    W, H = 900, 280
    L, R, T, B = 50, 18, 14, 46
    pw, ph = W - L - R, H - T - B
    n = max(1, len(windows))
    totals = [sum(int(w["gaze_distribution"].get(g, 0)) for g in _GAZE_ORDER) for w in windows]
    vmax = max(totals) if totals else 0
    step = _nice_count_step(vmax)
    ymax = max(step, math.ceil(vmax / step) * step) if vmax > 0 else 1

    def Y(v):
        return T + (1 - v / ymax) * ph

    out = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" '
           f'aria-label="Stacked gaze direction counts per window">']
    v = 0
    while v <= ymax:
        out.append(f'<line class="grid" x1="{L}" x2="{L + pw}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/>')
        out.append(f'<text class="tick" x="{L - 8}" y="{Y(v) + 4:.1f}" text-anchor="end">{v}</text>')
        v += step

    slot = pw / n
    bar_w = max(1.0, slot * 0.72)
    label_every = max(1, math.ceil(n / 15))
    for i, w in enumerate(windows):
        x = L + i * slot + (slot - bar_w) / 2
        y_cursor = Y(0)
        parts = []
        for g in _GAZE_ORDER:
            c = int(w["gaze_distribution"].get(g, 0))
            if c <= 0:
                continue
            seg_h = c / ymax * ph
            y_top = y_cursor - seg_h
            inset = 1.0 if seg_h > 4 else 0.0   # 2px surface gap between stacked segments
            parts.append(f'<rect x="{x:.1f}" y="{y_top + inset:.1f}" width="{bar_w:.1f}" '
                         f'height="{max(seg_h - 2 * inset, 0.5):.1f}" fill="{_GAZE_COLOR[g]}"/>')
            y_cursor = y_top
        counts = ", ".join(f"{g} {int(w['gaze_distribution'].get(g, 0))}" for g in _GAZE_ORDER)
        tip = f'Window {w["window_id"]} ({_fmt_mmss(w["start_sec"])}–{_fmt_mmss(w["end_sec"])}): {counts}'
        out.append(f'<g class="bar"><title>{html.escape(tip)}</title>'
                   f'<rect x="{L + i * slot:.1f}" y="{T}" width="{slot:.1f}" height="{ph}" fill="transparent"/>'
                   f'{"".join(parts)}</g>')
        if i % label_every == 0:
            out.append(f'<text class="tick" x="{L + i * slot + slot / 2:.1f}" y="{T + ph + 19}" '
                       f'text-anchor="middle">W{w["window_id"]}</text>')
    out.append(f'<line class="axis" x1="{L}" x2="{L + pw}" y1="{T + ph}" y2="{T + ph}"/>')
    out.append(f'<text class="title" x="{L + pw / 2}" y="{H - 6}" text-anchor="middle">Window</text>')
    out.append(f'<text class="title" x="14" y="{T + ph / 2}" text-anchor="middle" '
               f'transform="rotate(-90 14 {T + ph / 2})">Face detections</text>')
    out.append("</svg>")
    return "".join(out)


def generate_engagement_report(windows: list, stats: dict, output_path: Path):
    """
    Write a self-contained engagement_report.html (works offline) with:
      1. Session summary numbers
      2. Engagement timeline (inline SVG, minutes on x, 0-100 on y, score bands)
      3. Gaze distribution per window (inline SVG stacked bars)
      4. 4×6 spatial heatmap (grey = no faces ever seen in that zone)
      5. 3 worst windows with face collage thumbnails
    """
    esc = html.escape
    duration = float(stats.get("session_duration_sec", 0.0))

    # Spatial heatmap
    zones_seen = set()
    for w in windows:
        zones_seen.update(w.get("spatial_zones", {}).keys())
    heatmap_data = stats.get("session_spatial_heatmap", {})
    heatmap_rows = ""
    for r in range(1, GRID_ROWS + 1):
        heatmap_rows += f"<tr><th scope=\"row\">Row {r}</th>"
        for c in range(1, GRID_COLS + 1):
            zid = f"R{r}C{c}"
            zone = heatmap_data.get(zid, {"score": 0, "is_teacher": False})
            val, is_teacher = zone["score"], zone["is_teacher"]
            classes = ["cell"]
            if zid in zones_seen:
                style = f'background:{_BAND_TINT[_band(val)]};'
                body = f'<span class="zid">{zid}</span><b>{val}</b>'
                tip = f"{zid}: average score {val}"
            else:
                classes.append("empty")
                style = ""
                body = f'<span class="zid">{zid}</span><span class="nf">no faces</span>'
                tip = f"{zid}: no faces detected"
            if is_teacher:
                classes.append("teacher")
                body += '<span class="badge">Teacher zone</span>'
                tip += " (teacher zone)"
            heatmap_rows += (f'<td class="{" ".join(classes)}" style="{style}" title="{esc(tip)}">'
                             f'{body}</td>')
        heatmap_rows += "</tr>"

    # Worst 3 windows
    worst3_html = ""
    for w in stats.get("worst_3_windows", []):
        b64 = w.get("thumbnail_collage_b64", "")
        img_tag = (f'<img src="data:image/jpeg;base64,{b64}" alt="Faces detected in window {w["window_id"]}">'
                   if b64 else '<p class="muted">No face crops available</p>')
        worst3_html += f"""
      <div class="worst">
        <div class="worst-head">
          <span class="wid">Window {w['window_id']}</span>
          <span>{_fmt_mmss(w['start_sec'])} – {_fmt_mmss(w['end_sec'])}
            <span class="muted">({w['start_sec']:.1f}s – {w['end_sec']:.1f}s)</span></span>
          <span>Score <b>{w['score']}%</b> <span class="chip {_band(float(w['score']))}">{_BAND_LABEL[_band(float(w['score']))]}</span></span>
        </div>
        {img_tag}
      </div>"""

    # Legends + data table
    band_legend = "".join(
        f'<span><i class="sw round" style="background:{_BAND_COLOR[b]}"></i>{_BAND_LABEL[b]}</span>'
        for b in ("good", "warn", "crit"))
    gaze_legend = "".join(
        f'<span><i class="sw" style="background:{_GAZE_COLOR[g]}"></i>{g.capitalize()}</span>'
        for g in _GAZE_ORDER)
    table_rows = "".join(
        f"<tr><td>W{w['window_id']}</td><td>{_fmt_mmss(w['start_sec'])}–{_fmt_mmss(w['end_sec'])}</td>"
        f"<td>{w['engagement_score']}</td><td>{w.get('persons_count', 0)}</td>"
        + "".join(f"<td>{int(w['gaze_distribution'].get(g, 0))}</td>" for g in _GAZE_ORDER)
        + "</tr>"
        for w in windows)

    peak, trough = stats["peak_window"], stats["trough_window"]
    teacher = stats.get("teacher_zone") or "—"

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Classroom Engagement Report</title>
<style>
  :root {{
    --bg: #f3f4f6; --surface: #ffffff; --surface-2: #f0f4ff; --text: #111827;
    --text-2: #4b5563; --muted: #6b7280; --grid: #e5e7eb; --axis: #9ca3af;
    --line: #52514e; --accent: #1e3a5f; --empty: #eceae6; --empty-ink: #8a8a85;
    --teacher: #7f1d1d;
  }}
  @media (prefers-color-scheme: dark) {{
    :root {{
      --bg: #111111; --surface: #1a1a19; --surface-2: #232321; --text: #f0efec;
      --text-2: #c3c2b7; --muted: #9a9990; --grid: #2e2e2b; --axis: #5f5e58;
      --line: #c3c2b7; --accent: #9ec5f4; --empty: #262624; --empty-ink: #8a8a85;
      --teacher: #f0a0a0;
    }}
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
         background: var(--bg); color: var(--text); line-height: 1.4; }}
  .header {{ background: linear-gradient(135deg,#1e3a5f,#2563eb); color:#fff; padding:28px 36px; }}
  .header h1 {{ font-size:26px; font-weight:700; }}
  .header p  {{ font-size:13px; opacity:.85; margin-top:4px; }}
  .container {{ max-width:1100px; margin:0 auto; padding:24px 16px; }}
  .card {{ background:var(--surface); border-radius:10px; box-shadow:0 1px 6px rgba(0,0,0,.08);
           padding:24px; margin-bottom:24px; }}
  .card h2 {{ font-size:17px; font-weight:600; color:var(--accent);
              border-bottom:2px solid var(--grid); padding-bottom:10px; margin-bottom:14px; }}
  .sub {{ font-size:12px; color:var(--muted); margin-bottom:12px; }}
  .stats-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:14px; }}
  .stat {{ background:var(--surface-2); border-radius:8px; padding:16px; text-align:center; }}
  .stat .val {{ font-size:30px; font-weight:700; color:#2563eb; }}
  .stat .lbl {{ font-size:12px; color:var(--muted); margin-top:4px; }}
  svg.chart {{ width:100%; height:auto; display:block; }}
  svg.chart text {{ font-family:inherit; }}
  svg .tick {{ font-size:11px; fill:var(--text-2); }}
  svg .title {{ font-size:12px; fill:var(--muted); }}
  svg .grid {{ stroke:var(--grid); stroke-width:1; }}
  svg .grid.strong {{ stroke:var(--axis); stroke-dasharray:4 4; }}
  svg .axis {{ stroke:var(--axis); stroke-width:1; }}
  svg .line {{ fill:none; stroke:var(--line); stroke-width:2; stroke-linejoin:round; }}
  svg .dot {{ stroke:var(--surface); stroke-width:2; }}
  svg .pt:hover .dot {{ r:7; }}
  svg .bar:hover rect:not([fill="transparent"]) {{ opacity:.8; }}
  .legend {{ display:flex; flex-wrap:wrap; gap:16px; font-size:12px; color:var(--text-2); margin-top:10px; }}
  .legend span {{ display:inline-flex; align-items:center; gap:6px; }}
  .sw {{ width:14px; height:14px; border-radius:3px; display:inline-block; }}
  .sw.round {{ border-radius:50%; }}
  .scroll {{ overflow-x:auto; }}
  table.heatmap {{ width:100%; border-collapse:separate; border-spacing:4px; min-width:520px; table-layout:fixed; }}
  table.heatmap thead th:first-child {{ width:60px; }}
  table.heatmap th {{ font-size:12px; color:var(--text-2); font-weight:600; padding:4px; }}
  td.cell {{ height:74px; text-align:center; vertical-align:middle; border-radius:6px;
             border:1px solid var(--grid); font-size:12px; position:relative; }}
  td.cell .zid {{ display:block; font-size:10px; color:var(--muted); }}
  td.cell b {{ font-size:18px; }}
  td.cell.empty {{ background:repeating-linear-gradient(45deg,var(--empty),var(--empty) 6px,transparent 6px,transparent 12px), var(--empty); }}
  td.cell .nf {{ color:var(--empty-ink); font-size:11px; font-style:italic; }}
  td.cell.teacher {{ outline:3px solid #b91c1c; outline-offset:-3px; }}
  .badge {{ display:block; margin-top:4px; font-size:10px; font-weight:700; color:var(--teacher);
            text-transform:uppercase; letter-spacing:.04em; }}
  .worst {{ border:1px solid var(--grid); border-radius:8px; padding:16px; margin-bottom:12px; }}
  .worst-head {{ display:flex; flex-wrap:wrap; gap:8px 18px; align-items:center; font-size:14px; color:var(--text); }}
  .worst-head .wid {{ font-weight:700; }}
  .worst img {{ max-width:100%; border-radius:4px; margin-top:10px; display:block; }}
  .chip {{ font-size:11px; padding:2px 8px; border-radius:999px; margin-left:6px; color:var(--text); }}
  .chip.good {{ background:rgba(12,163,12,.18); }} .chip.warn {{ background:rgba(250,178,25,.28); }}
  .chip.crit {{ background:rgba(208,59,59,.2); }}
  .muted {{ color:var(--muted); font-size:12px; }}
  details {{ margin-top:14px; font-size:13px; }}
  details summary {{ cursor:pointer; color:var(--text-2); }}
  table.data {{ border-collapse:collapse; margin-top:10px; font-size:12px; min-width:560px; }}
  table.data th, table.data td {{ padding:4px 10px; border-bottom:1px solid var(--grid); text-align:right; }}
  table.data th:first-child, table.data td:first-child {{ text-align:left; }}
  @media (max-width:600px) {{ .header {{ padding:20px 16px; }} .card {{ padding:16px; }} }}
</style>
</head>
<body>

<div class="header">
  <h1>Classroom Engagement Report</h1>
  <p>Sentio Mind &nbsp;|&nbsp; Generated: {esc(str(stats['date']))} &nbsp;|&nbsp; Video: {esc(str(stats['video']))}</p>
</div>

<div class="container">

  <div class="card">
    <h2>Session Summary</h2>
    <div class="stats-grid">
      <div class="stat"><div class="val">{stats['overall_engagement_score']}%</div><div class="lbl">Overall Engagement</div></div>
      <div class="stat"><div class="val">{_fmt_mmss(duration)}</div><div class="lbl">Session Duration (m:ss)</div></div>
      <div class="stat"><div class="val">{len(windows)}</div><div class="lbl">Time Windows ({WINDOW_SEC}s)</div></div>
      <div class="stat"><div class="val">{stats['total_persons_detected']}</div><div class="lbl">Total Persons</div></div>
      <div class="stat"><div class="val">{peak['engagement_score']}%</div><div class="lbl">Peak · W{peak['window_id']} @ {_fmt_mmss(peak['start_sec'])}</div></div>
      <div class="stat"><div class="val">{trough['engagement_score']}%</div><div class="lbl">Trough · W{trough['window_id']} @ {_fmt_mmss(trough['start_sec'])}</div></div>
      <div class="stat"><div class="val">{esc(teacher)}</div><div class="lbl">Teacher Zone</div></div>
    </div>
  </div>

  <div class="card">
    <h2>Engagement Timeline (every {WINDOW_SEC}s)</h2>
    <p class="sub">Group score per window (mean of all face scores; 0 when no faces). Hover a point for details.</p>
    {_svg_timeline(windows, duration)}
    <div class="legend">{band_legend}</div>
  </div>

  <div class="card">
    <h2>Gaze Distribution per Window</h2>
    <p class="sub">Face detections per window, stacked by estimated gaze direction. Hover a bar for counts.</p>
    {_svg_gaze(windows)}
    <div class="legend">{gaze_legend}</div>
    <details>
      <summary>Show per-window data table</summary>
      <div class="scroll">
      <table class="data">
        <thead><tr><th>Window</th><th>Time (m:ss)</th><th>Score</th><th>Persons</th>
        <th>Forward</th><th>Down</th><th>Left</th><th>Right</th><th>Unknown</th></tr></thead>
        <tbody>{table_rows}</tbody>
      </table>
      </div>
    </details>
  </div>

  <div class="card">
    <h2>Spatial Zone Heatmap ({GRID_ROWS} rows × {GRID_COLS} columns)</h2>
    <p class="sub">Average engagement score per image zone across the session. Zones are regions of the camera frame, not seats.</p>
    <div class="scroll">
    <table class="heatmap">
      <thead><tr><th></th>{''.join(f'<th scope="col">Col {c}</th>' for c in range(1, GRID_COLS + 1))}</tr></thead>
      <tbody>{heatmap_rows}</tbody>
    </table>
    </div>
    <div class="legend">
      <span><i class="sw" style="background:{_BAND_TINT['good']}"></i>{_BAND_LABEL['good']}</span>
      <span><i class="sw" style="background:{_BAND_TINT['warn']}"></i>{_BAND_LABEL['warn']}</span>
      <span><i class="sw" style="background:{_BAND_TINT['crit']}"></i>{_BAND_LABEL['crit']}</span>
      <span><i class="sw" style="background:var(--empty);border:1px solid var(--grid)"></i>No faces</span>
      <span><i class="sw" style="outline:3px solid #b91c1c;outline-offset:-3px"></i>Teacher zone (most detections + motion)</span>
    </div>
  </div>

  <div class="card">
    <h2>Worst 3 Windows (Lowest Engagement)</h2>
    <p class="sub">Flagged for counsellor review. Face evidence shown below.</p>
    {worst3_html}
  </div>

</div>
</body>
</html>
"""
    output_path.write_text(html_doc, encoding="utf-8")
    print(f"  HTML report written -> {output_path}")


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def _finish_window(window_buf, windows, frame_w, frame_h, start_sec, end_sec):
    result = process_window(window_buf, frame_w, frame_h)
    result.update({
        "window_id": len(windows) + 1,
        "start_sec": round(start_sec, 2),
        "end_sec":   round(end_sec, 2),
    })
    windows.append(result)
    faces = sum(result["gaze_distribution"].values())
    print(f"  W{result['window_id']:<3} {_fmt_mmss(start_sec)}-{_fmt_mmss(end_sec)}  "
          f"score {result['engagement_score']:6.2f}  faces {faces:4d}  persons {result['persons_count']:3d}",
          flush=True)
    return result


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass

    t_start = time.time()
    if len(sys.argv) > 1:                      # optional: python solution.py path/to/any_video.mp4
        VIDEO_PATH = Path(sys.argv[1])
    if not VIDEO_PATH.exists():
        print(f"ERROR: {VIDEO_PATH} not found  (usage: python solution.py [path/to/video])")
        sys.exit(1)

    cap   = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        print(f"ERROR: could not open {VIDEO_PATH}")
        sys.exit(1)
    fps   = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if not fps or fps != fps or fps <= 0:
        fps = 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fw    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frames_per_window = max(1, int(WINDOW_SEC * fps))
    windows       = []
    window_buf    = []
    pending       = None   # last full window, scored one step late so a short tail can join it
    w_start_sec   = 0.0
    frame_idx     = 0
    _TRACKED_PERSONS = {}
    _NEXT_PERSON_ID = 1
    _OBS_COUNTER = 0

    print(f"Processing {VIDEO_PATH}  |  {total / fps:.1f}s  |  {total} frames  |  {fw}x{fh}  |  window={WINDOW_SEC}s")
    print(f"Sampling every {SAMPLE_EVERY_N}th frame of {fps:.2f} fps -> effective analysis rate "
          f"{fps / SAMPLE_EVERY_N:.2f} fps")
    print(f"Detectors: mediapipe={'yes' if _get_face_detection() else 'no'}  "
          f"face_recognition={'yes' if face_recognition is not None else 'no'}  "
          f"mtcnn=lazy (only if others find nothing)  haar=yes  |  emotion={'on' if USE_EMOTION else 'off'}")
    print(f"Embedding workers: {EMBED_WORKERS if _start_embed_pool() else 1}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        ts = frame_idx / fps

        if frame_idx % SAMPLE_EVERY_N == 0:
            window_buf.append((frame_idx, ts, frame.copy()))

        if (frame_idx + 1) % frames_per_window == 0:
            if pending:
                _finish_window(*pending)
            pending       = (window_buf, windows, fw, fh, w_start_sec, ts)
            window_buf    = []
            w_start_sec   = ts + 1 / fps

        frame_idx += 1
    cap.release()

    # The last partial window (also covers containers that misreport frame count):
    # - no sampled frame in it (e.g. 900 frames at 29.97 fps): dropped, never an empty 0-score window
    # - shorter than half a window: merged into the previous window, so a 1-second slice
    #   can't become the session's peak or trough
    # - otherwise: its own window
    tail_end = (frame_idx - 1) / fps
    if pending and window_buf and (frame_idx / fps - w_start_sec) < WINDOW_SEC / 2:
        p_buf, p_start = pending[0], pending[4]
        pending    = (p_buf + window_buf, windows, fw, fh, p_start, tail_end)
        window_buf = []
    if pending:
        _finish_window(*pending)
    if window_buf:
        _finish_window(window_buf, windows, fw, fh, w_start_sec, tail_end)
    if _EMBED_POOL:
        _EMBED_POOL.shutdown()

    if not windows:
        print("ERROR: no frames could be read from the video")
        sys.exit(1)

    dur = (frame_idx / fps) if frame_idx > 0 else (total / fps)

    # Session heatmap
    zone_scores = defaultdict(list)
    zone_detection_counts = defaultdict(int)
    zone_motion_variances = defaultdict(list)
    for w in windows:
        for zid, score in w["spatial_zones"].items():
            zone_scores[zid].append(score)
        for zid, count in w.get("zone_detection_counts", {}).items():
            zone_detection_counts[zid] += count
        for zid, variance in w.get("zone_motion_variance", {}).items():
            zone_motion_variances[zid].append(variance)

    teacher_zone = _pick_teacher_zone(zone_detection_counts, zone_motion_variances)

    heatmap = {
        f"R{r+1}C{c+1}": {
            "score": int(np.mean(zone_scores[f"R{r+1}C{c+1}"])) if zone_scores[f"R{r+1}C{c+1}"] else 0,
            "is_teacher": f"R{r+1}C{c+1}" == teacher_zone
        }
        for r in range(GRID_ROWS) for c in range(GRID_COLS)
    }

    scores   = [w["engagement_score"] for w in windows]
    peak     = max(windows, key=lambda w: w["engagement_score"])
    trough   = min(windows, key=lambda w: w["engagement_score"])
    worst3   = sorted(windows, key=lambda w: w["engagement_score"])[:3]

    for w in worst3:
        w["thumbnail_collage_b64"] = make_collage_b64(w.get("face_crops", []))

    def clean(w):
        return {k: v for k, v in w.items() if k != "face_crops"}

    stats = {
        "source":                   "p3_classroom_engagement",
        "video":                    str(VIDEO_PATH),
        "date":                     str(date.today()),
        "session_duration_sec":     round(dur, 2),
        "window_size_sec":          WINDOW_SEC,
        "total_persons_detected":   sum(
            1
            for person in _TRACKED_PERSONS.values()
            if person.get("confirmed") or person.get("max_face_size", 0.0) >= 55
        ),
        "overall_engagement_score": int(np.mean(scores)) if scores else 0,
        "peak_window":    clean(peak),
        "trough_window":  clean(trough),
        "worst_3_windows": [
            {
                "window_id":              w["window_id"],
                "start_sec":              w["start_sec"],
                "end_sec":                w["end_sec"],
                "score":                  w["engagement_score"],
                "thumbnail_collage_b64":  w.get("thumbnail_collage_b64", ""),
            }
            for w in worst3
        ],
        "time_windows": [clean(w) for w in windows],
        "session_spatial_heatmap": heatmap,
        "teacher_zone": teacher_zone,
    }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"  JSON written -> {OUTPUT_JSON}")

    generate_engagement_report(windows, stats, REPORT_HTML_OUT)

    gaze_totals = {g: sum(w["gaze_distribution"].get(g, 0) for w in windows) for g in _GAZE_ORDER}
    per_window = [w["persons_count"] for w in windows]
    print()
    print("=" * 60)
    print(f"  Overall engagement:  {stats['overall_engagement_score']}%")
    print(f"  Peak:    window {peak['window_id']}  @ {peak['start_sec']:.0f}s  =  {peak['engagement_score']}%")
    print(f"  Trough:  window {trough['window_id']}  @ {trough['start_sec']:.0f}s  =  {trough['engagement_score']}%")
    print(f"  Total persons: {stats['total_persons_detected']}  "
          f"(per window {min(per_window)}-{max(per_window)})")
    print(f"  Gaze totals: {gaze_totals}")
    print(f"  Teacher Zone: {teacher_zone}")
    print(f"  Report -> {REPORT_HTML_OUT}")
    print(f"  JSON   -> {OUTPUT_JSON}")
    print(f"  Run time: {time.time() - t_start:.1f}s")
    print("=" * 60)
