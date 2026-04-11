"""
solution.py
Sentio Mind · Classroom Engagement Heatmap & Group Analysis
"""

import cv2
import json
import base64
import numpy as np
from pathlib import Path
from datetime import date
from collections import defaultdict

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
VIDEO_PATH      = Path("video_sample_1.mov")
REPORT_HTML_OUT = Path("engagement_report.html")
OUTPUT_JSON     = Path("engagement_output.json")

WINDOW_SEC      = 6       # seconds per analysis window
SAMPLE_EVERY_N  = 5       # analyse every Nth frame inside a window (speed trade-off)
GRID_ROWS       = 4
GRID_COLS       = 6

# ---------------------------------------------------------------------------
# GLOBAL: Load Haar cascade once
# ---------------------------------------------------------------------------
_FACE_CASCADE = None
_TRACKED_PERSONS = {}
_NEXT_PERSON_ID = 1


# ---------------------------------------------------------------------------
# GAZE & EYE OPENNESS
# ---------------------------------------------------------------------------

def estimate_gaze(face_crop: np.ndarray) -> str:
    """
    Estimate gaze direction from a face crop using brightness gradient on the
    eye region.

    Returns one of: "forward", "down", "left", "right", "unknown"
    """
    try:
        if face_crop is None or face_crop.size == 0:
            return "unknown"

        h, w = face_crop.shape[:2]
        if h < 20 or w < 20:
            return "unknown"

        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY) if len(face_crop.shape) == 3 else face_crop

        # Focus on the upper-middle 40% of the face (eye region)
        eye_top    = int(h * 0.20)
        eye_bottom = int(h * 0.55)
        eye_region = gray[eye_top:eye_bottom, :]

        if eye_region.size == 0:
            return "unknown"

        # Split eye region into left, right, top, bottom quadrants
        mid_x = w // 2
        mid_y = (eye_bottom - eye_top) // 2

        left_half  = eye_region[:, :mid_x]
        right_half = eye_region[:, mid_x:]
        top_half   = eye_region[:mid_y, :]
        bottom_half= eye_region[mid_y:, :]

        # Dark region = iris/pupil; darker side = gaze direction
        mean_left   = np.mean(left_half)
        mean_right  = np.mean(right_half)
        mean_top    = np.mean(top_half)
        mean_bottom = np.mean(bottom_half)

        h_diff = mean_left - mean_right   # positive = right darker = gaze left
        v_diff = mean_top  - mean_bottom  # positive = bottom darker = gaze down

        threshold = 8.0

        if abs(h_diff) < threshold and abs(v_diff) < threshold:
            return "forward"
        elif abs(v_diff) >= abs(h_diff):
            return "down" if mean_bottom < mean_top else "forward"
        else:
            return "left" if mean_right < mean_left else "right"

    except Exception:
        return "unknown"


def estimate_eye_openness(face_crop: np.ndarray) -> float:
    """
    Estimate eye openness as a ratio scaled 0-100.
    Uses edge density in the eye region as a proxy for how open the eyes are.
    Returns 50.0 if detection fails.
    """
    try:
        if face_crop is None or face_crop.size == 0:
            return 50.0

        h, w = face_crop.shape[:2]
        if h < 20 or w < 20:
            return 50.0

        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY) if len(face_crop.shape) == 3 else face_crop

        # Eye region: rows 20%–50% of face height
        eye_top    = int(h * 0.20)
        eye_bottom = int(h * 0.50)
        eye_region = gray[eye_top:eye_bottom, int(w * 0.1):int(w * 0.9)]

        if eye_region.size == 0:
            return 50.0

        # Detect horizontal edges (eyelid lines)
        edges = cv2.Canny(eye_region, 30, 80)
        edge_density = np.sum(edges > 0) / edges.size  # 0.0 – 1.0

        # Map edge density to 0-100; typical open eye has ~0.05–0.15 density
        openness = float(np.clip(edge_density * 600, 10, 100))
        return round(openness, 2)

    except Exception:
        return 50.0


# ---------------------------------------------------------------------------
# PER-FACE ENGAGEMENT SCORE
# ---------------------------------------------------------------------------

def score_face(face_crop: np.ndarray) -> dict:
    """
    Compute engagement score for one detected face.

    Formula:
      face_engagement = (forward_gaze × 40) + (eye_openness × 0.25) + (head_pose × 0.35)
      forward_gaze = 1 if gaze == "forward" else 0.25
      head_pose    = 1.0 if gaze == "forward" else 0.3
    """
    gaze         = estimate_gaze(face_crop)
    eye_openness = estimate_eye_openness(face_crop)

    forward_gaze = 1.0 if gaze == "forward" else 0.25
    head_pose    = 1.0 if gaze == "forward" else 0.3

    score = (forward_gaze * 40) + (eye_openness * 0.25) + (head_pose * 35)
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
def detect_faces(frame: np.ndarray) -> list:
    """
    Detect all faces in a frame.
    Applies CLAHE first, then uses Haar cascade + additional filters to reduce false positives.
    Returns: [{"bbox": (x,y,w,h), "face_crop": ndarray}, ...]
    """
    if frame is None or frame.size == 0:
        return []

    detections = []

    # Apply CLAHE to improve contrast
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_eq = clahe.apply(gray)

    global _FACE_CASCADE
    if _FACE_CASCADE is None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        _FACE_CASCADE = cv2.CascadeClassifier(cascade_path)
    cascade = _FACE_CASCADE

    # Detect faces with stricter parameters
    faces = cascade.detectMultiScale(
        gray_eq,
        scaleFactor=1.1,
        minNeighbors=6,  # Increased to reduce false positives
        minSize=(40, 40),  # Increased to ignore very small detections
        flags=cv2.CASCADE_SCALE_IMAGE
    )

    h_frame, w_frame = frame.shape[:2]
    for (x, y, w, h) in faces:
        # Aspect ratio filter to reject non-face shapes
        if w / h < 0.6 or w / h > 1.5:
            continue

        # Reject very dark or very bright regions
        face_crop = frame[y:y+h, x:x+w]
        if np.mean(face_crop) < 30 or np.mean(face_crop) > 220:
            continue

        # Edge density filter to reject ladder-like structures
        edges = cv2.Canny(face_crop, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size
        if edge_density > 0.2:  # Threshold for edge density
            continue

        # Texture analysis filter to reject non-face textures
        laplacian_var = cv2.Laplacian(gray_eq[y:y+h, x:x+w], cv2.CV_64F).var()
        if laplacian_var < 20:  # Increased threshold for texture variance
            continue

        # Skin color filter to reject non-face regions
        hsv = cv2.cvtColor(face_crop, cv2.COLOR_BGR2HSV)
        lower_skin = np.array([0, 20, 70], dtype=np.uint8)
        upper_skin = np.array([20, 255, 255], dtype=np.uint8)
        skin_mask = cv2.inRange(hsv, lower_skin, upper_skin)
        skin_ratio = np.sum(skin_mask > 0) / skin_mask.size
        if skin_ratio < 0.3:  # Threshold for skin color ratio
            continue

        # Clamp crop bounds
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(w_frame, x + w)
        y2 = min(h_frame, y + h)

        face_crop = frame[y1:y2, x1:x2]
        if face_crop.size == 0:
            continue

        detections.append({
            "bbox":      (x, y, w, h),
            "face_crop": face_crop,
        })

    return detections



# ---------------------------------------------------------------------------
# PROCESS ONE TIME WINDOW
# ---------------------------------------------------------------------------

def process_window(frames_in_window: list, frame_w: int, frame_h: int) -> dict:
    """
    Process a list of (frame_idx, timestamp_sec, ndarray) tuples.
    Returns aggregated metrics for the window.
    """
    global _TRACKED_PERSONS, _NEXT_PERSON_ID

    person_match_threshold = 60
    person_confirmation_hits = 2
    person_max_misses = 12
    person_single_detection_min_size = 55

    def is_same_person(new_face_center, existing_center, threshold=person_match_threshold):
        new_center = np.array(new_face_center, dtype=np.float32)
        old_center = np.array(existing_center, dtype=np.float32)
        return float(np.linalg.norm(new_center - old_center)) <= threshold

    def match_or_register_person(face_center, observation_idx, matched_ids_in_frame):
        nonlocal person_match_threshold, person_confirmation_hits, person_max_misses
        matched_person_id = None
        matched_distance = float("inf")
        face_center = np.array(face_center, dtype=np.float32)

        for person_id, person in _TRACKED_PERSONS.items():
            if person_id in matched_ids_in_frame:
                continue
            if observation_idx - person["last_seen_observation"] > person_max_misses:
                continue

            existing_center = person["center"]
            if not is_same_person(face_center, existing_center, threshold=person_match_threshold):
                continue

            distance = float(np.linalg.norm(face_center - existing_center))
            if distance < matched_distance:
                matched_distance = distance
                matched_person_id = person_id

        if matched_person_id is None:
            matched_person_id = _NEXT_PERSON_ID
            _TRACKED_PERSONS[matched_person_id] = {
                "center": face_center,
                "hits": 1,
                "confirmed": False,
                "last_seen_observation": observation_idx,
                "max_face_size": 0.0,
            }
            next_person_id = _NEXT_PERSON_ID + 1
        else:
            _TRACKED_PERSONS[matched_person_id]["center"] = face_center
            _TRACKED_PERSONS[matched_person_id]["hits"] += 1
            _TRACKED_PERSONS[matched_person_id]["last_seen_observation"] = observation_idx
            if _TRACKED_PERSONS[matched_person_id]["hits"] >= person_confirmation_hits:
                _TRACKED_PERSONS[matched_person_id]["confirmed"] = True
            next_person_id = _NEXT_PERSON_ID

        matched_ids_in_frame.add(matched_person_id)
        return matched_person_id, next_person_id

    all_scores      = []
    gaze_counts     = {"forward": 0, "down": 0, "left": 0, "right": 0, "unknown": 0}
    zone_scores_map = defaultdict(list)
    zone_detection_counts = defaultdict(int)
    zone_motion_samples = defaultdict(list)
    face_crops_list = []
    window_person_ids = set()
    prev_zone_centers = {}

    # Sample every Nth frame from the window
    sampled = frames_in_window[::SAMPLE_EVERY_N] if len(frames_in_window) > SAMPLE_EVERY_N else frames_in_window

    for observation_idx, (frame_idx, ts, frame) in enumerate(sampled):
        detections = detect_faces(frame)
        matched_ids_in_frame = set()

        for det in detections:
            result = score_face(det["face_crop"])
            score  = result["score"]
            gaze   = result["gaze"]
            x, y, w, h = det["bbox"]

            all_scores.append(score)
            gaze_counts[gaze] = gaze_counts.get(gaze, 0) + 1

            zone_id = get_zone(det["bbox"], frame_w, frame_h)
            zone_scores_map[zone_id].append(score)
            zone_detection_counts[zone_id] += 1

            center = np.array([x + (w / 2.0), y + (h / 2.0)], dtype=np.float32)
            person_id, _NEXT_PERSON_ID = match_or_register_person(center, observation_idx, matched_ids_in_frame)
            _TRACKED_PERSONS[person_id]["max_face_size"] = max(
                _TRACKED_PERSONS[person_id].get("max_face_size", 0.0),
                float(max(w, h))
            )
            if zone_id in prev_zone_centers:
                motion = float(np.linalg.norm(center - prev_zone_centers[zone_id]))
                zone_motion_samples[zone_id].append(motion)
            prev_zone_centers[zone_id] = center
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
# HTML REPORT
# ---------------------------------------------------------------------------

def generate_engagement_report(windows: list, stats: dict, output_path: Path):
    """
    Write a self-contained engagement_report.html with:
      1. Session summary numbers
      2. Engagement timeline chart (Chart.js via CDN fallback to inline bars)
      3. 4×6 spatial heatmap
      4. 3 worst windows with face collage thumbnails
    """

    def score_to_color(score: float) -> str:
        """Red at 0, white at 50, green at 100."""
        score = max(0, min(100, float(score)))
        if score <= 50:
            t = score / 50.0
            r = 239
            g = int(68  + (255 - 68)  * t)
            b = int(68  + (255 - 68)  * t)
        else:
            t = (score - 50) / 50.0
            r = int(255 - (255 - 34)  * t)
            g = int(255 - (255 - 197) * t)
            b = int(255 - (255 - 94)  * t)
        return f"rgb({r},{g},{b})"

    # Build timeline data
    labels  = [f"{w['start_sec']:.0f}s" for w in windows]
    scores  = [w["engagement_score"] for w in windows]

    heatmap_data = stats.get("session_spatial_heatmap", {})
    heatmap_rows = ""
    for r in range(1, GRID_ROWS + 1):
        heatmap_rows += "<tr>"
        for c in range(1, GRID_COLS + 1):
            zid   = f"R{r}C{c}"
            zone  = heatmap_data.get(zid, {"score": 0, "is_teacher": False})
            val   = zone["score"]
            is_teacher = zone["is_teacher"]
            color = score_to_color(val)
            border = "3px solid #b91c1c" if is_teacher else "1px solid #ccc"
            badge = '<div style="margin-top:6px;font-size:10px;font-weight:700;color:#7f1d1d;">Teacher Zone</div>' if is_teacher else ""
            heatmap_rows += (
                f'<td style="background:{color};color:#333;font-size:11px;'
                f'padding:10px 4px;text-align:center;border:{border};">'
                f'{zid}<br><b>{val}</b>'
                f'{badge}'
                f'</td>'
            )
        heatmap_rows += "</tr>"
   
    
    # Build worst 3 windows section
    worst3_html = ""
    for w in stats.get("worst_3_windows", []):
        b64 = w.get("thumbnail_collage_b64", "")
        img_tag = (
            f'<img src="data:image/jpeg;base64,{b64}" '
            f'style="max-width:100%;border-radius:4px;margin-top:8px;">'
            if b64 else '<p style="color:#aaa;font-size:12px;">No face crops available</p>'
        )
        worst3_html += f"""
        <div style="background:#fff;border:1px solid #e5e7eb;border-radius:8px;padding:16px;margin-bottom:12px;">
          <div style="font-weight:600;color:#374151;">
            Window {w['window_id']} &nbsp;|&nbsp; {w['start_sec']:.1f}s – {w['end_sec']:.1f}s
            &nbsp;|&nbsp; Score: <span style="color:#ef4444;">{w['score']}%</span>
          </div>
          {img_tag}
        </div>
        """

    # Build gaze breakdown for all windows (stacked bar)
    gaze_labels  = json.dumps(labels)
    gaze_forward = json.dumps([w["gaze_distribution"].get("forward", 0) for w in windows])
    gaze_down    = json.dumps([w["gaze_distribution"].get("down",    0) for w in windows])
    gaze_left    = json.dumps([w["gaze_distribution"].get("left",    0) for w in windows])
    gaze_right   = json.dumps([w["gaze_distribution"].get("right",   0) for w in windows])

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Classroom Engagement Report — Sentio Mind</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
         background: #f3f4f6; color: #111827; }}
  .header {{ background: linear-gradient(135deg,#1e3a5f,#2563eb);
             color:#fff; padding:28px 36px; }}
  .header h1 {{ font-size:26px; font-weight:700; }}
  .header p  {{ font-size:13px; opacity:.8; margin-top:4px; }}
  .container {{ max-width:1100px; margin:0 auto; padding:24px 20px; }}
  .card {{ background:#fff; border-radius:10px; box-shadow:0 1px 6px rgba(0,0,0,.08);
           padding:24px; margin-bottom:24px; }}
  .card h2 {{ font-size:17px; font-weight:600; color:#1e3a5f;
              border-bottom:2px solid #e5e7eb; padding-bottom:10px; margin-bottom:18px; }}
  .stats-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:14px; }}
  .stat {{ background:#f0f4ff; border-radius:8px; padding:16px; text-align:center; }}
  .stat .val {{ font-size:32px; font-weight:700; color:#2563eb; }}
  .stat .lbl {{ font-size:12px; color:#6b7280; margin-top:4px; }}
  .chart-wrap {{ position:relative; height:280px; }}
  table.heatmap {{ width:100%; border-collapse:collapse; }}
  table.heatmap th {{ background:#1e3a5f; color:#fff; padding:8px;
                      font-size:12px; text-align:center; }}
  .legend {{ display:flex; gap:12px; font-size:12px; margin-top:10px; align-items:center; }}
  .legend-box {{ width:20px; height:14px; border-radius:3px; display:inline-block; }}
</style>
</head>
<body>

<div class="header">
  <h1>📊 Classroom Engagement Report</h1>
  <p>Sentio Mind &nbsp;|&nbsp; Generated: {stats['date']} &nbsp;|&nbsp; Video: {stats['video']}</p>
</div>

<div class="container">

  <!-- Summary -->
  <div class="card">
    <h2>Session Summary</h2>
    <div class="stats-grid">
      <div class="stat"><div class="val">{stats['overall_engagement_score']}%</div><div class="lbl">Overall Engagement</div></div>
      <div class="stat"><div class="val">{stats['session_duration_sec']:.1f}s</div><div class="lbl">Session Duration</div></div>
      <div class="stat"><div class="val">{len(windows)}</div><div class="lbl">Time Windows</div></div>
      <div class="stat"><div class="val">{stats['total_persons_detected']}</div><div class="lbl">Total Persons</div></div>
      <div class="stat"><div class="val">{stats['peak_window']['engagement_score']}%</div><div class="lbl">Peak Score (W{stats['peak_window']['window_id']})</div></div>
      <div class="stat"><div class="val">{stats['trough_window']['engagement_score']}%</div><div class="lbl">Trough Score (W{stats['trough_window']['window_id']})</div></div>
    </div>
  </div>

  <!-- Timeline Chart -->
  <div class="card">
    <h2>Engagement Timeline (every {WINDOW_SEC}s)</h2>
    <div class="chart-wrap">
      <canvas id="timelineChart"></canvas>
    </div>
  </div>

  <!-- Gaze Distribution Chart -->
  <div class="card">
    <h2>Gaze Distribution per Window</h2>
    <div class="chart-wrap">
      <canvas id="gazeChart"></canvas>
    </div>
  </div>

  <!-- Spatial Heatmap -->
  <div class="card">
    <h2>Spatial Zone Heatmap (4 rows × 6 columns)</h2>
    <p style="font-size:12px;color:#6b7280;margin-bottom:12px;">
      Average engagement score per classroom zone across the entire session.
    </p>
    <table class="heatmap">
      <thead>
        <tr>
          <th>↓ Row / Col →</th>
          <th>Col 1</th><th>Col 2</th><th>Col 3</th>
          <th>Col 4</th><th>Col 5</th><th>Col 6</th>
        </tr>
      </thead>
      <tbody>
        {heatmap_rows}
      </tbody>
    </table>
    <div class="legend">
      <span>Scale:</span>
      <span class="legend-box" style="background:#ef4444;"></span><span>0 (Low)</span>
      <span class="legend-box" style="background:#fff;border:1px solid #ccc;"></span><span>50 (Mid)</span>
      <span class="legend-box" style="background:#22c55e;"></span><span>100 (High)</span>
      <span class="legend-box" style="background:#fee2e2;border:3px solid #b91c1c;"></span><span>Teacher Zone</span>
    </div>
  </div>

  <!-- Worst 3 Windows -->
  <div class="card">
    <h2>⚠️ Worst 3 Windows (Lowest Engagement)</h2>
    <p style="font-size:12px;color:#6b7280;margin-bottom:16px;">
      Flagged for counsellor review — face evidence shown below.
    </p>
    {worst3_html}
  </div>

</div>

<script>
// Timeline chart
const tlCtx = document.getElementById('timelineChart').getContext('2d');
new Chart(tlCtx, {{
  type: 'line',
  data: {{
    labels: {json.dumps(labels)},
    datasets: [{{
      label: 'Group Engagement Score (%)',
      data: {json.dumps(scores)},
      borderColor: '#2563eb',
      backgroundColor: 'rgba(37,99,235,0.1)',
      tension: 0.4,
      fill: true,
      pointRadius: 4,
      pointBackgroundColor: '#2563eb',
    }}]
  }},
  options: {{
    responsive: true,
    maintainAspectRatio: false,
    scales: {{
      y: {{ min: 0, max: 100, title: {{ display: true, text: 'Score (%)' }} }},
      x: {{ title: {{ display: true, text: 'Time' }} }}
    }},
    plugins: {{ legend: {{ position: 'top' }} }}
  }}
}});

// Gaze stacked bar chart
const gzCtx = document.getElementById('gazeChart').getContext('2d');
new Chart(gzCtx, {{
  type: 'bar',
  data: {{
    labels: {gaze_labels},
    datasets: [
      {{ label:'Forward', data:{gaze_forward}, backgroundColor:'#22c55e' }},
      {{ label:'Down',    data:{gaze_down},    backgroundColor:'#f59e0b' }},
      {{ label:'Left',    data:{gaze_left},    backgroundColor:'#3b82f6' }},
      {{ label:'Right',   data:{gaze_right},   backgroundColor:'#a855f7' }},
    ]
  }},
  options: {{
    responsive: true,
    maintainAspectRatio: false,
    scales: {{ x: {{ stacked: true }}, y: {{ stacked: true }} }},
    plugins: {{ legend: {{ position: 'top' }} }}
  }}
}});
</script>
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")
    print(f"  HTML report written → {output_path}")


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    cap   = cv2.VideoCapture(str(VIDEO_PATH))
    fps   = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fw    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    dur   = total / fps

    frames_per_window = max(1, int(WINDOW_SEC * fps))
    windows     = []
    window_buf  = []
    w_start_sec = 0.0
    frame_idx   = 0
    _TRACKED_PERSONS = {}
    _NEXT_PERSON_ID = 1

    print(f"Processing {VIDEO_PATH}  |  {dur:.1f}s  |  {total} frames  |  window={WINDOW_SEC}s")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        ts = frame_idx / fps

        if frame_idx % SAMPLE_EVERY_N == 0:
            window_buf.append((frame_idx, ts, frame.copy()))

        if (frame_idx + 1) % frames_per_window == 0 or frame_idx == total - 1:
            result = process_window(window_buf, fw, fh)
            result.update({
                "window_id": len(windows) + 1,
                "start_sec": round(w_start_sec, 2),
                "end_sec":   round(ts, 2),
            })
            windows.append(result)
            window_buf  = []
            w_start_sec = ts + 1 / fps

        frame_idx += 1
    cap.release()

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

    teacher_candidates = {
        f"R{r+1}C{c+1}"
        for r in range(GRID_ROWS) for c in range(GRID_COLS)
    }
    teacher_zone = max(
        teacher_candidates,
        key=lambda z: (
            zone_detection_counts.get(z, 0),
            float(np.mean(zone_motion_variances.get(z, [0.0]))),
            float(np.mean(zone_scores.get(z, [0.0])))
        )
    ) if teacher_candidates else None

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

    with open(OUTPUT_JSON, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"  JSON written → {OUTPUT_JSON}")

    generate_engagement_report(windows, stats, REPORT_HTML_OUT)

    print()
    print("=" * 50)
    print(f"  Overall engagement:  {stats['overall_engagement_score']}%")
    print(f"  Peak:    window {peak['window_id']}  @ {peak['start_sec']:.0f}s  =  {peak['engagement_score']}%")
    print(f"  Trough:  window {trough['window_id']}  @ {trough['start_sec']:.0f}s  =  {trough['engagement_score']}%")
    print(f"  Teacher Zone: {teacher_zone}")
    print(f"  Report → {REPORT_HTML_OUT}")
    print(f"  JSON   → {OUTPUT_JSON}")
    print("=" * 50)
