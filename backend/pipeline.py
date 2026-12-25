"""
Breast mass quadrant / clock-position pipeline.

Adapted for use as a backend service: no print()/plt.show(), everything
returns structured data or in-memory PNG bytes instead.

Two-phase API:
  1. detect_phase()  — CLAHE, anatomy detection, nipple localisation.
                       Returns intermediate data + preview images.
  2. analyze_phase() — Accepts (possibly corrected) nipple positions,
                       runs mass detection, clock position, MULD.
"""
import base64
import io
import math
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import torch
from ultralytics import YOLO, SAM

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANTI_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")

BREAST_YOLO_WEIGHTS = os.path.join(ANTI_DIR, "breast_detection_best1_v3.pt")
CHESTWALL_YOLO_WEIGHTS = os.path.join(ANTI_DIR, "chestwall_only_best.pt")
MASS_YOLO_WEIGHTS = os.path.join(ANTI_DIR, "yolo11_n (1).pt")
MASS_YOLO_S_WEIGHTS = os.path.join(ANTI_DIR, "yolo11_s (7).pt")
SAM_WEIGHTS = os.path.join(ANTI_DIR, "mobile_sam.pt")

MASS_IMGSZ = 1920
MASS_S_IMGSZ = 640
MASS_CONF_THRESHOLD = 0.25
MASS_IOU_MERGE_THRESHOLD = 0.3
MASS_MIN_BOX_SIDE_PX = 50

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

breast_model = None
chestwall_model = None
mass_model = None
mass_model_s = None
sam_model = None


def load_models():
    """Load all models once. Call at server startup, not per-request."""
    global breast_model, chestwall_model, mass_model, mass_model_s, sam_model
    if breast_model is not None:
        return

    breast_model = YOLO(BREAST_YOLO_WEIGHTS)
    chestwall_model = YOLO(CHESTWALL_YOLO_WEIGHTS)
    mass_model = YOLO(MASS_YOLO_WEIGHTS)
    mass_model_s = YOLO(MASS_YOLO_S_WEIGHTS)
    sam_model = SAM(SAM_WEIGHTS)


# ---------------------------------------------------------------------------
# Step 1 -- Preprocessing
# ---------------------------------------------------------------------------
def clahe_bgr(image_path, clip_limit=6.0, tile=(8, 8)):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile)
    enhanced = clahe.apply(img)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)


# ---------------------------------------------------------------------------
# Step 2 -- Chest wall line, breast outline, nipple position
# ---------------------------------------------------------------------------
def detect_chestwall(image_path, retry_imgsz=1920):
    """Runs chestwall_model; retries at higher imgsz if nothing found."""
    result = chestwall_model(image_path, verbose=False)[0]
    if result.boxes is not None and len(result.boxes) > 0:
        return result
    return chestwall_model(image_path, imgsz=retry_imgsz, verbose=False)[0]


def get_chest_wall_polyline(chestwall_result, breast_result, min_points=15):
    chest_wall_id = None
    for cid, cname in chestwall_result.names.items():
        if cname == "chest_wall":
            chest_wall_id = cid

    breast_id = None
    for cid, cname in breast_result.names.items():
        if cname == "breast":
            breast_id = cid

    if chest_wall_id is None or breast_id is None:
        return None, None

    if chestwall_result.masks is None or chestwall_result.boxes is None:
        return None, None

    all_breast_boxes = []
    if breast_result.boxes is not None:
        all_breast_boxes = [breast_result.boxes.xyxy[i].tolist()
                             for i, c in enumerate(breast_result.boxes.cls.tolist()) if int(c) == breast_id]
    
    breast_boxes = []
    if all_breast_boxes:
        areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in all_breast_boxes]
        max_area = max(areas)
        breast_boxes = [b for b, a in zip(all_breast_boxes, areas) if a >= 0.15 * max_area]

    chest_centers = [(chestwall_result.boxes.xyxy[i][0].item() + chestwall_result.boxes.xyxy[i][2].item()) / 2
                      for i, c in enumerate(chestwall_result.boxes.cls.tolist()) if int(c) == chest_wall_id]
    
    facing_edge = "max"
    if breast_boxes and chest_centers:
        breast_center = (min(b[0] for b in breast_boxes) + max(b[2] for b in breast_boxes)) / 2
        chest_center = float(np.mean(chest_centers))
        facing_edge = "max" if chest_center < breast_center else "min"

    chest_wall_mask = None
    for i, cls in enumerate(chestwall_result.boxes.cls.tolist()):
        if int(cls) == chest_wall_id:
            mask_data = chestwall_result.masks.data[i].cpu().numpy()
            orig_shape = chestwall_result.orig_img.shape[:2]
            resized = cv2.resize(mask_data, (orig_shape[1], orig_shape[0]), interpolation=cv2.INTER_NEAREST)
            chest_wall_mask = resized if chest_wall_mask is None else np.maximum(chest_wall_mask, resized)

    if chest_wall_mask is None:
        return None, None

    y_coords, x_coords = [], []
    h, w = chest_wall_mask.shape
    for y in range(h):
        row = chest_wall_mask[y, :]
        x_indices = np.where(row > 0)[0]
        if len(x_indices) > 0:
            edge_x = x_indices[-1] if facing_edge == "max" else x_indices[0]
            if edge_x > 5 and edge_x < w - 5:
                y_coords.append(y)
                x_coords.append(edge_x)

    y_coords = np.array(y_coords)
    x_coords = np.array(x_coords)

    if len(x_coords) < min_points:
        return None, None
        
    return y_coords, x_coords


def get_chest_wall_regression_line(chestwall_result, breast_result, min_points=15):
    y_coords, x_coords = get_chest_wall_polyline(chestwall_result, breast_result, min_points)
    if y_coords is None:
        return None, None

    m, b = np.polyfit(y_coords, x_coords, 1)
    return m, b


def get_breast_polygon(breast_result, min_area_frac=0.15):
    breast_class_id = None
    for cls_id, cls_name in breast_result.names.items():
        if cls_name == "breast":
            breast_class_id = cls_id
            break

    if breast_class_id is None or breast_result.masks is None:
        return None

    h, w = breast_result.orig_img.shape[:2]
    candidates = []
    for i, cls in enumerate(breast_result.boxes.cls.tolist()):
        if int(cls) == breast_class_id:
            mask_data = breast_result.masks.data[i].cpu().numpy()
            resized = cv2.resize(mask_data, (w, h), interpolation=cv2.INTER_NEAREST)
            candidates.append(resized)

    if not candidates:
        return None

    areas = [float((c > 0).sum()) for c in candidates]
    max_area = max(areas)

    merged = np.zeros((h, w), dtype=np.float32)
    for c, a in zip(candidates, areas):
        if a >= min_area_frac * max_area:
            merged = np.maximum(merged, c)

    merged_uint8 = (merged > 0).astype(np.uint8)
    contours, _ = cv2.findContours(merged_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest_contour = max(contours, key=cv2.contourArea)
    polygon = largest_contour.reshape(-1, 2).astype(np.float32)
    return np.vstack([polygon, polygon[0]])


def get_nipple_position(breast_poly, cw_m, cw_b):
    if breast_poly is None or cw_m is None or cw_b is None:
        return None

    max_dist = -1
    nipple_pos = None

    for point in breast_poly:
        x, y = point[0], point[1]
        dist = abs(x - (cw_m * y) - cw_b) / math.sqrt((cw_m ** 2) + 1)
        if dist > max_dist:
            max_dist = dist
            nipple_pos = (x, y)

    return nipple_pos


# ---------------------------------------------------------------------------
# Step 3 -- Quadrant division lines
# ---------------------------------------------------------------------------
def draw_mlo_quadrant_line(img, cw_m, cw_b, nipple_pos):
    if cw_m is None or nipple_pos is None:
        return None, None

    x_n, y_n = nipple_pos

    x_origin = ((cw_m ** 2) * x_n + cw_m * y_n + cw_b) / (1 + cw_m ** 2)
    y_origin = -cw_m * x_origin + (cw_m * x_n) + y_n
    origin = (x_origin, y_origin)

    h, w = img.shape[:2]
    line_x = np.array([0, w])
    line_y = -cw_m * line_x + (cw_m * x_n) + y_n

    return (line_x, line_y), origin


def draw_cc_quadrant_line(img, nipple_pos):
    if nipple_pos is None:
        return None

    x_n, y_n = nipple_pos
    h, w = img.shape[:2]

    line_x = np.array([0, w])
    line_y = np.array([y_n, y_n])

    return (line_x, line_y)


# ---------------------------------------------------------------------------
# Step 4 -- Mass detection + contour segmentation
# ---------------------------------------------------------------------------
def _iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def get_mass_candidates(image_path, conf_threshold=MASS_CONF_THRESHOLD,
                         iou_merge_threshold=MASS_IOU_MERGE_THRESHOLD,
                         min_box_side=MASS_MIN_BOX_SIDE_PX):
    passes = [
        ("pass-1", mass_model, image_path, MASS_IMGSZ),
        ("pass-2", mass_model, clahe_bgr(image_path), MASS_IMGSZ),
        ("pass-3", mass_model_s, image_path, MASS_S_IMGSZ),
        ("pass-4", mass_model_s, clahe_bgr(image_path), MASS_S_IMGSZ),
    ]

    raw_dets = []
    for source, model, img, imgsz in passes:
        res = model(img, imgsz=imgsz, conf=conf_threshold, verbose=False)[0]
        if res.boxes is None:
            continue
        for box, conf, cls in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.tolist()):
            x1, y1, x2, y2 = box
            if min(x2 - x1, y2 - y1) < min_box_side:
                continue
            raw_dets.append({"box": box, "conf": conf, "cls_name": res.names[int(cls)], "sources": {source}})

    raw_dets.sort(key=lambda d: d["conf"], reverse=True)
    merged, used = [], [False] * len(raw_dets)
    for i, d in enumerate(raw_dets):
        if used[i]:
            continue
        cluster = {"box": d["box"], "conf": d["conf"], "cls_name": d["cls_name"], "sources": set(d["sources"])}
        used[i] = True
        for j in range(i + 1, len(raw_dets)):
            if used[j]:
                continue
            if _iou(d["box"], raw_dets[j]["box"]) >= iou_merge_threshold:
                cluster["sources"] |= raw_dets[j]["sources"]
                used[j] = True
        merged.append(cluster)

    _CLASS_PRIORITY = {"BIRADS45": 0, "BIRADS12": 1}
    merged.sort(key=lambda d: (_CLASS_PRIORITY.get(d["cls_name"], 1), -d["conf"]))
    return merged


def refine_candidates_with_contour(image_path, candidates):
    """Segments every candidate box using contour refinement."""
    if not candidates:
        return candidates
    boxes = [c["box"] for c in candidates]
    result = sam_model(image_path, bboxes=boxes, verbose=False)[0]
    if result.masks is None or len(result.masks.data) == 0:
        for c in candidates:
            c["mask"] = None
        return candidates
    for c, m in zip(candidates, result.masks.data):
        c["mask"] = m.cpu().numpy().astype(np.uint8)
    return candidates


# ---------------------------------------------------------------------------
# Step 5 -- Clock position + MULD correction + retroareolar
# ---------------------------------------------------------------------------
def get_clock_position(tumor_mask, origin, nipple, m):
    if tumor_mask is None or origin is None or nipple is None:
        return None, None, None, None

    M = cv2.moments(tumor_mask.astype(np.uint8))
    if M["m00"] == 0:
        return None, None, None, None
    tx = int(M["m10"] / M["m00"])
    ty = int(M["m01"] / M["m00"])

    u = np.array([-m, -1.0])
    u_norm = u / np.linalg.norm(u)

    w = np.array([nipple[0] - origin[0], nipple[1] - origin[1]])
    w_norm = w / np.linalg.norm(w)

    v = np.array([tx - origin[0], ty - origin[1]])

    y_local = np.dot(v, u_norm)
    x_local = np.dot(v, w_norm)

    angle_rad = math.atan2(x_local, y_local)
    angle_deg = math.degrees(angle_rad)
    if angle_deg < 0:
        angle_deg += 360

    clock_exact = angle_deg / 30.0
    if clock_exact == 0:
        clock_exact = 12.0

    return (tx, ty), clock_exact, u_norm, w_norm


def mirror_hour(hour, is_left):
    if is_left is None or is_left:
        return hour
    mirrored = (12.0 - hour) % 12.0
    return 12.0 if mirrored == 0 else mirrored


def is_retroareolar(mirrored_clock_exact, tolerance=0.4):
    def circular_distance(a, b):
        d = abs(a - b) % 12
        return min(d, 12 - d)
    return circular_distance(mirrored_clock_exact, 3) <= tolerance or \
           circular_distance(mirrored_clock_exact, 9) <= tolerance


def draw_clock_face(ax, origin, u_norm, w_norm, radius=250, mirror=False):
    for i in range(1, 7):
        angle_rad = math.radians(i * 30)
        y_local = math.cos(angle_rad)
        x_local = math.sin(angle_rad)
        v_img = y_local * u_norm + x_local * w_norm
        end_x = origin[0] + radius * v_img[0]
        end_y = origin[1] + radius * v_img[1]
        label_hour = (12 - i) if mirror else i
        if label_hour == 0:
            label_hour = 12
        ax.plot([origin[0], end_x], [origin[1], end_y], color="white", linestyle="--", alpha=0.6)
        ax.text(end_x, end_y, f"{label_hour}:00", color="white", fontsize=12, weight="bold", ha="center", va="center",
                bbox=dict(facecolor="black", alpha=0.5, pad=1), clip_on=True)

    end_x_12 = origin[0] + radius * u_norm[0]
    end_y_12 = origin[1] + radius * u_norm[1]
    ax.plot([origin[0], end_x_12], [origin[1], end_y_12], color="white", linestyle="--", alpha=0.6)
    ax.text(end_x_12, end_y_12, "12:00", color="white", fontsize=12, weight="bold", ha="center", va="center",
            bbox=dict(facecolor="black", alpha=0.5, pad=1), clip_on=True)


def apply_muld(raw_hour, is_left_breast, is_medial, is_lateral):
    if not is_medial and not is_lateral:
        return raw_hour, "No CC tumor detected. No MULD applied."

    def circular_distance(a, b):
        d = abs(a - b) % 12
        return min(d, 12 - d)

    def shift_one_hour_toward(hour, target):
        candidates = []
        for delta in (1, -1):
            h2 = hour + delta
            if h2 <= 0:
                h2 = 12
            if h2 > 12:
                h2 = 1
            candidates.append(h2)
        return min(candidates, key=lambda h2: circular_distance(h2, target))

    if is_medial:
        adjusted_hour = shift_one_hour_toward(raw_hour, 12)
        muld_reason = "CC View is Inner (Medial). MULD shift: UP, toward 12 o'clock."
    else:
        adjusted_hour = shift_one_hour_toward(raw_hour, 6)
        muld_reason = "CC View is Outer (Lateral). MULD shift: DOWN, toward 6 o'clock."

    return adjusted_hour, muld_reason


def get_combined_quadrant(final_hour, is_left):
    """Derive anatomical quadrant (UOQ/UIQ/LOQ/LIQ) from final clock position and breast side.

    Standard breast quadrant mapping:
      RIGHT breast: UOQ=12-3, LOQ=3-6, LIQ=6-9, UIQ=9-12
      LEFT  breast: UIQ=12-3, LIQ=3-6, LOQ=6-9, UOQ=9-12
    """
    if final_hour is None:
        return None, None

    # Normalize to [1..12]
    h = final_hour % 12
    if h == 0:
        h = 12

    if is_left is None or is_left:
        # LEFT breast
        if 9 <= h <= 12:
            quadrant = "UOQ"
            full_name = "Upper Outer Quadrant"
        elif 6 <= h < 9:
            quadrant = "LOQ"
            full_name = "Lower Outer Quadrant"
        elif 3 <= h < 6:
            quadrant = "LIQ"
            full_name = "Lower Inner Quadrant"
        else:  # 1, 2, or 3
            quadrant = "UIQ"
            full_name = "Upper Inner Quadrant"
    else:
        # RIGHT breast
        if 12 <= h or h <= 3:
            quadrant = "UOQ"
            full_name = "Upper Outer Quadrant"
        elif 3 < h <= 6:
            quadrant = "LOQ"
            full_name = "Lower Outer Quadrant"
        elif 6 < h <= 9:
            quadrant = "LIQ"
            full_name = "Lower Inner Quadrant"
        else:  # 9 < h < 12
            quadrant = "UIQ"
            full_name = "Upper Inner Quadrant"

    return quadrant, full_name


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
def _fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def _image_to_base64(image_path):
    """Read an image file and return a CLAHE-enhanced base64 PNG for preview."""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    clahe = cv2.createCLAHE(clipLimit=6.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(img)
    _, buf = cv2.imencode(".png", enhanced)
    return base64.b64encode(buf).decode("ascii")


def detect_anatomy_phase(cc_path, mlo_path):
    """Runs anatomy detection and extracts chest wall polyline for MLO."""
    load_models()

    mlo_breast_result = breast_model(mlo_path, verbose=False)[0]
    cc_breast_result = breast_model(cc_path, verbose=False)[0]

    mlo_chestwall_result = detect_chestwall(mlo_path)

    # Get polyline points for MLO to send to frontend
    mlo_y_coords, mlo_x_coords = get_chest_wall_polyline(mlo_chestwall_result, mlo_breast_result)
    
    mlo_cw_polygon = None
    if mlo_y_coords is not None and len(mlo_y_coords) > 0:
        # Downsample to ~30 points for easier editing in UI
        step = max(1, len(mlo_y_coords) // 30)
        mlo_cw_polygon = [
            {"x": float(x), "y": float(y)} 
            for x, y in zip(mlo_x_coords[::step], mlo_y_coords[::step])
        ]
        # Always include the last point
        if (mlo_x_coords[-1], mlo_y_coords[-1]) != (mlo_x_coords[::step][-1], mlo_y_coords[::step][-1]):
            mlo_cw_polygon.append({"x": float(mlo_x_coords[-1]), "y": float(mlo_y_coords[-1])})

    mlo_h, mlo_w = mlo_breast_result.orig_img.shape[:2]
    cc_h, cc_w = cc_breast_result.orig_img.shape[:2]

    # Generate preview images (CLAHE-enhanced) as base64
    mlo_preview = _image_to_base64(mlo_path)
    cc_preview = _image_to_base64(cc_path)

    return {
        "mlo_cw_polygon": mlo_cw_polygon,
        "mlo_image_size": {"width": mlo_w, "height": mlo_h},
        "cc_image_size": {"width": cc_w, "height": cc_h},
        "mlo_preview": mlo_preview,
        "cc_preview": cc_preview,
    }


# ---------------------------------------------------------------------------
# Phase 2 -- Nipple localisation
# ---------------------------------------------------------------------------
def detect_nipple_phase(cc_path, mlo_path, mlo_cw_polyline=None):
    """Calculates the nipple position given the chest wall polyline.
    If the user manually provided a polyline, we run regression on it."""
    load_models()

    mlo_breast_result = breast_model(mlo_path, verbose=False)[0]
    cc_breast_result = breast_model(cc_path, verbose=False)[0]

    mlo_breast_poly = get_breast_polygon(mlo_breast_result)
    cc_breast_poly = get_breast_polygon(cc_breast_result)

    # Compute MLO m, b
    mlo_m, mlo_b = None, None
    if mlo_cw_polyline and len(mlo_cw_polyline) > 1:
        # Run regression on the user's polyline
        x_coords = np.array([pt["x"] for pt in mlo_cw_polyline])
        y_coords = np.array([pt["y"] for pt in mlo_cw_polyline])
        if len(np.unique(y_coords)) > 1:
            mlo_m, mlo_b = np.polyfit(y_coords, x_coords, 1)
    else:
        # Fallback to auto-detection
        mlo_chestwall_result = detect_chestwall(mlo_path)
        mlo_m, mlo_b = get_chest_wall_regression_line(mlo_chestwall_result, mlo_breast_result)

    # CC chest wall is just min/max x
    cc_m, cc_b = None, None
    cc_w = cc_breast_result.orig_img.shape[1]
    if cc_breast_poly is not None:
        min_x = np.min(cc_breast_poly[:, 0])
        max_x = np.max(cc_breast_poly[:, 0])
        cc_b = float(min_x if min_x < (cc_w - max_x) else max_x)
        cc_m = 0.0

    mlo_nipple = get_nipple_position(mlo_breast_poly, mlo_m, mlo_b)
    cc_nipple = get_nipple_position(cc_breast_poly, cc_m, cc_b)

    return {
        "mlo_nipple": {"x": float(mlo_nipple[0]), "y": float(mlo_nipple[1])} if mlo_nipple else None,
        "cc_nipple": {"x": float(cc_nipple[0]), "y": float(cc_nipple[1])} if cc_nipple else None,
        "_mlo_m": mlo_m,
        "_mlo_b": mlo_b,
        "_cc_m": cc_m,
        "_cc_b": cc_b,
    }


# ---------------------------------------------------------------------------
# Phase 3 -- Full analysis
# ---------------------------------------------------------------------------
MASS_COLORS = ["red", "lime", "yellow", "cyan", "magenta"]


def analyze_phase(cc_path, mlo_path, mlo_m, mlo_b, cc_m, cc_b, mlo_nipple, cc_nipple):
    """Runs the full pipeline. Accepts nipple positions and chest wall parameters
    from the previous phases."""
    load_models()

    mlo_breast_result = breast_model(mlo_path, verbose=False)[0]
    cc_breast_result = breast_model(cc_path, verbose=False)[0]

    original_mlo_rgb = cv2.cvtColor(mlo_breast_result.orig_img, cv2.COLOR_BGR2RGB)
    original_cc_rgb = cv2.cvtColor(cc_breast_result.orig_img, cv2.COLOR_BGR2RGB)
    mlo_h, mlo_w = original_mlo_rgb.shape[:2]
    cc_h, cc_w = original_cc_rgb.shape[:2]

    # Use parameters passed in from the session/overrides
    if mlo_nipple:
        mlo_nipple = (float(mlo_nipple["x"]), float(mlo_nipple["y"]))
    if cc_nipple:
        cc_nipple = (float(cc_nipple["x"]), float(cc_nipple["y"]))

    mlo_quad_line, mlo_origin = draw_mlo_quadrant_line(original_mlo_rgb, mlo_m, mlo_b, mlo_nipple)
    cc_quad_line = draw_cc_quadrant_line(original_cc_rgb, cc_nipple)

    is_left = bool(mlo_nipple[0] > mlo_origin[0]) if (mlo_nipple is not None and mlo_origin is not None) else None
    side_str = "Left" if is_left else "Right" if is_left is not None else "Unknown"

    # Mass detection + contour segmentation
    mlo_candidates = get_mass_candidates(mlo_path)
    mlo_candidates = refine_candidates_with_contour(mlo_path, mlo_candidates)
    cc_candidates = get_mass_candidates(cc_path)
    cc_candidates = refine_candidates_with_contour(cc_path, cc_candidates)

    # Auto-select top-1 candidate for each view (or empty if none)
    mlo_selected = [mlo_candidates[0]] if mlo_candidates else []
    cc_selected = [cc_candidates[0]] if cc_candidates else []

    is_negative = len(mlo_selected) == 0 and len(cc_selected) == 0

    # CC medial/lateral determination
    is_medial, is_lateral = False, False
    cc_quad_str = "No CC finding"
    for c in cc_selected:
        if c.get("mask") is not None:
            M_cc = cv2.moments(c["mask"].astype(np.uint8))
            if M_cc["m00"] > 0 and cc_nipple is not None:
                cc_tx = int(M_cc["m10"] / M_cc["m00"])
                cc_ty = int(M_cc["m01"] / M_cc["m00"])
                cc_theta = math.atan2(cc_ty - cc_nipple[1], cc_tx - cc_nipple[0])
                if cc_theta > 0:
                    is_medial = True
                else:
                    is_lateral = True

    if is_medial and is_lateral:
        cc_quad_str = "Mixed Medial/Lateral"
    elif is_medial:
        cc_quad_str = "Inner (Medial)"
    elif is_lateral:
        cc_quad_str = "Outer (Lateral)"

    # MLO: clock position per mass, mirrored, MULD / retroareolar
    mass_reports = []
    for mi, msel in enumerate(mlo_selected):
        if msel.get("mask") is None:
            continue
        tumor_center, clock_pos, u_norm, w_norm = get_clock_position(msel["mask"], mlo_origin, mlo_nipple, mlo_m)
        if clock_pos is None:
            continue
        mirrored = mirror_hour(clock_pos, is_left)
        raw_hour = int(mirrored)
        if raw_hour == 0:
            raw_hour = 12
        raw_next = 1 if raw_hour == 12 else raw_hour + 1
        retro = is_retroareolar(mirrored)
        if retro:
            final_hour = raw_hour
            muld_reason = "Mass is retroareolar (directly behind the nipple) -- MULD not applied."
        else:
            final_hour, muld_reason = apply_muld(raw_hour, is_left, is_medial, is_lateral)
        final_next = 1 if final_hour == 12 else final_hour + 1
        mass_reports.append(dict(
            index=mi, conf=msel["conf"], cls=msel["cls_name"], mask=msel["mask"],
            center=tumor_center, u_norm=u_norm, w_norm=w_norm,
            raw_hour=raw_hour, raw_next=raw_next, final_hour=final_hour, final_next=final_next,
            retro=retro, muld_reason=muld_reason, num_sources=len(msel.get("sources", set())),
        ))

    # Build result
    result = {
        "breast_side": side_str,
        "cc_quad_str": cc_quad_str,
        "mlo_chest_wall_detected": mlo_m is not None,
        "cc_chest_wall_detected": cc_m is not None,
        "mlo_tumor_detected": len(mlo_selected) > 0 and mlo_selected[0].get("mask") is not None,
        "cc_tumor_detected": len(cc_selected) > 0 and cc_selected[0].get("mask") is not None,
        "mlo_mass_conf": mlo_selected[0]["conf"] if mlo_selected else None,
        "cc_mass_conf": cc_selected[0]["conf"] if cc_selected else None,
        "mlo_mass_class": mlo_selected[0]["cls_name"] if mlo_selected else None,
        "cc_mass_class": cc_selected[0]["cls_name"] if cc_selected else None,
        "mlo_num_confirming_passes": len(mlo_selected[0].get("sources", set())) if mlo_selected else 0,
        "cc_num_confirming_passes": len(cc_selected[0].get("sources", set())) if cc_selected else 0,
        "mlo_image_size": {"width": mlo_w, "height": mlo_h},
        "cc_image_size": {"width": cc_w, "height": cc_h},
        "is_negative": is_negative,
        "status": None,
        "clock_str": None,
        "raw_spanning": None,
        "muld_reason": None,
        "final_spanning": None,
        "retroareolar": False,
        "combined_quadrant": None,
        "combined_quadrant_full": None,
    }

    if mass_reports:
        r = mass_reports[0]
        raw_str = f"Mass is present between {r['raw_hour']} and {r['raw_next']} o'clock"
        final_str = f"Mass is present between {r['final_hour']} and {r['final_next']} o'clock"
        result.update(
            status="ok",
            clock_str=f"{r['final_hour']}:{0:02d}" if True else "",
            raw_spanning=raw_str + ("  [RETROAREOLAR]" if r["retro"] else ""),
            muld_reason=r["muld_reason"],
            final_spanning=final_str + ("  [RETROAREOLAR]" if r["retro"] else ""),
            retroareolar=r["retro"],
        )
        quad_abbr, quad_full = get_combined_quadrant(r["final_hour"], is_left)
        result["combined_quadrant"] = quad_abbr
        result["combined_quadrant_full"] = quad_full
    elif is_negative:
        result["status"] = "no_mass"
    elif mlo_m is None:
        result["status"] = "no_chest_wall_mlo"
    else:
        result["status"] = "no_tumor_mlo"

    # --- Visualization 1: quadrant overlay (CC + MLO side by side) ---
    red_cmap_list = [ListedColormap([c]) for c in MASS_COLORS]
    fig, axes = plt.subplots(1, 2, figsize=(18, 11))

    axes[0].imshow(original_mlo_rgb)
    for r in mass_reports:
        cmap = red_cmap_list[r["index"] % len(red_cmap_list)]
        axes[0].imshow(np.ma.masked_where(r["mask"] == 0, r["mask"]), cmap=cmap, alpha=0.55)
    if mlo_m is not None:
        y_cw = np.array([0, mlo_h])
        x_cw = mlo_m * y_cw + mlo_b
        axes[0].plot(x_cw, y_cw, color="deepskyblue", linewidth=2.5)
    if mlo_nipple is not None:
        axes[0].scatter(mlo_nipple[0], mlo_nipple[1], color="white", edgecolor="black", s=140, zorder=5)
    if mlo_quad_line is not None:
        axes[0].plot(mlo_quad_line[0], mlo_quad_line[1], color="gold", linewidth=2.5, linestyle="--")
    axes[0].set_ylim(mlo_h, 0)
    axes[0].set_xlim(0, mlo_w)
    axes[0].set_title("MLO", fontsize=16, weight="bold")
    axes[0].axis("off")

    axes[1].imshow(original_cc_rgb)
    for i, c in enumerate(cc_selected):
        if c.get("mask") is not None:
            cmap = red_cmap_list[i % len(red_cmap_list)]
            axes[1].imshow(np.ma.masked_where(c["mask"] == 0, c["mask"]), cmap=cmap, alpha=0.55)
    if cc_nipple is not None:
        axes[1].scatter(cc_nipple[0], cc_nipple[1], color="white", edgecolor="black", s=140, zorder=5)
    if cc_quad_line is not None:
        axes[1].plot(cc_quad_line[0], cc_quad_line[1], color="gold", linewidth=2.5, linestyle="--")
    axes[1].set_ylim(cc_h, 0)
    axes[1].set_xlim(0, cc_w)
    axes[1].set_title("CC", fontsize=16, weight="bold")
    axes[1].axis("off")

    finding_str = "No suspicious mass identified" if is_negative else \
        "  |  ".join(f"{r['final_hour']}-{r['final_next']} o'clock" + (" (retroareolar)" if r["retro"] else "")
                      for r in mass_reports)
    fig.suptitle(f"{side_str} Breast  —  {finding_str}", fontsize=18, weight="bold", y=0.98)
    plt.tight_layout()
    result["quadrant_image"] = _fig_to_base64(fig)

    # --- Visualization 2: clock face ---
    result["clock_image"] = None
    if mlo_origin is not None and mlo_m is not None and mass_reports:
        fig2, ax = plt.subplots(1, 1, figsize=(9, 9))
        ax.imshow(original_mlo_rgb)
        for r in mass_reports:
            color = MASS_COLORS[r["index"] % len(MASS_COLORS)]
            ax.imshow(np.ma.masked_where(r["mask"] == 0, r["mask"]), cmap=ListedColormap([color]), alpha=0.55)
            ax.scatter(*r["center"], color="white", edgecolor="black", s=130, marker="*", zorder=6)
            ax.plot([mlo_origin[0], r["center"][0]], [mlo_origin[1], r["center"][1]], color=color, linewidth=2)
        ref = mass_reports[0]
        draw_clock_face(ax, mlo_origin, ref["u_norm"], ref["w_norm"], radius=mlo_w // 2 + 50,
                         mirror=(is_left is not None and not is_left))
        ax.set_ylim(mlo_h, 0)
        ax.set_xlim(0, mlo_w)
        ax.set_title("Clock Position", fontsize=16, weight="bold")
        ax.axis("off")
        plt.tight_layout()
        result["clock_image"] = _fig_to_base64(fig2)

    return result
