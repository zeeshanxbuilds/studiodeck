"""Face engine: detection, alignment, embedding and quality scoring.

Pipeline per photo (all on CPU via ONNX Runtime, no TensorFlow):
1. Decode with Pillow (EXIF rotation applied; big JPEGs decoded at reduced size).
2. Detect with YuNet on a 640px copy, plus overlapping tiles for large photos so
   small faces in group shots are found.
3. Refine each face by re-running YuNet on a full-resolution crop around it, which
   gives precise 5-point landmarks and drops false detections.
4. Align with a 5-point similarity transform to the standard 112x112 ArcFace
   template (what ArcFace was trained on), instead of DeepFace's eye-only rotation.
5. Embed with ArcFace, averaging the face and its mirror image (flip TTA).
6. Score quality (size, sharpness, head pose, detector score) and mark which faces
   are the photo's subjects versus background people.

No UI code lives here. Functions are blocking; call them from worker threads.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("DEEPFACE_BACKEND_ENGINE", "onnx")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MODEL_NAME = "ArcFace"
DETECTOR_NAME = "yunet"
# Bump when anything changes the embedding values, so old databases are detected.
PIPELINE_VERSION = "arcface-5pt-flip-v2"

ANALYSIS_MAX_SIDE = 3000  # decode large photos down to about this size
DETECT_SIZE = 640  # YuNet graph input size
DETECT_THRESHOLD = 0.60
REFINE_CROP = 320  # refine crop is resized to about this side

# Quality gates. eye_dist is measured in pixels of the decoded photo.
MIN_EYE_DIST = 14  # smaller faces are ignored entirely
RECOGNIZABLE = dict(eye_dist=20, yaw=0.50, det=0.65, sharp=0.6)
CORE = dict(eye_dist=28, yaw=0.38, det=0.80, sharp=1.0)

# Subject (vs. background person) rules.
SUBJECT_SIZE_RATIO = 0.55  # face box size vs. the largest face in the photo
SUBJECT_SHARP_RATIO = 0.35  # sharpness vs. the sharpest face (background is often blurred)
SUBJECT_MIN_FRACTION = 0.045  # face box side vs. the photo's shorter side

ARCFACE_TEMPLATE = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)

_lock = threading.Lock()
_models: dict[str, object] = {}


class ImageLoadError(Exception):
    """The file could not be opened or decoded as an image."""


@dataclass
class Face:
    embedding: np.ndarray  # L2-normalized float32
    box: tuple[int, int, int, int]  # x, y, w, h in decoded-photo pixels
    landmarks: np.ndarray  # (5, 2): eye, eye, nose, mouth, mouth (left-to-right in image)
    det_score: float
    eye_dist: float
    yaw: float  # 0 = frontal, ~0.5+ = near profile
    sharpness: float
    recognizable: bool = False  # good enough to match against people
    core: bool = False  # good enough to start a new person / be a reference print
    subject: bool = False  # a main subject of the photo (not a background person)

    @property
    def side(self) -> int:
        return min(self.box[2], self.box[3])

    @property
    def facial_area(self) -> dict:
        x, y, w, h = self.box
        return {"x": x, "y": y, "w": w, "h": h}

    @property
    def quality(self) -> float:
        """Rough 0..1 score used for display and for ranking references."""
        size = min(1.0, self.eye_dist / 60.0)
        pose = max(0.0, 1.0 - self.yaw / 0.6)
        sharp = min(1.0, self.sharpness / 4.0)
        return round(0.35 * size + 0.3 * pose + 0.2 * sharp + 0.15 * self.det_score, 3)


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
def _model(task: str, name: str):
    key = f"{task}/{name}"
    if key not in _models:
        from deepface.modules import modeling

        _models[key] = modeling.build_model(task=task, model_name=name)
    return _models[key]


def warm_up() -> None:
    """Load (and on first use download) the detector and recognition models."""
    with _lock:
        _model("face_detector", DETECTOR_NAME)
        _model("facial_recognition", MODEL_NAME)


# --------------------------------------------------------------------------
# Image loading
# --------------------------------------------------------------------------
def load_image(path: Path, max_side: int | None = None) -> Image.Image:
    """Open an image as RGB with EXIF orientation applied.

    With ``max_side``, large JPEGs are decoded at reduced resolution (fast DCT
    scaling) and the result is downscaled to at most ``max_side``.
    """
    try:
        with Image.open(path) as im:
            if max_side and im.format == "JPEG":
                w, h = im.size
                if max(w, h) > max_side * 2:
                    scale = max_side / max(w, h)
                    im.draft("RGB", (int(w * scale), int(h * scale)))
            im = ImageOps.exif_transpose(im)
            im = im.convert("RGB")
            if max_side and max(im.size) > max_side:
                im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            return im
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as e:
        raise ImageLoadError(str(e) or type(e).__name__) from e


# --------------------------------------------------------------------------
# Detection
# --------------------------------------------------------------------------
def _yunet(bgr_small: np.ndarray) -> np.ndarray:
    """Run YuNet on an image whose sides are <= 640. Returns (n, 15) rows."""
    detector = _model("face_detector", DETECTOR_NAME)
    return detector.forward(np.ascontiguousarray(bgr_small), DETECT_THRESHOLD)


def _to_full(r: np.ndarray, scale: float, x0: int, y0: int) -> np.ndarray:
    """Map a YuNet row from a scaled crop back to full-image coordinates.

    Row layout: x, y, w, h, then 5 landmark (x, y) pairs, then score.
    """
    r = r.astype(np.float32).copy()
    r[:14] /= scale
    r[0] += x0
    r[1] += y0
    r[4:14:2] += x0
    r[5:14:2] += y0
    return r


def _detect_scaled(bgr: np.ndarray, x0: int, y0: int, w: int, h: int) -> list[np.ndarray]:
    """Detect inside a region, mapping results back to full-image coordinates."""
    region = bgr[y0 : y0 + h, x0 : x0 + w]
    scale = min(1.0, DETECT_SIZE / max(w, h))
    small = cv2.resize(region, (max(1, int(w * scale)), max(1, int(h * scale))),
                       interpolation=cv2.INTER_AREA) if scale < 1 else region
    return [_to_full(r, scale, x0, y0) for r in _yunet(small)]


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    ax2, ay2 = a[0] + a[2], a[1] + a[3]
    bx2, by2 = b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def _overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Max of IoU and intersection-over-smaller-box (catches boxes inside boxes)."""
    ax2, ay2 = a[0] + a[2], a[1] + a[3]
    bx2, by2 = b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    smaller = min(a[2] * a[3], b[2] * b[3])
    return max(_iou(a, b), inter / smaller if smaller > 0 else 0.0)


def _nms(rows: list[np.ndarray]) -> list[np.ndarray]:
    rows = sorted(rows, key=lambda r: -float(r[14]))
    kept: list[np.ndarray] = []
    for r in rows:
        if all(_overlap(r, k) < 0.5 for k in kept):
            kept.append(r)
    return kept


def _detect(bgr: np.ndarray) -> list[np.ndarray]:
    h, w = bgr.shape[:2]
    rows = _detect_scaled(bgr, 0, 0, w, h)
    if max(w, h) >= 1600:
        # 2x2 overlapping tiles find small faces the 640px pass misses. Large faces
        # are already found by the full pass and may be cut by a tile edge, so only
        # small tile detections are kept.
        tw, th = int(w * 0.6), int(h * 0.6)
        small_limit = 0.12 * min(w, h)
        for ty in (0, h - th):
            for tx in (0, w - tw):
                rows += [r for r in _detect_scaled(bgr, tx, ty, tw, th)
                         if max(r[2], r[3]) <= small_limit]
    return _nms(rows)


def _refine(bgr: np.ndarray, row: np.ndarray) -> np.ndarray | None:
    """Re-detect on a full-resolution crop for precise landmarks."""
    h, w = bgr.shape[:2]
    x, y, bw, bh = row[:4]
    side = max(bw, bh) * 2.0
    cx, cy = x + bw / 2, y + bh / 2
    x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    x1, y1 = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    crop = bgr[y0:y1, x0:x1]
    scale = REFINE_CROP / max(crop.shape[:2])
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    crop = cv2.resize(crop, (max(1, int(crop.shape[1] * scale)), max(1, int(crop.shape[0] * scale))),
                      interpolation=interp)
    best, best_iou = None, 0.3
    for r in _yunet(crop):
        r = _to_full(r, scale, x0, y0)
        overlap = _iou(r, row)
        if overlap > best_iou:
            best, best_iou = r, overlap
    return best


def _landmarks(row: np.ndarray) -> np.ndarray:
    pts = row[4:14].reshape(5, 2).astype(np.float32)
    eyes = pts[[0, 1]][np.argsort(pts[[0, 1], 0])]
    mouth = pts[[3, 4]][np.argsort(pts[[3, 4], 0])]
    return np.vstack([eyes, pts[2:3], mouth])


# --------------------------------------------------------------------------
# Alignment, quality, embedding
# --------------------------------------------------------------------------
def _align(bgr: np.ndarray, lm: np.ndarray) -> np.ndarray | None:
    """112x112 BGR face aligned to the ArcFace template."""
    eye_dist = float(np.linalg.norm(lm[1] - lm[0]))
    target_eye = float(ARCFACE_TEMPLATE[1, 0] - ARCFACE_TEMPLATE[0, 0])
    src, pts = bgr, lm
    # Downscale big faces first (area filter) to avoid aliasing in warpAffine.
    if eye_dist > target_eye * 2:
        k = (target_eye * 1.5) / eye_dist
        cx, cy = lm.mean(axis=0)
        r = eye_dist * 3
        x0, y0 = int(max(0, cx - r)), int(max(0, cy - r))
        x1, y1 = int(min(bgr.shape[1], cx + r)), int(min(bgr.shape[0], cy + r))
        region = bgr[y0:y1, x0:x1]
        src = cv2.resize(region, (max(1, int(region.shape[1] * k)), max(1, int(region.shape[0] * k))),
                         interpolation=cv2.INTER_AREA)
        pts = (lm - np.array([x0, y0], dtype=np.float32)) * k
    matrix, _ = cv2.estimateAffinePartial2D(pts, ARCFACE_TEMPLATE, method=cv2.LMEDS)
    if matrix is None:
        return None
    return cv2.warpAffine(src, matrix, (112, 112), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def _yaw(lm: np.ndarray) -> float:
    eye_mid = (lm[0] + lm[1]) / 2
    mouth_mid = (lm[3] + lm[4]) / 2
    eye_dist = float(np.linalg.norm(lm[1] - lm[0])) or 1.0
    # Nose offset from the eye-mouth midline, relative to eye distance.
    axis_x = (eye_mid[0] + mouth_mid[0]) / 2
    return float(abs(lm[2][0] - axis_x) / eye_dist)


def _sharpness(aligned_bgr: np.ndarray) -> float:
    """Contrast-normalized Laplacian variance of the central face region.

    Normalizing by local contrast keeps the score comparable between dark and
    bright photos, so lighting does not look like blur.
    """
    gray = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    center = gray[24:104, 20:92]
    std = float(center.std())
    if std < 1e-3:
        return 0.0
    lap = cv2.Laplacian(center / std, cv2.CV_32F, ksize=3)
    return float(lap.var())


def _l2(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def _embed(aligned: list[np.ndarray]) -> list[np.ndarray]:
    """ArcFace embeddings with flip TTA. Input: 112x112 BGR uint8 faces."""
    if not aligned:
        return []
    model = _model("facial_recognition", MODEL_NAME)
    batch = []
    for face in aligned:
        batch.append(face)
        batch.append(face[:, ::-1])
    arr = np.ascontiguousarray(np.stack(batch).astype(np.float32) / 255.0)
    raw = np.asarray(model.predict(arr), dtype=np.float32).reshape(len(batch), -1)
    return [_l2(_l2(raw[2 * i]) + _l2(raw[2 * i + 1])) for i in range(len(aligned))]


def _passes(face: Face, gate: dict) -> bool:
    return (
        face.eye_dist >= gate["eye_dist"]
        and face.yaw <= gate["yaw"]
        and face.det_score >= gate["det"]
        and face.sharpness >= gate["sharp"]
    )


def mark_subjects(faces: list[Face], width: int, height: int) -> None:
    """Flag the photo's main subjects; background people are left unflagged.

    A subject is reasonably large in the frame, not much smaller than the largest
    face, and not much blurrier than the sharpest face (shallow depth of field
    blurs people behind the couple). Every face is considered, including ones
    turned away, so a companion seen in profile still counts as a person in the
    photo even though they cannot be identified.
    """
    if not faces:
        return
    # Box size is used (not eye distance) so a turned head is not judged smaller.
    largest = max(f.side for f in faces)
    sharpest = max(f.sharpness for f in faces)
    min_side = min(width, height)
    for f in faces:
        f.subject = (
            f.side >= SUBJECT_SIZE_RATIO * largest
            and f.sharpness >= SUBJECT_SHARP_RATIO * sharpest
            and f.side >= SUBJECT_MIN_FRACTION * min_side
        )


def analyze(rgb: Image.Image) -> list[Face]:
    """Detect, align, embed and score every face in ``rgb``. Empty list if none."""
    bgr = np.ascontiguousarray(np.asarray(rgb)[:, :, ::-1])
    with _lock:
        refined_rows = []
        for row in _detect(bgr):
            refined = _refine(bgr, row)
            if refined is None:
                if float(row[14]) < 0.85:
                    continue  # not confirmed at full resolution: likely a false positive
                refined = row
            refined = refined.copy()
            refined[14] = max(float(row[14]), float(refined[14]))
            refined_rows.append(refined)

        candidates = []
        for refined in _nms(refined_rows):
            lm = _landmarks(refined)
            eye_dist = float(np.linalg.norm(lm[1] - lm[0]))
            if eye_dist < MIN_EYE_DIST:
                continue
            aligned = _align(bgr, lm)
            if aligned is None:
                continue
            x, y, w, h = (int(round(v)) for v in refined[:4])
            x, y = max(0, x), max(0, y)
            w, h = min(w, bgr.shape[1] - x), min(h, bgr.shape[0] - y)
            candidates.append(
                (aligned, Face(
                    embedding=np.empty(0, np.float32),
                    box=(x, y, w, h),
                    landmarks=lm,
                    det_score=float(refined[14]),
                    eye_dist=eye_dist,
                    yaw=_yaw(lm),
                    sharpness=_sharpness(aligned),
                ))
            )
        embeddings = _embed([a for a, _ in candidates])

    faces = []
    for (_, face), emb in zip(candidates, embeddings):
        face.embedding = emb
        face.recognizable = _passes(face, RECOGNIZABLE)
        face.core = _passes(face, CORE)
        faces.append(face)
    mark_subjects(faces, rgb.width, rgb.height)
    faces.sort(key=lambda f: (f.box[0], f.box[1]))
    return faces


def analyze_path(path: Path) -> tuple[Image.Image, list[Face]]:
    rgb = load_image(path, max_side=ANALYSIS_MAX_SIDE)
    return rgb, analyze(rgb)
