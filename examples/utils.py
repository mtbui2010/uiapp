"""Helper functions for GroundingDINO labeling and training."""

from __future__ import annotations
import datetime
import io
import json
import math
import random
import shutil
import threading
import time
import traceback
import numpy as np
import cv2
from dataclasses import dataclass
from pathlib import Path
from PIL import Image

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT            = Path(__file__).parent
IMAGES_DIR      = ROOT / "data" / "images"
ANNOTATIONS_DIR = ROOT / "data" / "annotations"
AUG_IMAGES_DIR  = ROOT / "data" / "augmented" / "images"
AUG_ANNS_DIR    = ROOT / "data" / "augmented" / "annotations"
SPLIT_DIR       = ROOT / "data" / "split"
LOGS_DIR        = ROOT / "outputs" / "logs"
CHECKPOINTS_DIR = ROOT / "outputs" / "checkpoints"

for _d in [IMAGES_DIR, ANNOTATIONS_DIR, AUG_IMAGES_DIR, AUG_ANNS_DIR, LOGS_DIR, CHECKPOINTS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_COLORS    = [(0,212,170),(255,100,50),(50,150,255),(200,80,200),(255,220,50)]

# ── Image I/O ──────────────────────────────────────────────────────────────────

def list_images() -> list[Path]:
    return sorted(p for p in IMAGES_DIR.iterdir() if p.suffix.lower() in IMAGE_EXTS)

def load_bgr(name: str) -> np.ndarray | None:
    p = IMAGES_DIR / name
    return cv2.imread(str(p)) if p.exists() else None

def save_camera_image(raw) -> str:
    ts   = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"capture_{ts}.jpg"
    data = raw.getvalue() if hasattr(raw, "getvalue") else (raw.read() if hasattr(raw, "read") else bytes(raw))

    img = Image.open(io.BytesIO(data)).convert("RGB")
    w, h = img.size
    short, long_ = min(w, h), max(w, h)
    scale = min(800 / short, 1333 / long_)
    if scale < 1.0:
        img = img.resize((round(w * scale), round(h * scale)), Image.LANCZOS)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    (IMAGES_DIR / name).write_bytes(buf.getvalue())
    return name

def bgr_to_bytes(bgr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).save(buf, format="JPEG")
    return buf.getvalue()

def pil_to_bgr(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)

def bytes_to_bgr(data: bytes) -> np.ndarray:
    return pil_to_bgr(Image.open(io.BytesIO(data)))

# ── Label helpers ──────────────────────────────────────────────────────────────

def parse_labels(category: str) -> list[str]:
    """Split a dot-separated multi-label string into individual labels.

    "water bottle. bottle. water." → ["water bottle", "bottle", "water"]
    """
    return [l.strip() for l in category.split(".") if l.strip()]


def labels_to_prompt(labels: list[str]) -> str:
    """Convert labels to a GroundingDINO text prompt.

    ["water bottle", "bottle", "water"] → "water bottle . bottle . water ."
    """
    return " . ".join(labels) + " ." if labels else ""


def category_to_prompt(category: str) -> str:
    """Shortcut: parse a raw category string and return the GroundingDINO prompt."""
    return labels_to_prompt(parse_labels(category))


# ── Drawing ────────────────────────────────────────────────────────────────────

def draw_boxes(bgr: np.ndarray, anns: list[dict], selected: int | None = None) -> np.ndarray:
    out = bgr.copy()
    overlay = bgr.copy()
    for i, ann in enumerate(anns):
        bbox = ann.get("bbox", [])
        if len(bbox) != 4:
            continue
        x1, y1, x2, y2 = map(int, bbox)
        c = _COLORS[i % len(_COLORS)]
        cv2.rectangle(overlay, (x1, y1), (x2, y2), c, -1)
        cv2.rectangle(out, (x1, y1), (x2, y2), c, 3 if i == selected else 2)
        labels = parse_labels(ann.get("category", "?")) or ["?"]
        tag = f"{i+1}. {labels[0]}" + (f" +{len(labels)-1}" if len(labels) > 1 else "")
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ly = max(y1 - 4, th + 4)
        cv2.rectangle(out, (x1, ly - th - 3), (x1 + tw + 4, ly + 2), c, -1)
        cv2.putText(out, tag, (x1 + 2, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.15, out, 0.85, 0, out)
    return out

def draw_point_marker(bgr: np.ndarray, x: int, y: int,
                      color=(0, 220, 255), size: int = 14) -> np.ndarray:
    """Draw a crosshair marker at (x, y) to indicate a selected corner."""
    out = bgr.copy()
    cv2.drawMarker(out, (int(x), int(y)), color, cv2.MARKER_CROSS, size, 2, cv2.LINE_AA)
    cv2.circle(out, (int(x), int(y)), size // 2, color, 1, cv2.LINE_AA)
    return out


def draw_pending_box(bgr: np.ndarray, bbox: list[int],
                     color=(0, 220, 255), label: str = "") -> np.ndarray:
    """Draw a dashed bounding box (user-drawn input or detection result) on the image."""
    out = bgr.copy()
    x1, y1, x2, y2 = map(int, bbox)
    dash, gap = 12, 6

    def _dashed_line(img, p1, p2):
        lx, ly = p2[0] - p1[0], p2[1] - p1[1]
        length = max(abs(lx), abs(ly), 1)
        dx, dy = lx / length, ly / length
        pos = 0
        while pos < length:
            s = (int(p1[0] + dx * pos), int(p1[1] + dy * pos))
            e = (int(p1[0] + dx * min(pos + dash, length)),
                 int(p1[1] + dy * min(pos + dash, length)))
            cv2.line(img, s, e, color, 2)
            pos += dash + gap

    _dashed_line(out, (x1, y1), (x2, y1))
    _dashed_line(out, (x2, y1), (x2, y2))
    _dashed_line(out, (x2, y2), (x1, y2))
    _dashed_line(out, (x1, y2), (x1, y1))
    if label:
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ly = max(y1 - 4, th + 4)
        cv2.rectangle(out, (x1, ly - th - 3), (x1 + tw + 4, ly + 2), color, -1)
        cv2.putText(out, label, (x1 + 2, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def draw_mask(bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if mask.shape != bgr.shape[:2]:
        mask = cv2.resize(mask.astype(np.uint8), (bgr.shape[1], bgr.shape[0])).astype(bool)
    out = bgr.copy()
    out[mask] = (out[mask].astype(np.float32) * 0.5 + np.array([0,200,100], np.float32) * 0.5).clip(0,255).astype(np.uint8)
    return out

# ── Annotation I/O ─────────────────────────────────────────────────────────────

def load_annotation(name: str) -> dict:
    p = ANNOTATIONS_DIR / f"{Path(name).stem}.json"
    return json.loads(p.read_text()) if p.exists() else {"image": name, "annotations": []}

def save_annotation(name: str, anns: list[dict]) -> None:
    p = ANNOTATIONS_DIR / f"{Path(name).stem}.json"
    p.write_text(json.dumps({"image": name, "annotations": anns}, indent=2))

def has_annotation(name: str) -> bool:
    """Return True if the image has at least one saved annotation."""
    p = ANNOTATIONS_DIR / f"{Path(name).stem}.json"
    if not p.exists():
        return False
    data = json.loads(p.read_text())
    return bool(data.get("annotations"))

def collect_dataset_stats(include_augmented: bool = False) -> dict:
    """Return statistics for the dataset.

    Returns:
        n_images, n_annotated, n_unannotated, total_bboxes, label_counts
    """
    entries: list[dict] = []
    for p in list_images():
        entries.append(load_annotation(p.name))
    if include_augmented and AUG_IMAGES_DIR.exists():
        for p in sorted(q for q in AUG_IMAGES_DIR.iterdir() if q.suffix.lower() in IMAGE_EXTS):
            ann_p = AUG_ANNS_DIR / f"{p.stem}.json"
            entries.append(json.loads(ann_p.read_text()) if ann_p.exists() else {"annotations": []})

    label_counts: dict[str, int] = {}
    total_bboxes = 0
    n_annotated  = 0
    for data in entries:
        anns = data.get("annotations", [])
        if anns:
            n_annotated  += 1
            total_bboxes += len(anns)
            for ann in anns:
                for lbl in parse_labels(ann.get("category", "")):
                    label_counts[lbl] = label_counts.get(lbl, 0) + 1

    return {
        "n_images":      len(entries),
        "n_annotated":   n_annotated,
        "n_unannotated": len(entries) - n_annotated,
        "total_bboxes":  total_bboxes,
        "label_counts":  label_counts,
    }


def delete_image(name: str) -> None:
    """Delete image file and its annotation JSON."""
    img_path = IMAGES_DIR / name
    ann_path = ANNOTATIONS_DIR / f"{Path(name).stem}.json"
    if img_path.exists():
        img_path.unlink()
    if ann_path.exists():
        ann_path.unlink()

# ── Augmentation ──────────────────────────────────────────────────────────────

@dataclass
class AugmentConfig:
    flip_h:     bool = False
    flip_v:     bool = False
    rotate_90:  bool = False
    rotate_180: bool = False
    rotate_270: bool = False
    brightness: bool = False
    blur:       bool = False
    noise:      bool = False


def _bbox_flip_h(b, w):  x1,y1,x2,y2=b; return [w-x2, y1, w-x1, y2]
def _bbox_flip_v(b, h):  x1,y1,x2,y2=b; return [x1, h-y2, x2, h-y1]
def _bbox_rot90(b, h):   x1,y1,x2,y2=b; return [h-y2, x1, h-y1, x2]
def _bbox_rot180(b,w,h): x1,y1,x2,y2=b; return [w-x2, h-y2, w-x1, h-y1]
def _bbox_rot270(b, w):  x1,y1,x2,y2=b; return [y1, w-x2, y2, w-x1]


_AUG_OPS: dict = {
    "flip_h":    lambda bgr, anns: (
        cv2.flip(bgr, 1),
        [{**a, "bbox": _bbox_flip_h(a["bbox"], bgr.shape[1])} for a in anns]),
    "flip_v":    lambda bgr, anns: (
        cv2.flip(bgr, 0),
        [{**a, "bbox": _bbox_flip_v(a["bbox"], bgr.shape[0])} for a in anns]),
    "rotate_90": lambda bgr, anns: (
        cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE),
        [{**a, "bbox": _bbox_rot90(a["bbox"], bgr.shape[0])} for a in anns]),
    "rotate_180": lambda bgr, anns: (
        cv2.rotate(bgr, cv2.ROTATE_180),
        [{**a, "bbox": _bbox_rot180(a["bbox"], bgr.shape[1], bgr.shape[0])} for a in anns]),
    "rotate_270": lambda bgr, anns: (
        cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE),
        [{**a, "bbox": _bbox_rot270(a["bbox"], bgr.shape[1])} for a in anns]),
    "brightness": lambda bgr, anns: (
        np.clip(bgr.astype(np.float32) * random.uniform(0.5, 1.5), 0, 255).astype(np.uint8),
        anns),
    "blur":       lambda bgr, anns: (
        cv2.GaussianBlur(bgr, (random.choice([3, 5, 7]),) * 2, 0),
        anns),
    "noise":      lambda bgr, anns: (
        np.clip(bgr.astype(np.float32) + np.random.normal(0, 15, bgr.shape), 0, 255).astype(np.uint8),
        anns),
}


def augment_dataset(cfg: AugmentConfig) -> dict:
    """Apply enabled augmentations to all annotated images, save to AUG_IMAGES_DIR."""
    methods = [k for k in _AUG_OPS if getattr(cfg, k, False)]
    if not methods:
        return {"generated": 0, "skipped": 0}
    generated = skipped = 0
    for img_path in list_images():
        stem     = img_path.stem
        ann_data = load_annotation(img_path.name)
        anns     = ann_data.get("annotations", [])
        if not anns:
            skipped += 1
            continue
        bgr = load_bgr(img_path.name)
        if bgr is None:
            skipped += 1
            continue
        for method in methods:
            aug_bgr, aug_anns = _AUG_OPS[method](bgr, anns)
            aug_name = f"{stem}_aug_{method}.jpg"
            buf = io.BytesIO()
            Image.fromarray(cv2.cvtColor(aug_bgr, cv2.COLOR_BGR2RGB)).save(buf, format="JPEG", quality=92)
            (AUG_IMAGES_DIR / aug_name).write_bytes(buf.getvalue())
            (AUG_ANNS_DIR / f"{stem}_aug_{method}.json").write_text(
                json.dumps({"image": aug_name, "annotations": aug_anns}, indent=2))
            generated += 1
    return {"generated": generated, "skipped": skipped}


def test_augmentation(cfg: AugmentConfig) -> bytes | None:
    """Apply enabled augmentations to the first annotated image.
    Returns a vertical montage (original on top, each augmented result below) as JPEG bytes,
    or None if no annotated images exist or no methods are selected.
    """
    methods = [k for k in _AUG_OPS if getattr(cfg, k, False)]
    if not methods:
        return None
    for img_path in list_images():
        ann_data = load_annotation(img_path.name)
        anns     = ann_data.get("annotations", [])
        if not anns:
            continue
        bgr = load_bgr(img_path.name)
        if bgr is None:
            continue

        # THUMB_W = 300
        THUMB_H = 400

        def _frame(img: np.ndarray, label: str, ann_list: list) -> np.ndarray:
            h, w  = img.shape[:2]
            new_w = int(THUMB_H/h*w)
            thumb = cv2.resize(draw_boxes(img, ann_list),(new_w, THUMB_H))
            bar   = np.zeros((22, new_w, 3), dtype=np.uint8)
            cv2.putText(bar, label, (4, 16), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (180, 220, 255), 1, cv2.LINE_AA)
            return np.vstack([bar, thumb])

        sep    = np.full((THUMB_H+22, 3, 3), 55, dtype=np.uint8)
        frames = [_frame(bgr, f"original  ({img_path.name})", anns)]
        for method in methods:
            aug_bgr, aug_anns = _AUG_OPS[method](bgr, anns)
            frames.append(_frame(aug_bgr, method, aug_anns))

        montage = sep
        for f in frames:
            montage = np.hstack([montage, f, sep])
        return bgr_to_bytes(montage)
        # return bgr_to_bytes(np.hstack(frames))

    return None


def split_dataset(train_ratio: float, val_ratio: float, include_augmented: bool = True) -> dict:
    """Copy annotated images into train/val/test split folders."""
    items: list[tuple[Path, Path]] = []
    for p in list_images():
        ann_p = ANNOTATIONS_DIR / f"{p.stem}.json"
        if ann_p.exists() and json.loads(ann_p.read_text()).get("annotations"):
            items.append((p, ann_p))
    if include_augmented and AUG_IMAGES_DIR.exists():
        for p in sorted(q for q in AUG_IMAGES_DIR.iterdir() if q.suffix.lower() in IMAGE_EXTS):
            ann_p = AUG_ANNS_DIR / f"{p.stem}.json"
            if ann_p.exists() and json.loads(ann_p.read_text()).get("annotations"):
                items.append((p, ann_p))
    random.shuffle(items)
    n       = len(items)
    n_train = int(n * train_ratio)
    n_val   = int(n * val_ratio)
    splits  = {
        "train": items[:n_train],
        "val":   items[n_train:n_train + n_val],
        "test":  items[n_train + n_val:],
    }
    counts = {}
    for split_name, split_items in splits.items():
        img_dir = SPLIT_DIR / split_name / "images"
        ann_dir = SPLIT_DIR / split_name / "annotations"
        img_dir.mkdir(parents=True, exist_ok=True)
        ann_dir.mkdir(parents=True, exist_ok=True)
        for f in img_dir.iterdir(): f.unlink()
        for f in ann_dir.iterdir(): f.unlink()
        for img_p, ann_p in split_items:
            shutil.copy2(img_p, img_dir / img_p.name)
            shutil.copy2(ann_p, ann_dir / ann_p.name)
        counts[split_name] = len(split_items)
    return counts


# ── FastSAM ────────────────────────────────────────────────────────────────────

_fastsam = None

def _get_fastsam():
    global _fastsam
    if _fastsam is not None:
        return _fastsam
    from ultralytics import FastSAM
    for p in [ROOT / "FastSAM-s.pt", ROOT.parent / "FastSAM-s.pt", Path("FastSAM-s.pt")]:
        if p.exists():
            _fastsam = FastSAM(str(p))
            return _fastsam
    _fastsam = FastSAM("FastSAM-s.pt")  # auto-download
    return _fastsam

def _mask_bbox(mask: np.ndarray) -> list[int]:
    rows, cols = np.where(mask)
    return [] if len(rows) == 0 else [int(cols.min()), int(rows.min()), int(cols.max()), int(rows.max())]

def segment_in_box(bgr: np.ndarray, bbox: list[int],
                   conf: float = 0.35, iou: float = 0.9) -> tuple[list[int], np.ndarray | None]:
    """Run FastSAM with a box prompt. Returns (refined_bbox, mask) or (input_bbox, None)."""
    rgb     = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    model   = _get_fastsam()
    results = model(rgb, device="cpu", retina_masks=True, imgsz=640,
                    conf=conf, iou=iou, verbose=False)
    if not results or results[0].masks is None:
        return bbox, None
    try:
        from ultralytics.models.fastsam import FastSAMPrompt
        ann = FastSAMPrompt(rgb, results, device="cpu").box_prompt(bboxes=[bbox])
        if ann is not None and len(ann) > 0:
            mask = np.asarray(ann[0]).astype(bool)
            refined = _mask_bbox(mask)
            return (refined if refined else bbox), mask
    except Exception:
        pass
    # fallback: mask with maximum overlap with the drawn box
    x1, y1, x2, y2 = bbox
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(bgr.shape[1], x2), min(bgr.shape[0], y2)
    best_mask, best_overlap = None, 0
    for m in results[0].masks.data.numpy():
        mask = m.astype(bool)
        region = mask[y1:y2, x1:x2] if mask.shape[0] >= y2 and mask.shape[1] >= x2 else mask[:y2, :x2]
        overlap = int(region.sum())
        if overlap > best_overlap:
            best_overlap = overlap
            best_mask = mask
    if best_mask is not None:
        refined = _mask_bbox(best_mask)
        return (refined if refined else bbox), best_mask
    return bbox, None


def segment_at_point(bgr: np.ndarray, x: int, y: int,
                     conf: float = 0.35, iou: float = 0.9) -> tuple[list[int], np.ndarray | None]:
    """Run FastSAM point-prompt. Returns (bbox [x1,y1,x2,y2], mask) or ([], None)."""
    rgb     = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    model   = _get_fastsam()
    results = model(rgb, device="cpu", retina_masks=True, imgsz=640,
                    conf=conf, iou=iou, verbose=False)
    if not results or results[0].masks is None:
        return [], None
    try:
        from ultralytics.models.fastsam import FastSAMPrompt
        ann = FastSAMPrompt(rgb, results, device="cpu").point_prompt(
            points=[[x, y]], pointlabel=[1])
        if ann is not None and len(ann) > 0:
            mask = np.asarray(ann[0]).astype(bool)
            return _mask_bbox(mask), mask
    except Exception:
        pass
    # fallback: first mask whose bbox contains (x, y)
    for m in results[0].masks.data.numpy():
        mask = m.astype(bool)
        bbox = _mask_bbox(mask)
        if bbox and bbox[0] <= x <= bbox[2] and bbox[1] <= y <= bbox[3]:
            return bbox, mask
    return [], None

# ── Training ───────────────────────────────────────────────────────────────────

HF_GDINO_MODEL_ID = "IDEA-Research/grounding-dino-tiny"
MODELS_DIR        = ROOT.parent / "models" / "groundingdino"


@dataclass
class TrainingConfig:
    epochs:          int   = 10
    batch_size:      int   = 4
    learning_rate:   float = 1e-4
    freeze_backbone: bool  = True


class TrainingState:
    def __init__(self):
        self.running  = False
        self.stopped  = False
        self.progress = 0.0
        self._logs: list[str] = []
        self._lock = threading.Lock()

    def log(self, msg: str):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        with self._lock:
            self._logs.append(line)
            if len(self._logs) > 300:
                self._logs = self._logs[-300:]

    def get_logs(self) -> list[str]:
        with self._lock:
            return list(self._logs)

    def stop(self):
        self.stopped = True


_training = TrainingState()


def get_training_state() -> TrainingState:
    return _training


def start_training(cfg: TrainingConfig) -> bool:
    global _training
    if _training.running:
        return False
    _training = TrainingState()
    _training.running = True
    threading.Thread(target=_train_worker, args=(cfg, _training), daemon=True).start()
    return True


def stop_training():
    _training.stop()


def _count_split_images(split: str) -> int:
    d = SPLIT_DIR / split / "images"
    return len([p for p in d.iterdir() if p.suffix.lower() in IMAGE_EXTS]) if d.exists() else 0


def _collect_split_labels(split: str) -> list[str]:
    labels: list[str] = []
    ann_dir = SPLIT_DIR / split / "annotations"
    if ann_dir.exists():
        for p in ann_dir.glob("*.json"):
            for ann in json.loads(p.read_text()).get("annotations", []):
                labels.extend(parse_labels(ann.get("category", "")))
    return labels


def _download_file(url: str, dest: Path, state: TrainingState) -> None:
    import urllib.request
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        state.log(f"Found: {dest.name}  ({dest.stat().st_size // 1024} KB)")
        return
    state.log(f"Downloading {dest.name} from {url} ...")
    try:
        urllib.request.urlretrieve(url, dest)
        state.log(f"Downloaded {dest.name}  ({dest.stat().st_size // 1024} KB)")
    except Exception as e:
        raise RuntimeError(f"Download failed: {e}") from e


# ── YOLO training (ultralytics fallback) ──────────────────────────────────────

def _write_yolo_labels(split: str, label2id: dict[str, int]) -> None:
    img_dir  = SPLIT_DIR / split / "images"
    ann_dir  = SPLIT_DIR / split / "annotations"
    lbl_dir  = SPLIT_DIR / split / "labels"
    lbl_dir.mkdir(parents=True, exist_ok=True)
    for f in lbl_dir.iterdir():
        f.unlink()
    if not img_dir.exists():
        return
    for img_p in img_dir.iterdir():
        if img_p.suffix.lower() not in IMAGE_EXTS:
            continue
        ann_p = ann_dir / f"{img_p.stem}.json"
        if not ann_p.exists():
            continue
        data  = json.loads(ann_p.read_text())
        img   = Image.open(img_p)
        W, H  = img.size
        lines = []
        for ann in data.get("annotations", []):
            x1, y1, x2, y2 = ann.get("bbox", [0, 0, 1, 1])
            cx = ((x1 + x2) / 2) / W
            cy = ((y1 + y2) / 2) / H
            bw = (x2 - x1) / W
            bh = (y2 - y1) / H
            for lbl in parse_labels(ann.get("category", "")):
                cid = label2id.get(lbl, 0)
                lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        (lbl_dir / f"{img_p.stem}.txt").write_text("\n".join(lines))


def _train_yolo(cfg: TrainingConfig, state: TrainingState,
                unique_labels: list[str], split_counts: dict) -> None:
    import yaml
    from ultralytics import YOLO

    label2id = {lbl: i for i, lbl in enumerate(unique_labels)}
    state.log("Converting annotations to YOLO format ...")
    for split in ("train", "val"):
        _write_yolo_labels(split, label2id)

    data_yaml = SPLIT_DIR / "data.yaml"
    data_yaml.write_text(yaml.dump({
        "path":  str(SPLIT_DIR),
        "train": "train/images",
        "val":   "val/images",
        "nc":    len(unique_labels),
        "names": unique_labels,
    }))
    state.log(f"data.yaml written  ({len(unique_labels)} classes)")

    # Auto-downloads yolov8n.pt on first run
    model = YOLO("yolov8n.pt")
    state.log("YOLOv8n base weights loaded.")

    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    state.log(f"Training on device: {device}")

    project_dir = str(CHECKPOINTS_DIR / "yolo")
    results = model.train(
        data=str(data_yaml),
        epochs=cfg.epochs,
        batch=cfg.batch_size,
        lr0=cfg.learning_rate,
        freeze=10 if cfg.freeze_backbone else 0,
        device=device,
        project=project_dir,
        name="run",
        exist_ok=True,
        verbose=False,
        plots=False,
        callbacks={},
    )
    # Stream epoch summaries
    if hasattr(results, "results_dict"):
        for k, v in results.results_dict.items():
            state.log(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    best = Path(project_dir) / "run" / "weights" / "best.pt"
    if best.exists():
        state.log(f"Best weights saved: {best}")


# ── GroundingDINO fine-tuning via HuggingFace ─────────────────────────────────

def _load_split_hf(split: str, unique_labels: list[str]) -> list:
    """Load (PIL image, boxes_cxcywh, class_ids) for each annotated image in a split."""
    import torch
    label2id = {lbl: i for i, lbl in enumerate(unique_labels)}
    samples  = []
    img_dir  = SPLIT_DIR / split / "images"
    ann_dir  = SPLIT_DIR / split / "annotations"
    if not img_dir.exists():
        return samples
    for img_p in sorted(img_dir.iterdir()):
        if img_p.suffix.lower() not in IMAGE_EXTS:
            continue
        ann_p = ann_dir / f"{img_p.stem}.json"
        if not ann_p.exists():
            continue
        data = json.loads(ann_p.read_text())
        anns = data.get("annotations", [])
        if not anns:
            continue
        pil  = Image.open(img_p).convert("RGB")
        W, H = pil.size
        boxes, class_ids = [], []
        for ann in anns:
            x1, y1, x2, y2 = ann.get("bbox", [0, 0, W, H])
            cx = ((x1 + x2) / 2) / W
            cy = ((y1 + y2) / 2) / H
            bw = (x2 - x1) / W
            bh = (y2 - y1) / H
            boxes.append([cx, cy, bw, bh])
            # use first sub-label's class id for the box
            first = parse_labels(ann.get("category", ""))
            class_ids.append(label2id.get(first[0] if first else "", 0))
        samples.append((
            pil,
            torch.tensor(boxes,     dtype=torch.float32),
            torch.tensor(class_ids, dtype=torch.int64),
        ))
    return samples


def _train_groundingdino_hf(cfg: TrainingConfig, state: TrainingState,
                             unique_labels: list[str], text_prompt: str) -> None:
    import torch
    from transformers import GroundingDinoProcessor, GroundingDinoForObjectDetection

    hf_cache = MODELS_DIR / "hf_cache"
    hf_cache.mkdir(parents=True, exist_ok=True)

    state.log(f"Loading {HF_GDINO_MODEL_ID} (downloads on first run) ...")
    processor = GroundingDinoProcessor.from_pretrained(
        HF_GDINO_MODEL_ID, cache_dir=str(hf_cache))
    model = GroundingDinoForObjectDetection.from_pretrained(
        HF_GDINO_MODEL_ID, cache_dir=str(hf_cache))

    max_text_len = model.config.max_text_len  # 256 for grounding-dino-tiny

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model  = model.to(device)
    state.log(f"Model ready on {device}  (max_text_len={max_text_len})")

    if cfg.freeze_backbone:
        for name, p in model.named_parameters():
            if "backbone" in name or "encoder" in name:
                p.requires_grad_(False)
        frozen = sum(1 for p in model.parameters() if not p.requires_grad)
        state.log(f"Backbone/encoder frozen ({frozen} param tensors).")

    train_data = _load_split_hf("train", unique_labels)
    val_data   = _load_split_hf("val",   unique_labels)
    state.log(f"Loaded — train: {len(train_data)}  val: {len(val_data)} annotated samples")

    if not train_data:
        state.log("No annotated training samples — aborting.")
        return

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.learning_rate, weight_decay=1e-4,
    )

    model.train()
    for epoch in range(1, cfg.epochs + 1):
        if state.stopped:
            state.log("Stopped by user.")
            break

        random.shuffle(train_data)
        epoch_loss = 0.0
        steps      = 0

        for i in range(0, len(train_data), cfg.batch_size):
            if state.stopped:
                break
            batch = train_data[i: i + cfg.batch_size]
            pils  = [pil for pil, _, _ in batch]

            inputs = processor(
                images=pils,
                text=[text_prompt] * len(batch),
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_text_len,
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}

            labels = [
                {
                    "boxes":        boxes.to(device),
                    "class_labels": cids.to(device),
                }
                for _, boxes, cids in batch
            ]

            try:
                outputs = model(**inputs, labels=labels)
                loss    = outputs.loss
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
                optimizer.step()
                epoch_loss += loss.item()
                steps      += 1
            except Exception as e:
                state.log(f"  step {i // cfg.batch_size + 1} error: {e}\n{traceback.format_exc()}")

        # Validation loss
        val_loss_str = ""
        if val_data:
            model.eval()
            with torch.no_grad():
                v_loss = 0.0
                for pil, boxes, cids in val_data:
                    inp = processor(images=[pil], text=[text_prompt], return_tensors="pt",
                                    truncation=True, max_length=max_text_len)
                    inp = {k: v.to(device) for k, v in inp.items()}
                    lbl = [{"boxes": boxes.to(device), "class_labels": cids.to(device)}]
                    try:
                        v_loss += model(**inp, labels=lbl).loss.item()
                    except Exception as e:
                        state.log(f"  val step error: {e}\n{traceback.format_exc()}")
            val_loss_str = f"  val_loss={v_loss / len(val_data):.4f}"
            model.train()

        avg_loss       = epoch_loss / max(steps, 1)
        state.progress = epoch / cfg.epochs
        state.log(
            f"Epoch {epoch}/{cfg.epochs}  "
            f"loss={avg_loss:.4f}{val_loss_str}  "
            f"({int(state.progress * 100)}%)"
        )

    out_dir = CHECKPOINTS_DIR / "gdino_hf"
    model.save_pretrained(str(out_dir))
    processor.save_pretrained(str(out_dir))
    state.log(f"Model saved to {out_dir}")


# ── Main training entry point ──────────────────────────────────────────────────

def _train_worker(cfg: TrainingConfig, state: TrainingState):
    try:
        n_train = _count_split_images("train")
        n_val   = _count_split_images("val")
        n_test  = _count_split_images("test")
        state.log(f"Split — train: {n_train}  val: {n_val}  test: {n_test}")

        if n_train == 0:
            state.log("No training images found. Run '✂️ Split Dataset' first.")
            return

        all_labels    = _collect_split_labels("train") + _collect_split_labels("val")
        unique_labels = sorted(set(all_labels)) if all_labels else []
        text_prompt   = " . ".join(unique_labels) + " ." if unique_labels else ""
        state.log(f"Labels ({len(unique_labels)}): {', '.join(unique_labels)}")
        state.log(f"Text prompt: {text_prompt}")
        state.log(f"Config — epochs={cfg.epochs}  batch={cfg.batch_size}  "
                  f"lr={cfg.learning_rate}  freeze={cfg.freeze_backbone}")

        _train_groundingdino_hf(cfg, state, unique_labels, text_prompt)

    except Exception as e:
        state.log(f"Error: {e}\n{traceback.format_exc()}")
    finally:
        state.running = False
        state.log("Training finished.")


# ── Inference ──────────────────────────────────────────────────────────────────

def checkpoint_available() -> dict:
    """Return which trained checkpoints exist on disk."""
    gdino_dir = CHECKPOINTS_DIR / "gdino_hf"
    gdino_ok  = (gdino_dir / "model.safetensors").exists() or \
                (gdino_dir / "pytorch_model.bin").exists()
    yolo_best = CHECKPOINTS_DIR / "yolo" / "run" / "weights" / "best.pt"
    return {
        "gdino_hf":  gdino_ok,
        "yolo":      yolo_best.exists(),
        "yolo_path": str(yolo_best) if yolo_best.exists() else None,
    }


def get_checkpoint_info(model_type: str) -> dict:
    """Return display info for the chosen checkpoint (path, size, files, loaded status)."""
    if model_type == "gdino_hf":
        ckpt_dir = CHECKPOINTS_DIR / "gdino_hf"
        exists   = (ckpt_dir / "model.safetensors").exists() or \
                   (ckpt_dir / "pytorch_model.bin").exists()
        files    = sorted(f.name for f in ckpt_dir.iterdir()) if ckpt_dir.exists() else []
        size_mb  = (sum(f.stat().st_size for f in ckpt_dir.rglob("*") if f.is_file()) / 1e6
                    if ckpt_dir.exists() else 0.0)
        return {
            "path":    str(ckpt_dir),
            "exists":  exists,
            "loaded":  _infer_gdino_model is not None,
            "size_mb": size_mb,
            "files":   files,
        }
    # YOLO
    ckpt = CHECKPOINTS_DIR / "yolo" / "run" / "weights" / "best.pt"
    return {
        "path":    str(ckpt),
        "exists":  ckpt.exists(),
        "loaded":  False,
        "size_mb": ckpt.stat().st_size / 1e6 if ckpt.exists() else 0.0,
        "files":   [ckpt.name] if ckpt.exists() else [],
    }


def get_all_split_labels() -> list[str]:
    """Return sorted unique labels across all split annotation sets."""
    labels: set[str] = set()
    for split in ("train", "val", "test"):
        ann_dir = SPLIT_DIR / split / "annotations"
        if not ann_dir.exists():
            continue
        for p in ann_dir.glob("*.json"):
            for ann in json.loads(p.read_text()).get("annotations", []):
                labels.update(parse_labels(ann.get("category", "")))
    return sorted(labels)


def preprocess_image_bytes(raw) -> bytes:
    """Decode raw bytes/file-like → resized JPEG bytes (PIL pipeline)."""
    data = (raw.getvalue() if hasattr(raw, "getvalue")
            else raw.read() if hasattr(raw, "read")
            else bytes(raw))
    img = Image.open(io.BytesIO(data)).convert("RGB")
    w, h = img.size
    scale = min(800 / min(w, h), 1333 / max(w, h), 1.0)
    if scale < 1.0:
        img = img.resize((round(w * scale), round(h * scale)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


_infer_gdino_model     = None
_infer_gdino_processor = None


def _get_gdino_infer_model():
    """Load fine-tuned GDino checkpoint; returns (model, processor) or (None, None)."""
    global _infer_gdino_model, _infer_gdino_processor
    if _infer_gdino_model is not None:
        return _infer_gdino_model, _infer_gdino_processor
    ckpt_dir = CHECKPOINTS_DIR / "gdino_hf"
    if not ((ckpt_dir / "model.safetensors").exists() or
            (ckpt_dir / "pytorch_model.bin").exists()):
        return None, None
    from transformers import GroundingDinoProcessor, GroundingDinoForObjectDetection
    _infer_gdino_processor = GroundingDinoProcessor.from_pretrained(str(ckpt_dir))
    _infer_gdino_model     = GroundingDinoForObjectDetection.from_pretrained(str(ckpt_dir))
    _infer_gdino_model.eval()
    return _infer_gdino_model, _infer_gdino_processor


def run_gdino_inference(bgr: np.ndarray, prompt: str,
                        box_threshold: float = 0.35,
                        text_threshold: float = 0.25) -> list[dict]:
    """Run fine-tuned GroundingDINO on a BGR image. Returns [{bbox, label, score}]."""
    import torch
    import inspect
    model, processor = _get_gdino_infer_model()
    if model is None:
        return []
    pil  = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    W, H = pil.size
    inputs = processor(images=pil, text=prompt, return_tensors="pt",
                       truncation=True, max_length=model.config.max_text_len)
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)

    # Resolve the correct keyword for the box score threshold (changed across versions)
    sig    = inspect.signature(processor.post_process_grounded_object_detection)
    params = sig.parameters
    box_kw = "threshold" if "threshold" in params else "box_threshold"

    results = processor.post_process_grounded_object_detection(
        outputs, inputs["input_ids"],
        **{box_kw: box_threshold},
        text_threshold=text_threshold,
        target_sizes=[(H, W)],
    )
    dets = []
    if results:
        r = results[0]
        for box, score, label in zip(r.get("boxes", []), r.get("scores", []), r.get("labels", [])):
            x1, y1, x2, y2 = [int(v) for v in box.tolist()]
            dets.append({"bbox": [x1, y1, x2, y2], "label": str(label), "score": float(score)})
    return dets


def run_yolo_inference(bgr: np.ndarray,
                       conf: float = 0.25, iou: float = 0.45) -> list[dict]:
    """Run fine-tuned YOLOv8 checkpoint on a BGR image. Returns [{bbox, label, score}]."""
    ckpt = CHECKPOINTS_DIR / "yolo" / "run" / "weights" / "best.pt"
    if not ckpt.exists():
        return []
    from ultralytics import YOLO
    model   = YOLO(str(ckpt))
    results = model(bgr, conf=conf, iou=iou, verbose=False)
    dets = []
    if results and results[0].boxes:
        names = results[0].names
        for box in results[0].boxes:
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            dets.append({
                "bbox":  [x1, y1, x2, y2],
                "label": names[int(box.cls)],
                "score": float(box.conf),
            })
    return dets


def list_split_images(split: str) -> list[Path]:
    d = SPLIT_DIR / split / "images"
    return sorted(p for p in d.iterdir() if p.suffix.lower() in IMAGE_EXTS) if d.exists() else []


def load_split_bgr(split: str, name: str) -> np.ndarray | None:
    p = SPLIT_DIR / split / "images" / name
    return cv2.imread(str(p)) if p.exists() else None


def load_split_annotation(split: str, name: str) -> dict:
    p = SPLIT_DIR / split / "annotations" / f"{Path(name).stem}.json"
    return json.loads(p.read_text()) if p.exists() else {"image": name, "annotations": []}


def compute_iou(boxA: list, boxB: list) -> float:
    xA = max(boxA[0], boxB[0]);  yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2]);  yB = min(boxA[3], boxB[3])
    inter  = max(0, xB - xA) * max(0, yB - yA)
    areaA  = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB  = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    denom  = areaA + areaB - inter
    return inter / denom if denom > 0 else 0.0


_GT_COLOR  = (0,  200, 80)    # green  – ground truth
_DET_COLOR = (30, 140, 255)   # orange – predictions


def draw_detections(bgr: np.ndarray, detections: list[dict],
                    gt_anns: list[dict] | None = None) -> np.ndarray:
    """Draw GT boxes (green) and predicted detections (orange) on image."""
    out     = bgr.copy()
    overlay = bgr.copy()

    if gt_anns:
        for ann in gt_anns:
            bbox = ann.get("bbox", [])
            if len(bbox) != 4:
                continue
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), _GT_COLOR, -1)
            cv2.rectangle(out,     (x1, y1), (x2, y2), _GT_COLOR, 2)
            labels = parse_labels(ann.get("category", "?")) or ["?"]
            tag    = f"GT:{labels[0]}"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            ly = max(y1 - 4, th + 4)
            cv2.rectangle(out, (x1, ly - th - 3), (x1 + tw + 4, ly + 2), _GT_COLOR, -1)
            cv2.putText(out, tag, (x1 + 2, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)

    for det in detections:
        bbox = det.get("bbox", [])
        if len(bbox) != 4:
            continue
        x1, y1, x2, y2 = map(int, bbox)
        score = det.get("score", 0.0)
        label = det.get("label", "?")
        cv2.rectangle(overlay, (x1, y1), (x2, y2), _DET_COLOR, -1)
        cv2.rectangle(out,     (x1, y1), (x2, y2), _DET_COLOR, 2)
        tag = f"{label} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ly = max(y1 - 4, th + 4)
        cv2.rectangle(out, (x1, ly - th - 3), (x1 + tw + 4, ly + 2), _DET_COLOR, -1)
        cv2.putText(out, tag, (x1 + 2, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.addWeighted(overlay, 0.15, out, 0.85, 0, out)
    return out
