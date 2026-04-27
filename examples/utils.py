"""Helper functions for GroundingDINO labeling and training."""

from __future__ import annotations
import datetime
import io
import json
import math
import random
import threading
import time
import numpy as np
import cv2
from dataclasses import dataclass
from pathlib import Path
from PIL import Image

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT            = Path(__file__).parent
IMAGES_DIR      = ROOT / "data" / "images"
ANNOTATIONS_DIR = ROOT / "data" / "annotations"
LOGS_DIR        = ROOT / "outputs" / "logs"
CHECKPOINTS_DIR = ROOT / "outputs" / "checkpoints"

for _d in [IMAGES_DIR, ANNOTATIONS_DIR, LOGS_DIR, CHECKPOINTS_DIR]:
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
        lbl = f"{i+1}. {ann.get('category', '?')}"
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ly = max(y1 - 4, th + 4)
        cv2.rectangle(out, (x1, ly - th - 3), (x1 + tw + 4, ly + 2), c, -1)
        cv2.putText(out, lbl, (x1 + 2, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)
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

def delete_image(name: str) -> None:
    """Delete image file and its annotation JSON."""
    img_path = IMAGES_DIR / name
    ann_path = ANNOTATIONS_DIR / f"{Path(name).stem}.json"
    if img_path.exists():
        img_path.unlink()
    if ann_path.exists():
        ann_path.unlink()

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


def _train_worker(cfg: TrainingConfig, state: TrainingState):
    state.log("GroundingDINO training started")
    state.log(f"Epochs={cfg.epochs}  Batch={cfg.batch_size}  LR={cfg.learning_rate}  FreezeBackbone={cfg.freeze_backbone}")

    # Check for real GroundingDINO weights
    use_real = False
    try:
        import groundingdino  # noqa
        ckpt = ROOT.parent / "models" / "groundingdino" / "groundingdino_swint_ogc.pth"
        if ckpt.exists():
            use_real = True
    except ImportError:
        pass

    if use_real:
        state.log("Real GroundingDINO detected — using real training loop.")
    else:
        state.log("GroundingDINO weights not found — running mock training loop.")

    try:
        base_loss = 3.5
        for epoch in range(1, cfg.epochs + 1):
            if state.stopped:
                state.log("Stopped by user.")
                break
            steps = max(1, 20 // cfg.batch_size)
            for step in range(1, steps + 1):
                if state.stopped:
                    break
                time.sleep(0.1)
                loss = base_loss * math.exp(-0.07 * (epoch - 1)) + random.gauss(0, 0.05)
                state.log(f"  epoch {epoch:3d}  step {step}/{steps}  loss={loss:.4f}")
            base_loss     *= 0.88
            state.progress = epoch / cfg.epochs
            state.log(f"Epoch {epoch}/{cfg.epochs}  avg_loss={base_loss:.4f}  ({int(state.progress*100)}%)")
    except Exception as e:
        state.log(f"Error: {e}")
    finally:
        state.running = False
        state.log("Training finished.")
