# GroundingDINO Labeling & Training Tool

An interactive app for building a custom object-detection dataset and fine-tuning a GroundingDINO model — entirely in the browser. No scripts, no command line labeling tools.

```bash
cd examples
uiapp run groundingdino_app.py
```

---

## Table of Contents

1. [What This App Does](#what-this-app-does)
2. [Prerequisites](#prerequisites)
3. [File Layout](#file-layout)
4. [App Layout](#app-layout)
5. [Labeling Workflow](#labeling-workflow)
   - [Step 1 — Get an Image](#step-1--get-an-image)
   - [Step 2 — Detect an Object](#step-2--detect-an-object)
   - [Step 3 — Label & Save](#step-3--label--save)
6. [Detection Modes in Detail](#detection-modes-in-detail)
   - [Point Click Mode](#point-click-mode)
   - [Draw Box Mode](#draw-box-mode)
7. [Annotation Format](#annotation-format)
8. [Training Workflow](#training-workflow)
9. [State Reference](#state-reference)
10. [Utils Reference](#utils-reference)
11. [End-to-End Example](#end-to-end-example)

---

## What This App Does

```
  ┌──────────────────────────────────────────────────────────────┐
  │  Problem: You want to train GroundingDINO on your own data   │
  │                                                              │
  │  Without this tool:                                          │
  │    1. Take photos (phone/camera)                             │
  │    2. Run a labeling tool (LabelImg, CVAT, Roboflow...)      │
  │    3. Export annotations in COCO/VOC format                  │
  │    4. Write a training script                                │
  │    5. Run training, monitor logs                             │
  │                                                              │
  │  With this tool:                                             │
  │    1. Open browser → capture or upload images                │
  │    2. Click an object → FastSAM auto-segments it             │
  │    3. Type a label → saved automatically                     │
  │    4. Click "Start Training" → monitor live in browser       │
  └──────────────────────────────────────────────────────────────┘
```

**Two models work together:**

| Model | Role | When used |
|-------|------|-----------|
| **FastSAM** | Segment anything (fast, no text needed) | During labeling — click to detect boundary |
| **GroundingDINO** | Open-vocabulary object detection (text → bbox) | During training / inference |

FastSAM handles the interactive segmentation so you don't need to draw precise bounding boxes by hand — you just click or roughly box the object and FastSAM finds the exact boundary.

---

## Prerequisites

```bash
pip install "uiapp[cv]"
pip install ultralytics          # provides FastSAM
pip install groundingdino        # optional — needed for real training
```

**Model weights:**

`FastSAM-s.pt` must exist in one of these locations (checked in order):

```
examples/FastSAM-s.pt        ← preferred
../FastSAM-s.pt
FastSAM-s.pt                 ← auto-downloaded if absent (requires internet)
```

GroundingDINO weights (optional — mock training runs without them):

```
models/groundingdino/groundingdino_swint_ogc.pth
```

---

## File Layout

```
examples/
├── groundingdino_app.py     ← UIApp entry point
├── utils.py                 ← All I/O, FastSAM, drawing, training helpers
├── FastSAM-s.pt             ← FastSAM model weights
│
├── data/
│   ├── images/              ← captured / uploaded images (*.jpg, *.png, …)
│   │   ├── capture_20240101_120000.jpg
│   │   └── capture_20240101_120130.jpg
│   │
│   └── annotations/         ← one JSON per image
│       ├── capture_20240101_120000.json
│       └── capture_20240101_120130.json
│
└── outputs/
    ├── logs/                ← training log files
    └── checkpoints/         ← saved model checkpoints
```

Every annotation file matches its image by stem name:
`images/foo.jpg` ↔ `annotations/foo.json`

---

## App Layout

```
  ┌─────────────────┬──────────────────────────────────────────────┐
  │   SIDEBAR        │   MAIN AREA                                 │
  │                  │                                             │
  │  Labeling Config │   [ 🏷️ Labeling ] [ 🎓 Training ]  ← tabs │
  │  ─────────────── │                                             │
  │  Source:         │   Content switches based on active tab      │
  │  ○ Camera        │                                             │
  │  ○ Existing Data │                                             │
  │                  │                                             │
  │  Detection Mode: │                                             │
  │  ○ Draw Box      │                                             │
  │  ○ Point Click   │                                             │
  │                  │                                             │
  │  FastSAM         │                                             │
  │  Confidence 0.35 │                                             │
  │  IoU        0.90 │                                             │
  │  ─────────────── │                                             │
  │  Training Config │                                             │
  │  Epochs    10    │                                             │
  │  Batch      4    │                                             │
  │  LR        1e-4  │                                             │
  │  ☑ Freeze backbone                                             │
  └─────────────────┴──────────────────────────────────────────────┘
```

All config (source, detection mode, FastSAM params, training params) lives in the sidebar and is passed as arguments into the two page-rendering functions. Changing any sidebar control immediately updates the main area on the next rerun.

---

## Labeling Workflow

### Overview

```
  ┌────────────────────────────────────────────────────────────┐
  │                  LABELING WORKFLOW                         │
  │                                                            │
  │  ┌──────────────┐                                          │
  │  │ Step 1       │                                          │
  │  │ Get Image    │ ─── Camera capture ──────────────────┐  │
  │  │              │ ─── Upload from gallery ─────────────┤  │
  │  │              │ ─── Pick from existing images ───────┤  │
  │  └──────┬───────┘                                      │  │
  │         │ image in state["current_image"]              │  │
  │  ┌──────▼───────┐     ┌──────────────────────────────┐ │  │
  │  │ Step 2       │     │ FastSAM                      │ │  │
  │  │ Detect       │────▶│                              │ │  │
  │  │ Object       │     │ point_prompt(x, y)           │ │  │
  │  │              │ OR  │ box_prompt(x1,y1,x2,y2)      │ │  │
  │  │ click/draw   │     │                              │ │  │
  │  └──────┬───────┘     │ → mask (bool array)         │ │  │
  │         │             │ → bbox [x1,y1,x2,y2]        │ │  │
  │         │             └──────────────────────────────┘ │  │
  │         │ bbox in state["pending_bbox"]                 │  │
  │         │ mask preview in state["preview_bytes"]        │  │
  │  ┌──────▼───────┐                                      │  │
  │  │ Step 3       │                                      │  │
  │  │ Label & Save │  Type label → click "Add Annotation" │  │
  │  │              │  → appended to state["annotations"]  │  │
  │  │              │  → written to annotations/*.json     │  │
  │  └──────────────┘                                      │  │
  └────────────────────────────────────────────────────────────┘
```

### Step 1 — Get an Image

Three source modes, selected in the sidebar:

**Camera** (mobile-friendly):

```
  ┌─────────────────────────────────────────────────┐
  │  In-browser capture (WebSocket):               │
  │  [ Camera widget — live preview ]              │
  │  [ 💾 Save ]                                   │
  │                                                 │
  │  Full resolution (HTTP POST upload):           │
  │  [ 📁 Upload photo ]                           │
  │  [ 💾 Save Upload ]                            │
  └─────────────────────────────────────────────────┘
```

Saved image path:  `data/images/capture_YYYYMMDD_HHMMSS.jpg`
Images are auto-resized: shortest side ≤ 800px, longest side ≤ 1333px (LANCZOS).

**Existing Data**:

```
  Select image  [ capture_20240101_120000.jpg [annotated] ▼ ]
```

Selecting a different image immediately loads it with its saved annotations (no "Load" button needed — selection change triggers `st.rerun()`).

Action that wires capture to state:

```python
@app.action("save_capture")
def save_capture(params, state):
    name = utils.save_camera_image(params["raw_bytes"])
    _set_image(state, name)          # clears all detection state for fresh start
```

---

### Step 2 — Detect an Object

This is where FastSAM runs. See [Detection Modes in Detail](#detection-modes-in-detail) for the full flow.

After detection succeeds:

```
  state["pending_bbox"]   = [x1, y1, x2, y2]   ← the detected bounding box
  state["preview_bytes"]  = <JPEG bytes>         ← image with green mask overlay
  state["detect_msg"]     = "Object detected at (x, y)"
```

The displayed image switches from the annotated view to the mask preview automatically.

---

### Step 3 — Label & Save

Once `pending_bbox` is set, the label input and button appear:

```
  Label for detected object: [ _______________ ]
  [ ✅ Add Annotation ]
```

Clicking "Add Annotation":

```python
@app.action("add_annotation")
def add_annotation(params, state):
    bbox  = state.get("pending_bbox")
    label = params["label"].strip()
    anns  = list(state.get("annotations", []))
    anns.append({"bbox": bbox, "category": label})
    state.set("annotations", anns)
    _clear_detection(state)          # clear pending state
    _persist(state)                  # write annotations/*.json
```

`_persist` always writes immediately — there is no separate "Save" button.

The annotation list below the image updates instantly:

```
  📋 Annotations
  ┌─────────────────────────────────────────────────┐
  │  1.  cat      [42, 80, 310, 420]   [ 🗑️ Delete ]│
  │  2.  person   [5, 10, 200, 600]    [ 🗑️ Delete ]│
  └─────────────────────────────────────────────────┘
  Edit annotation  [ 1. cat ▼ ]
  New label        [ _____________ ]
  [ ✏️ Update Label ]
```

---

## Detection Modes in Detail

### Point Click Mode

```
  USER ACTION                    APP RESPONSE
  ──────────────────────────     ──────────────────────────────────────
  Opens image (no pending)  →   Shows annotated image
                                 Caption: "click object to detect"

  Clicks at (px, py)        →   coords = ui.clickable_image(...)
                                 coords != last_click  →  new click

                                 _run_detect(bgr, px, py, conf, iou)
                                   FastSAM.point_prompt([[px, py]])
                                   → mask (bool array H×W)
                                   → bbox = bounding rect of mask pixels
                                   state["pending_bbox"]  = bbox
                                   state["preview_bytes"] = draw_mask(bgr, mask)
                                 st.rerun()

  Sees green mask overlay   →   Shows preview image
                                 Caption: "Object detected — add label below"
                                 Label input + "✅ Add Annotation" appear

  Types "cat", clicks Add   →   add_annotation() appends {"bbox":…, "category":"cat"}
                                 Writes annotations/image.json
                                 Clears pending state
                                 st.rerun() → back to annotated view
```

**Coordinate system:** `ui.clickable_image` returns pixel coordinates in the **original image space** (not display/CSS pixels). FastSAM receives exact pixel indices.

**Duplicate click guard:** `state["_last_click"]` stores the previous `coords` dict. The detection only runs when `coords != last_click`, preventing re-triggering on reruns.

---

### Draw Box Mode

Two-click workflow — first click sets corner 1, second click completes the box:

```
  Click 1                        Click 2
  ─────────────────────────      ─────────────────────────────────────
  state["_bbox_corner1"] = None  state["_bbox_corner1"] = (x1, y1)

  User clicks at (x1, y1)   →   state["_bbox_corner1"] = (x1, y1)
                                 crosshair marker drawn at (x1, y1)
                                 Hint: "Click second corner"
                                 st.rerun()

  User clicks at (x2, y2)   →   if box large enough (w>5, h>5):
                                     bbox = [min(x1,x2), min(y1,y2),
                                             max(x1,x2), max(y1,y2)]
                                     state["_last_drawn_bbox"] = bbox
                                     _run_detect_box(bgr, bbox, conf, iou)
                                       FastSAM.box_prompt(bboxes=[bbox])
                                       → refined mask within drawn box
                                       → refined bbox from mask pixels
                                     state["_bbox_corner1"] = None
                                 st.rerun()
```

**Visual feedback during draw:**

```
  After click 1:
  ┌────────────────────────────────────┐
  │                                    │
  │    ✛  ← crosshair at corner1      │
  │                                    │
  │  existing [annotated] boxes shown  │
  └────────────────────────────────────┘
  Hint: "🖱️ Click second corner to complete the box"

  After click 2 (FastSAM run):
  ┌────────────────────────────────────┐
  │                                    │
  │  ┌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌┐   │
  │  ╎  green mask overlay       ╎   │
  │  ╎  dashed box = FastSAM     ╎   │
  │  ╎  refined bbox             ╎   │
  │  └╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌┘   │
  │                                    │
  └────────────────────────────────────┘
  Label input + "✅ Add Annotation" appear
```

**Mode switch guard:** switching between "Point Click" and "Draw Box" in the sidebar calls `_clear_detection()` and resets all click state so no stale coordinates carry over.

---

## Annotation Format

Each image gets one JSON file in `data/annotations/`:

```json
{
  "image": "capture_20240101_120000.jpg",
  "annotations": [
    {
      "bbox": [42, 80, 310, 420],
      "category": "cat"
    },
    {
      "bbox": [5, 10, 200, 600],
      "category": "person"
    }
  ]
}
```

`bbox` format: `[x1, y1, x2, y2]` in **pixel coordinates** of the saved image (after resize).

This is a minimal schema. For GroundingDINO training, a loader would convert it to COCO format or whatever the training script expects.

---

## Training Workflow

```
  Sidebar config        →   epochs, batch_size, lr, freeze_backbone
       │
       │ click "▶️ Start Training"
       ▼
  start_training(cfg)
       │
       ├── if already running: state["train_msg"] = "already running"
       │
       └── else:
           _training = TrainingState()      ← fresh state object
           Thread(target=_train_worker).start()   ← background thread
                │
                ├── checks for real GroundingDINO weights
                │   (groundingdino package + .pth file)
                │
                ├── Real weights found  →  real training loop
                │
                └── Not found  →  mock training loop (simulates loss curve)
                    for each epoch:
                        for each step:
                            time.sleep(0.1)
                            log loss
                        update progress (0.0 → 1.0)
```

**Training tab UI:**

```
  While NOT running:                 While running:
  ┌──────────────────────┐          ┌─────────────────────────────────────┐
  │                      │          │ Progress:                           │
  │  [ ▶️ Start Training ]│          │ ████████████░░░░░░░░░░░░░░░░  42%  │
  │                      │          │                                     │
  └──────────────────────┘          │  [ ⏹ Stop ]  [ 🔄 Refresh ]       │
                                    │                                     │
                                    │ 📜 Training Logs                    │
                                    │ [10:32:01] GroundingDINO started    │
                                    │ [10:32:01] Epochs=10 Batch=4 LR=…  │
                                    │ [10:32:01]   epoch   1 step 1/5    │
                                    │             loss=3.4821             │
                                    │ ...                                 │
                                    └─────────────────────────────────────┘
```

**Refresh:** clicking "🔄 Refresh" fires the `refresh_logs` action which does nothing except trigger a rerun — a clean pattern for polling a background thread without timers.

**Thread safety:** `TrainingState` uses a `threading.Lock` for all log list access, since the training thread writes and the UI thread reads on every rerun.

**Progress bar** is rendered as an ASCII block string:

```python
filled = int(ts.progress * 30)        # 30 chars wide
bar    = "█" * filled + "░" * (30 - filled)
ui.text(f"**Progress:** `{bar}` {int(ts.progress * 100)}%")
```

---

## State Reference

All state keys used by the app and their meaning:

| Key | Type | Set by | Meaning |
|-----|------|--------|---------|
| `current_image` | `str \| None` | `_set_image` | Filename of the loaded image |
| `annotations` | `list[dict]` | `_set_image`, `add_annotation`, `delete_annotation`, `update_label` | All confirmed annotations for current image |
| `pending_bbox` | `list[int] \| None` | `_run_detect*` | Detected bbox awaiting a label |
| `preview_bytes` | `bytes \| None` | `_run_detect*` | JPEG of image with green mask overlay |
| `detect_msg` | `str \| None` | `_run_detect*`, `_clear_detection` | Status message shown below image |
| `_last_click` | `dict \| None` | labeling_page | Last `{x,y}` from clickable_image (dedup guard) |
| `_bbox_corner1` | `tuple \| None` | labeling_page | First corner in Draw Box mode |
| `_last_drawn_bbox` | `list[int] \| None` | labeling_page | The box drawn by user (shown as dashed rect) |
| `_detect_mode` | `str` | labeling_page | Tracks mode to detect sidebar switch |
| `train_msg` | `str \| None` | `start_training` | "already running" message |

**State lifecycle per image:**

```
  load_image() / save_capture()
       │
       └── _set_image(state, name)
               current_image    = name
               annotations      = loaded from JSON (or [])
               pending_bbox     = None
               preview_bytes    = None
               detect_msg       = None
               _last_click      = None
               _last_drawn_bbox = None
               _bbox_corner1    = None
```

Calling `_set_image` is the only safe way to switch images — it guarantees no stale detection state leaks from the previous image.

---

## Utils Reference

Key functions in `utils.py` and what they do:

### Image I/O

| Function | Description |
|----------|-------------|
| `list_images()` | Returns sorted `list[Path]` from `data/images/` |
| `load_bgr(name)` | Reads image as OpenCV BGR ndarray |
| `save_camera_image(raw)` | Decodes bytes/file → resizes → saves JPEG → returns filename |
| `bgr_to_bytes(bgr)` | BGR ndarray → JPEG bytes (for display) |
| `bytes_to_bgr(data)` | JPEG bytes → BGR ndarray (for processing) |

### Drawing (all return a new ndarray, never modify in place)

| Function | Description |
|----------|-------------|
| `draw_boxes(bgr, anns)` | Draws all confirmed annotation boxes with colored labels |
| `draw_mask(bgr, mask)` | Blends green overlay on the segmented region |
| `draw_pending_box(bgr, bbox)` | Draws a dashed rectangle (drawn or detected box) |
| `draw_point_marker(bgr, x, y)` | Draws a crosshair + circle at corner1 |

### FastSAM

| Function | Input | Output |
|----------|-------|--------|
| `segment_at_point(bgr, x, y, conf, iou)` | Image + click coord | `(bbox, mask)` or `([], None)` |
| `segment_in_box(bgr, bbox, conf, iou)` | Image + rough bbox | `(refined_bbox, mask)` or `(input_bbox, None)` |

Both functions lazy-load FastSAM on first call (`_get_fastsam()`). The model is cached in a module-level global.

FastSAM confidence and IoU thresholds:

```
  conf (0.1–0.9, default 0.35):
    Higher = more confident detections only.
    Lower  = more detections, more false positives.
    Tip: lower if FastSAM misses objects; raise if too noisy.

  iou  (0.5–0.99, default 0.90):
    Controls mask overlap filtering (NMS).
    Higher = more distinct masks, fewer merged objects.
```

### Annotation I/O

| Function | Description |
|----------|-------------|
| `load_annotation(name)` | Reads JSON or returns `{"image": name, "annotations": []}` |
| `save_annotation(name, anns)` | Writes annotations to `data/annotations/<stem>.json` |
| `has_annotation(name)` | True if JSON exists and has ≥1 annotation |
| `delete_image(name)` | Removes image + annotation JSON |

### Training

| Function | Description |
|----------|-------------|
| `start_training(cfg)` | Spawns background thread; returns False if already running |
| `stop_training()` | Sets `stopped=True` on the shared `TrainingState` |
| `get_training_state()` | Returns the global `TrainingState` instance |

---

## End-to-End Example

Here is a complete walkthrough of labeling one image and training:

```
  1. Open browser at http://localhost:8501

  2. Sidebar: Source = "Camera", Mode = "Point Click"

  3. Labeling tab:
     - Point camera at your subject
     - Click "💾 Save"
     → capture_20240101_120000.jpg appears in data/images/

  4. Sidebar: Source switches to "Existing Data" automatically
     (or select "Existing Data" manually)
     - Select "capture_20240101_120000.jpg [unannotated]"
     → image loads in main area

  5. Click on a cat in the image
     → FastSAM runs (point prompt at click coords)
     → green mask appears over the cat
     → "Object detected at (142, 220)" shown

  6. Type "cat" in label field
     - Click "✅ Add Annotation"
     → data/annotations/capture_20240101_120000.json written:
        {"image": "...", "annotations": [{"bbox": [80,150,300,400], "category": "cat"}]}
     → annotation list shows "1. cat  [80, 150, 300, 400]"

  7. Click another object (e.g. a chair)
     → FastSAM segments chair
     → Type "chair", click Add
     → JSON updated with second annotation

  8. Switch to Training tab (sidebar still visible):
     - Epochs: 10, Batch: 4, LR: 1e-4, ☑ Freeze backbone
     - Click "▶️ Start Training"
     → background thread starts
     → progress bar and log stream appear
     → click "🔄 Refresh" periodically to see new log lines

  9. When done: logs show "Training finished."
     → checkpoints saved to outputs/checkpoints/
```

---

## Tips

**FastSAM misses the object:**
- Lower the Confidence slider (try 0.2)
- Make sure you click *inside* the object, not on its edge
- Try Draw Box mode instead — the box prompt is more robust for small objects

**FastSAM detects the wrong object:**
- Raise the Confidence slider
- In Draw Box mode, draw a tighter box around the target

**Images are too large / slow:**
- `save_camera_image` auto-resizes to max 800×1333. For existing uploads, resize manually before importing.

**Training is just mock (no real GroundingDINO):**
- Install `groundingdino` package and place `groundingdino_swint_ogc.pth` under `models/groundingdino/`
- The worker auto-detects and switches to the real training loop
