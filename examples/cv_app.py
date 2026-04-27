"""
Example 3 — Computer Vision App
Real-time object detection using camera input + OpenCV + optional YOLO/model.

Falls back gracefully when OpenCV is not installed.

Run:
    uiapp run examples/cv_app.py
"""

from __future__ import annotations
from typing import Any, Optional
import io

# from uiapp import App, ui
from uiapp.app import App
from uiapp import ui


app = App(title="CV Vision Pipeline")


# ── Helpers ────────────────────────────────────────────────────────────────

def _try_import_cv2():
    try:
        import cv2
        return cv2
    except ImportError:
        return None


def _bytes_to_numpy(image_bytes) -> Optional[Any]:
    """Convert camera capture bytes to numpy BGR image."""
    cv2 = _try_import_cv2()
    if cv2 is None:
        return None
    import numpy as np
    buf = np.frombuffer(image_bytes.read(), np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img


def _apply_edge_detection(img, low: int = 50, high: int = 150) -> Any:
    cv2 = _try_import_cv2()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, low, high)
    return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)


def _apply_blur(img, ksize: int = 15) -> Any:
    cv2 = _try_import_cv2()
    ksize = ksize if ksize % 2 == 1 else ksize + 1
    return cv2.GaussianBlur(img, (ksize, ksize), 0)


def _apply_grayscale(img) -> Any:
    cv2 = _try_import_cv2()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _apply_threshold(img, thresh: int = 127) -> Any:
    cv2 = _try_import_cv2()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
    return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)


def _apply_contours(img) -> Any:
    cv2 = _try_import_cv2()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    result = img.copy()
    cv2.drawContours(result, contours, -1, (0, 255, 0), 2)
    return result


def _numpy_to_bytes(img) -> bytes:
    cv2 = _try_import_cv2()
    import numpy as np
    _, buf = cv2.imencode(".jpg", img)
    return buf.tobytes()


FILTERS = {
    "none": lambda img, params: img,
    "edges": lambda img, params: _apply_edge_detection(
        img, low=params.get("edge_low", 50), high=params.get("edge_high", 150)
    ),
    "blur": lambda img, params: _apply_blur(img, ksize=int(params.get("blur_ksize", 15))),
    "grayscale": lambda img, params: _apply_grayscale(img),
    "threshold": lambda img, params: _apply_threshold(img, thresh=int(params.get("threshold", 127))),
    "contours": lambda img, params: _apply_contours(img),
}


# ── Actions ────────────────────────────────────────────────────────────────

@app.action("process_frame")
def process_frame(params, state):
    """Process a captured camera frame with the selected filter."""
    cv2 = _try_import_cv2()
    if cv2 is None:
        state.set("cv_error", "OpenCV (cv2) is not installed. Run: pip install opencv-python")
        return

    raw_image = state.get("_raw_capture")
    if raw_image is None:
        state.set("cv_error", "No image captured. Click the camera first.")
        return

    filter_name = params.get("filter", "none")
    fn = FILTERS.get(filter_name, FILTERS["none"])

    try:
        processed = fn(raw_image, params)
        state.set("processed_image", _numpy_to_bytes(processed))
        state.set("cv_error", None)
        state.set(
            "cv_info",
            f"Filter: {filter_name} | Shape: {processed.shape[1]}×{processed.shape[0]}",
        )
    except Exception as exc:
        state.set("cv_error", f"Processing failed: {exc}")


@app.action("store_capture")
def store_capture(params, state):
    """Store the raw camera bytes as a numpy image in state."""
    raw_bytes = params.get("raw_bytes")
    if raw_bytes is None:
        return
    cv2 = _try_import_cv2()
    if cv2 is None:
        state.set("cv_error", "OpenCV not installed.")
        return
    img = _bytes_to_numpy(raw_bytes)
    if img is not None:
        state.set("_raw_capture", img)
        state.set("capture_ok", True)
        state.set("processed_image", None)


@app.action("clear_cv")
def clear_cv(params, state):
    for key in ["_raw_capture", "processed_image", "cv_error", "cv_info", "capture_ok"]:
        state.delete(key)


# ── Custom widget: parameter panel ────────────────────────────────────────

@app.widget("filter_params")
def filter_params_widget(props, state, renderer):
    """Render filter-specific parameters based on selected filter."""
    filter_name = props.get("filter", "none")
    params = {}
    if filter_name == "edges":
        params["edge_low"] = renderer.slider("Low threshold", key="edge_low", min_value=0, max_value=255, default=50)
        params["edge_high"] = renderer.slider("High threshold", key="edge_high", min_value=0, max_value=255, default=150)
    elif filter_name == "blur":
        params["blur_ksize"] = int(renderer.slider("Blur strength", key="blur_k", min_value=1, max_value=51, default=15))
    elif filter_name == "threshold":
        params["threshold"] = int(renderer.slider("Threshold value", key="thresh_val", min_value=0, max_value=255, default=127))
    return params


# ── Workflow: capture + process ────────────────────────────────────────────

@app.workflow("capture_and_process")
def capture_and_process(params, state):
    """Capture frame from camera bytes already in state and immediately process."""
    raw_bytes = params.get("raw_bytes")
    if raw_bytes:
        cv2 = _try_import_cv2()
        if cv2:
            img = _bytes_to_numpy(raw_bytes)
            if img is not None:
                state.set("_raw_capture", img)

    filter_name = params.get("filter", "none")
    fn = FILTERS.get(filter_name, FILTERS["none"])
    img = state.get("_raw_capture")
    if img is not None:
        try:
            processed = fn(img, params)
            state.set("processed_image", _numpy_to_bytes(processed))
            state.set("cv_info", f"Filter: {filter_name}")
            state.set("cv_error", None)
        except Exception as exc:
            state.set("cv_error", str(exc))


# ── Page ───────────────────────────────────────────────────────────────────

@app.page("/")
def home(state):
    ui.header("👁️ Computer Vision Pipeline")
    ui.text("Capture from camera, apply filters, and inspect results in real time.")

    cv2 = _try_import_cv2()
    if cv2 is None:
        ui.warning(
            "OpenCV is not installed. Install it to enable image processing:\n"
            "```\npip install opencv-python\n```\n"
            "The UI is still functional for demonstration."
        )

    ui.divider()

    # Controls sidebar
    with ui.sidebar():
        ui.header("🎛️ Controls")
        filter_name = ui.selectbox(
            "Filter",
            key="filter_select",
            options=list(FILTERS.keys()),
            default=0,
        )
        filter_params = ui.widget("filter_params", props={"filter": filter_name}, state=state)

    # Main layout: camera | output
    with ui.row([1, 1]) as cols:
        # Left: camera input
        with cols[0]._col_ctx:
            cols[0].text("### 📷 Camera Input")
            capture = cols[0].camera(key="cam_input")

            if capture is not None:
                cols[0].button(
                    "⚡ Process",
                    key="process_btn",
                    callback=lambda: None,  # handled below via direct workflow
                )

        # Right: processed output
        with cols[1]._col_ctx:
            cols[1].text("### 🖼️ Processed Output")
            processed = state.get("processed_image")
            if processed:
                cols[1].image(processed, caption=state.get("cv_info", ""))
            else:
                cols[1].info("Capture an image and click ⚡ Process.")

    # Fire workflow when we have a new capture
    if capture is not None:
        # Read raw bytes and trigger workflow
        raw = capture
        ui.button(
            "🔄 Capture & Process",
            on_click="workflow:capture_and_process",
            params={
                "raw_bytes": raw,
                "filter": filter_name,
                **(filter_params or {}),
            },
            key="capture_process_btn",
        )

    # Error / info
    err = state.get("cv_error")
    if err:
        ui.error(err)

    info = state.get("cv_info")
    if info and not err:
        ui.success(info)

    ui.divider()

    # Stats
    with ui.expander("📊 Frame Statistics"):
        img = state.get("_raw_capture")
        if img is not None:
            h, w = img.shape[:2]
            ui.text(f"**Resolution:** {w} × {h} px")
            ui.text(f"**Channels:** {img.shape[2] if len(img.shape) > 2 else 1}")
            ui.text(f"**dtype:** {img.dtype}")
        else:
            ui.text("No frame captured yet.")

    ui.button("🗑️ Clear", on_click="clear_cv", key="clear_btn")


if __name__ == "__main__":
    app.run()
