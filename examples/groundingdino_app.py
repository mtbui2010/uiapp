"""GroundingDINO labeling and training — UI only."""

from uiapp.app import App
from uiapp import ui
import utils

app = App(title="GroundingDINO Tool")


# ── State helpers ──────────────────────────────────────────────────────────────

def _set_image(state, name, anns=None):
    """Set current image and reset all detection state."""
    state.set("current_image",    name)
    state.set("annotations",      anns if anns is not None else [])
    state.set("pending_bbox",     None)
    state.set("preview_bytes",    None)
    state.set("detect_msg",       None)
    state.set("_last_click",      None)
    state.set("_last_drawn_bbox", None)
    state.set("_bbox_corner1",    None)


def _clear_detection(state, msg=None):
    """Clear pending detection result, optionally keeping a status message."""
    state.set("pending_bbox",   None)
    state.set("preview_bytes",  None)
    state.set("detect_msg",     msg)


# ── Actions ────────────────────────────────────────────────────────────────────

@app.action("save_capture")
def save_capture(params, state):
    raw = params.get("raw_bytes")
    if raw is None:
        return
    _set_image(state, utils.save_camera_image(raw))


@app.action("load_image")
def load_image(params, state):
    name = params.get("name", "")
    if not name:
        _set_image(state, None)
        return
    data = utils.load_annotation(name)
    _set_image(state, name, anns=data.get("annotations", []))


def _run_detect(state, bgr, px: int, py: int, conf: float, iou: float):
    """Run FastSAM point prompt and update state."""
    try:
        bbox, mask = utils.segment_at_point(bgr, px, py, conf=conf, iou=iou)
    except Exception as e:
        _clear_detection(state, msg=f"FastSAM error: {e}")
        return
    if not bbox:
        _clear_detection(state, msg="No object detected here. Try clicking on a different spot.")
        return
    preview = utils.draw_mask(bgr, mask) if mask is not None else bgr
    state.set("pending_bbox",  bbox)
    state.set("preview_bytes", utils.bgr_to_bytes(preview))
    state.set("detect_msg",    f"Object detected at ({px}, {py})")


def _run_detect_box(state, bgr, bbox, conf: float, iou: float):
    """Run FastSAM box prompt and update state."""
    try:
        refined_bbox, mask = utils.segment_in_box(bgr, bbox, conf=conf, iou=iou)
    except Exception as e:
        _clear_detection(state, msg=f"FastSAM error: {e}")
        return
    preview = utils.draw_mask(bgr, mask) if mask is not None else bgr
    state.set("pending_bbox",  refined_bbox)
    state.set("preview_bytes", utils.bgr_to_bytes(preview))
    state.set("detect_msg",    "Object detected in drawn box")


@app.action("add_annotation")
def add_annotation(params, state):
    bbox  = state.get("pending_bbox")
    label = (params.get("label") or "").strip()
    if not bbox or not label:
        return
    anns = list(state.get("annotations", []))
    anns.append({"bbox": bbox, "category": label})
    state.set("annotations", anns)
    _clear_detection(state)
    _persist(state)


@app.action("delete_annotation")
def delete_annotation(params, state):
    idx  = params.get("idx")
    anns = list(state.get("annotations", []))
    if idx is not None and 0 <= idx < len(anns):
        anns.pop(idx)
        state.set("annotations", anns)
        _persist(state)


@app.action("update_label")
def update_label(params, state):
    idx   = params.get("idx")
    label = (params.get("label") or "").strip()
    anns  = list(state.get("annotations", []))
    if idx is not None and 0 <= idx < len(anns) and label:
        anns[idx] = {**anns[idx], "category": label}
        state.set("annotations", anns)
        _persist(state)


def _persist(state):
    name = state.get("current_image")
    if name:
        utils.save_annotation(name, state.get("annotations", []))


@app.action("delete_current_image")
def delete_current_image(params, state):
    name = state.get("current_image")
    if name:
        utils.delete_image(name)
    _set_image(state, None)


@app.action("start_training")
def start_training(params, state):
    cfg = utils.TrainingConfig(
        epochs=int(params.get("epochs", 10)),
        batch_size=int(params.get("batch_size", 4)),
        learning_rate=float(params.get("lr", 1e-4)),
        freeze_backbone=bool(params.get("freeze", True)),
    )
    if not utils.start_training(cfg):
        state.set("train_msg", "Training already running.")


@app.action("stop_training")
def stop_training(params, state):
    utils.stop_training()


@app.action("refresh_logs")
def refresh_logs(params, state):
    pass  # just triggers st.rerun() via the event mechanism


# ── Labeling page ──────────────────────────────────────────────────────────────

def labeling_page(state, source, conf, iou, detect_mode):
    ui.header("🏷️ Labelling Pipeline")

    current = state.get("current_image")
    anns    = state.get("annotations", [])

    if current:
        bgr = utils.load_bgr(current)
        if bgr is None:
            ui.error(f"Image file '{current}' not found.")
            return

        # Stats
        with ui.expander("📊 Frame Statistics"):
            h, w = bgr.shape[:2]
            ui.text(f"**Resolution:** {w} × {h} px")
            ui.text(f"**Channels:** {bgr.shape[2] if len(bgr.shape) > 2 else 1}")
            ui.text(f"**dtype:** {bgr.dtype}")

        # Clear detection state when mode switches
        if state.get("_detect_mode") != detect_mode:
            state.set("_detect_mode", detect_mode)
            _clear_detection(state)
            state.set("_last_click",      None)
            state.set("_last_drawn_bbox", None)
            state.set("_bbox_corner1",    None)

        pending       = state.get("pending_bbox")
        preview_bytes = state.get("preview_bytes")

        if detect_mode == "Draw Box":
            last_drawn = state.get("_last_drawn_bbox")
            corner1    = state.get("_bbox_corner1")

            # Compose display: mask base if detected, then confirmed boxes, markers, drawn box
            base_bgr    = utils.bytes_to_bgr(preview_bytes) if (pending and preview_bytes) else bgr
            display_bgr = utils.draw_boxes(base_bgr, anns)
            if last_drawn:
                display_bgr = utils.draw_pending_box(
                    display_bgr, last_drawn, color=(0, 200, 100), label="detected")
            if corner1:
                display_bgr = utils.draw_point_marker(display_bgr, corner1[0], corner1[1])
            display_bytes = utils.bgr_to_bytes(display_bgr)

            hint = ("🖱️ Click second corner to complete the box"
                    if corner1 else
                    "🖱️ Click first corner of the bounding box")
            ui.text(hint)
            coords     = ui.clickable_image(display_bytes, key="ann_canvas")
            last_click = state.get("_last_click")
            if coords is not None and coords != last_click:
                state.set("_last_click", coords)
                x, y = coords["x"], coords["y"]
                if corner1 is None:
                    state.set("_bbox_corner1", (x, y))
                else:
                    x1 = min(corner1[0], x)
                    y1 = min(corner1[1], y)
                    x2 = max(corner1[0], x)
                    y2 = max(corner1[1], y)
                    if x2 - x1 > 5 and y2 - y1 > 5:
                        new_bbox = [x1, y1, x2, y2]
                        state.set("_last_drawn_bbox", new_bbox)
                        _run_detect_box(state, bgr, new_bbox, conf, iou)
                    state.set("_bbox_corner1", None)
                import streamlit as st
                st.rerun()
        else:
            # Point Click: single frame switches between annotated image and mask preview
            if pending and preview_bytes:
                display_bytes = preview_bytes
                caption = "🟢 Object detected — add a label below  |  click again to re-detect"
            else:
                display_bytes = utils.bgr_to_bytes(utils.draw_boxes(bgr, anns))
                caption = f"{current}  ({bgr.shape[1]}×{bgr.shape[0]})  —  {len(anns)} annotation(s)  |  click object to detect"

            coords     = ui.clickable_image(display_bytes, key="ann_image", caption=caption)
            last_click = state.get("_last_click")
            if coords is not None and coords != last_click:
                state.set("_last_click", coords)
                _run_detect(state, bgr, coords["x"], coords["y"], conf, iou)
                import streamlit as st
                st.rerun()

        msg = state.get("detect_msg")
        if msg:
            ui.text(msg)

        # Pending annotation: show label input
        if pending:
            label = ui.input("Label for detected object", key="new_label_input")
            ui.button("✅ Add Annotation", on_click="add_annotation",
                      params={"label": label}, key="btn_add")
        
        # Image controls
        with ui.row([1, 1]) as ctrl:
            with ui.column(ctrl[0]):
                ui.button("🔄 Change Image", on_click="load_image",
                          params={"name": ""}, key="btn_clear_image")
            with ui.column(ctrl[1]):
                ui.button("🗑️ Delete Image", on_click="delete_current_image",
                          params={}, key="btn_delete_image")

    elif source == "Camera":
        # camera_input uses the WebSocket — works on mobile even with self-signed SSL.
        ui.text("**In-browser capture:**")
        capture = ui.camera(key="cam_input")
        if capture is not None:
            ui.button("💾 Save", on_click="save_capture",
                      params={"raw_bytes": capture}, key="btn_save")

        ui.divider()
        # file_uploader uses HTTP POST — works on desktop and on mobile when
        # selecting from the gallery (take the photo first with the native camera
        # app, then upload here for full resolution).
        ui.text("**Full resolution — take photo with camera app first, then upload from gallery:**")
        upload = ui.file_uploader("📁 Upload photo", key="gallery_upload",
                                  accepted_types=None)
        if upload is not None:
            ui.button("💾 Save Upload", on_click="save_capture",
                      params={"raw_bytes": upload}, key="btn_save_upload")

    else:
        # Existing data picker — auto-loads on selection change, no Load button
        images = utils.list_images()
        if not images:
            ui.warning("No images found in data/images/. Switch to Camera mode to capture one.")
            return
        display = [
            f"{p.name}  [{'annotated' if utils.has_annotation(p.name) else 'unannotated'}]"
            for p in images
        ]
        sel_display = ui.selectbox("Select image", key="img_sel", options=display, default=0)
        sel_idx  = display.index(sel_display) if sel_display in display else 0
        sel_name = images[sel_idx].name

        if sel_name != current:
            data = utils.load_annotation(sel_name)
            _set_image(state, sel_name, anns=data.get("annotations", []))
            import streamlit as st
            st.rerun()

    if not current or not anns:
        return

    # ── Annotation list ────────────────────────────────────────────────────────
    ui.divider()
    ui.header("📋 Annotations", level=3)

    for i, ann in enumerate(anns):
        with ui.row([3, 3, 2]) as row:
            with ui.column(row[0]):
                ui.text(f"**{i+1}.** {ann['category']}")
            with ui.column(row[1]):
                ui.text(str(ann["bbox"]))
            with ui.column(row[2]):
                ui.button("🗑️ Delete", on_click="delete_annotation",
                          params={"idx": i}, key=f"btn_del_{i}")

    # Edit label
    ui.divider()
    options  = [f"{i+1}. {a['category']}" for i, a in enumerate(anns)]
    sel_str  = ui.selectbox("Edit annotation", key="edit_sel", options=options, default=0)
    edit_idx = options.index(sel_str) if sel_str in options else 0
    new_lbl  = ui.input("New label", key="edit_lbl")
    ui.button("✏️ Update Label", on_click="update_label",
              params={"idx": edit_idx, "label": new_lbl}, key="btn_update")


# ── Training page ──────────────────────────────────────────────────────────────

def training_page(state, epochs, batch_size, lr, freeze):
    ui.header("🎓 Training GroundingDINO Pipeline")

    ts = utils.get_training_state()

    if not ts.running:
        msg = state.get("train_msg")
        if msg:
            ui.text(msg)
        ui.button("▶️ Start Training", on_click="start_training",
                  params={"epochs": epochs, "batch_size": batch_size,
                          "lr": lr, "freeze": freeze},
                  key="btn_start")
    else:
        filled = int(ts.progress * 30)
        bar    = "█" * filled + "░" * (30 - filled)
        ui.text(f"**Progress:** `{bar}` {int(ts.progress * 100)}%")
        with ui.row([1, 1]) as cols:
            with ui.column(cols[0]):
                ui.button("⏹ Stop", on_click="stop_training", params={}, key="btn_stop")
            with ui.column(cols[1]):
                ui.button("🔄 Refresh", on_click="refresh_logs", params={}, key="btn_refresh")

    logs = ts.get_logs()
    if logs:
        ui.divider()
        ui.header("📜 Training Logs", level=3)
        ui.text("```\n" + "\n".join(logs[-60:]) + "\n```")


# ── Main page ──────────────────────────────────────────────────────────────────

@app.page("/")
def home(state):
    # Sidebar — labeling + training config
    with ui.sidebar():
        ui.header("🏷️ Labeling Config", level=2)
        source      = ui.selectbox("Source", key="source",
                                   options=["Camera", "Existing Data"], default=0)
        detect_mode = ui.selectbox("Detection Mode", key="detect_mode_sel",
                                   options=["Draw Box", "Point Click"], default=0)
        ui.divider()
        ui.text("**FastSAM**")
        conf = ui.slider("Confidence", key="sam_conf", min_value=0.1, max_value=0.9, default=0.35)
        iou  = ui.slider("IoU",        key="sam_iou",  min_value=0.5, max_value=0.99, default=0.9)

        ui.divider()
        ui.header("🎓 Training Config", level=2)
        epochs = int(ui.slider("Epochs",    key="t_epochs", min_value=1.0,  max_value=100.0, default=10.0))
        batch  =     ui.selectbox("Batch",  key="t_batch",  options=[1, 2, 4, 8, 16], default=2)
        lr     =     ui.selectbox("LR",     key="t_lr",     options=[1e-3, 1e-4, 1e-5], default=1)
        freeze =     ui.checkbox("Freeze backbone", key="t_freeze", default=True)

    # Main tabs
    with ui.tabs(["🏷️ Labeling", "🎓 Training"]) as tab_list:
        with ui.column(tab_list[0]):
            labeling_page(state, source=source, conf=conf, iou=iou, detect_mode=detect_mode)
        with ui.column(tab_list[1]):
            training_page(state, epochs=epochs, batch_size=batch, lr=lr, freeze=freeze)


if __name__ == "__main__":
    app.run()
