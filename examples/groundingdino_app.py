"""GroundingDINO labeling and training — UI only."""

from uiapp.app import App
from uiapp import ui
import utils

app = App(title="GroundingDINO Tool")


# ── State helpers ──────────────────────────────────────────────────────────────

def _set_image(state, name, anns=None):
    """Set current image and reset all detection state."""
    images = utils.list_images()
    names  = [p.name for p in images]
    idx    = names.index(name) if name in names else -1
    state.set("current_image",    name)
    state.set("image_index",      idx)
    state.set("image_count",      len(images))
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
    idx       = params.get("idx", None)
    apply_all = params.get("apply_all", False)
    new_label = (params.get("new_label") or "").strip()
    old_label = (params.get("old_label") or "").strip()

    anns = list(state.get("annotations", []))

    if apply_all:
        if not old_label or not new_label:
            return
        changed = False
        for i, ann in enumerate(anns):
            labels = utils.parse_labels(ann.get("category", ""))
            if old_label in labels:
                updated = [new_label if l == old_label else l for l in labels]
                anns[i] = {**ann, "category": ". ".join(updated) + "."}
                changed = True
        if changed:
            state.set("annotations", anns)
            _persist(state)
    else:
        if idx is not None and 0 <= idx < len(anns) and new_label:
            anns[idx] = {**anns[idx], "category": new_label}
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


def _aug_cfg(params):
    return utils.AugmentConfig(
        flip_h    = bool(params.get("flip_h")),
        flip_v    = bool(params.get("flip_v")),
        rotate_90 = bool(params.get("rot90")),
        rotate_180= bool(params.get("rot180")),
        rotate_270= bool(params.get("rot270")),
        brightness= bool(params.get("brightness")),
        blur      = bool(params.get("blur")),
        noise     = bool(params.get("noise")),
    )


@app.action("do_augment")
def do_augment(params, state):
    r = utils.augment_dataset(_aug_cfg(params))
    state.set("aug_msg",
              f"✅ {r['generated']} images generated  ({r['skipped']} originals skipped — no annotations)")
    state.set("aug_test_bytes", None)


@app.action("do_test_augment")
def do_test_augment(params, state):
    result = utils.test_augmentation(_aug_cfg(params))
    if result is None:
        state.set("aug_msg",       "⚠️ No annotated images found or no methods selected")
        state.set("aug_test_bytes", None)
    else:
        state.set("aug_test_bytes", result)
        state.set("aug_msg",        None)


@app.action("set_test_image")
def set_test_image(params, state):
    raw = params.get("raw_bytes")
    if raw is None:
        return
    img_bytes = utils.preprocess_image_bytes(raw)
    state.set("test_src_img_bytes", img_bytes)
    state.set("test_src_img_name",  "uploaded_image.jpg")
    state.set("test_gt_anns",       [])
    state.set("test_detections",    None)
    state.set("test_result_bytes",  None)
    state.set("test_msg",           None)


@app.action("run_test_inference")
def run_test_inference(params, state):
    img_bytes = state.get("test_src_img_bytes")
    if img_bytes is None:
        state.set("test_msg", "⚠️ No image loaded.")
        return
    model_type  = params.get("model", "gdino_hf")
    prompt      = (params.get("prompt") or "").strip()
    box_conf    = float(params.get("conf", 0.35))
    text_conf   = float(params.get("text_thresh", 0.25))

    bgr = utils.bytes_to_bgr(img_bytes)

    if model_type == "gdino_hf":
        if not prompt:
            state.set("test_msg", "⚠️ Enter a text prompt for GroundingDINO.")
            return
        dets = utils.run_gdino_inference(bgr, prompt,
                                         box_threshold=box_conf,
                                         text_threshold=text_conf)
    else:
        dets = utils.run_yolo_inference(bgr, conf=box_conf, iou=0.45)

    state.set("test_detections",   dets)
    gt_anns = state.get("test_gt_anns", [])
    result  = utils.draw_detections(bgr, dets, gt_anns=gt_anns if gt_anns else None)
    state.set("test_result_bytes", utils.bgr_to_bytes(result))
    state.set("test_msg",          f"✅ {len(dets)} detection(s) found.")


@app.action("do_split")
def do_split(params, state):
    counts = utils.split_dataset(
        train_ratio       = float(params.get("train", 0.7)),
        val_ratio         = float(params.get("val",   0.2)),
        include_augmented = bool(params.get("include_aug", True)),
    )
    state.set("split_msg",
              f"✅ train={counts['train']}  val={counts['val']}  test={counts['test']}")


# ── Labeling page ──────────────────────────────────────────────────────────────

def labeling_page(state, source, conf, iou, detect_mode):
    ui.header("🏷️ Labelling Pipeline")

    current = state.get("current_image")
    anns    = state.get("annotations", [])

    with ui.expander("📊 Annotation Statistics"):
        def _render_stats_col(stats: dict, title: str) -> None:
            n_ann = stats["n_annotated"]
            avg   = stats["total_bboxes"] / n_ann if n_ann else 0
            ui.text(f"**{title}**")
            ui.text(
                f"**{stats['n_images']}** images — "
                f"**{n_ann}** annotated / **{stats['n_unannotated']}** unannotated"
            )
            ui.text(f"**{stats['total_bboxes']}** bboxes — avg **{avg:.1f}** / annotated image")
            label_counts = stats["label_counts"]
            if label_counts:
                ui.divider()
                ui.text("**Label distribution:**")
                max_count = max(label_counts.values())
                BAR = 16
                for lbl, cnt in sorted(label_counts.items(), key=lambda x: -x[1]):
                    filled = max(1, int(cnt / max_count * BAR))
                    bar    = "█" * filled + "░" * (BAR - filled)
                    ui.text(f"`{bar}` **{cnt}**  {lbl}")

        stats_orig = utils.collect_dataset_stats(include_augmented=False)
        stats_aug  = utils.collect_dataset_stats(include_augmented=True)

        with ui.row([1, 1]) as cols:
            with ui.column(cols[0]):
                _render_stats_col(stats_orig, "Original Data")
            with ui.column(cols[1]):
                _render_stats_col(stats_aug, "Original + Augmented")

        # Current-image breakdown
        if current and anns:
            ui.divider()
            cur_labels: dict[str, int] = {}
            for ann in anns:
                for lbl in utils.parse_labels(ann.get("category", "")):
                    cur_labels[lbl] = cur_labels.get(lbl, 0) + 1
            summary = "  ".join(f"{lbl}×{cnt}" for lbl, cnt in sorted(cur_labels.items()))
            ui.text(f"**Current image:** {len(anns)} annotation(s) — {summary}")

    if current:
        bgr = utils.load_bgr(current)
        if bgr is None:
            ui.error(f"Image file '{current}' not found.")
            return

        # Stats
        # with ui.expander("📊 Frame Statistics"):
        # Frame info
        h, w  = bgr.shape[:2]
        idx   = state.get("image_index", -1)
        total = state.get("image_count", 0)
        pos   = f"{idx + 1}/{total}" if idx >= 0 else "?"
        anns = state.get("annotations")


        frame_info = f"[{pos}] {current} ---- ({w}×{h}{'x' + str(bgr.shape[2]) if len(bgr.shape) > 2 else ''})"

        # Select image
        if source == "Camera":
            ui.text(frame_info)
        else:
            images  = utils.list_images()
            options = [f"{i+1}. {p.name}" for i, p in enumerate(images)]
            cur_pos = next((i for i, p in enumerate(images) if p.name == current), 0)
            sel = ui.selectbox(f"{frame_info}", key="img_picker", options=options, default=cur_pos)
            if options:
                sel_name = images[options.index(sel)].name if sel in options else None
                if sel_name and sel_name != current:
                    data = utils.load_annotation(sel_name)
                    _set_image(state, sel_name, anns=data.get("annotations", []))
                    import streamlit as st
                    st.rerun()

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
            label = ui.input("Label for detected object", key="new_label_input",
                             placeholder="water bottle. bottle. water.")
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
        
        # Test augmentation
        aug_test_bytes = state.get("aug_test_bytes")
        if aug_test_bytes:
            with ui.expander("Augmentation preview"):
                ui.image(aug_test_bytes, caption="")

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
    # ui.header("📋 Annotations", level=3)
    with ui.expander("📋 **Annotations**"):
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

    change_all_ann = ui.checkbox("apply all", key="change_all_ann",  default=False)
    if not change_all_ann:
        options  = [f"{i+1}. {a['category']}" for i, a in enumerate(anns)]
        sel_str  = ui.selectbox("**Edit annotation**", key="edit_sel", options=options)
        edit_idx = options.index(sel_str) if sel_str in options else 0
        old_lbl = anns[edit_idx]["category"]
    else:
        old_lbl  = ui.input("Old label", key=f"old_lbl", default="")
        edit_idx = None
        
    new_lbl  = ui.input("New label", key=f"edit_lbl_{edit_idx}", default=old_lbl)

    ui.button("✏️ Update Label", on_click="update_label",
            params={"idx": edit_idx, "old_label": old_lbl, "new_label": new_lbl, "apply_all": change_all_ann}, key="btn_update")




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


# ── Testing page ──────────────────────────────────────────────────────────────

def testing_page(state, model_type, prompt, box_conf, text_conf):
    ui.header("🧪 Testing")

    ckpts = utils.checkpoint_available()

    # ── Source selector ───────────────────────────────────────────────────────
    test_source = ui.selectbox("Input Source", key="test_source",
                               options=["Test Dataset", "Camera", "Upload"], default=0)

    img_bytes = state.get("test_src_img_bytes")
    gt_anns   = state.get("test_gt_anns", [])

    # ── Load image from chosen source ─────────────────────────────────────────
    if test_source == "Test Dataset":
        imgs = utils.list_split_images("test")
        if not imgs:
            ui.warning("No images in test split. Run '✂️ Split Dataset' first.")
        else:
            options  = [p.name for p in imgs]
            sel_name = ui.selectbox("Test image", key="test_img_sel",
                                    options=options, default=0)
            if sel_name and sel_name != state.get("test_src_img_name"):
                bgr  = utils.load_split_bgr("test", sel_name)
                data = utils.load_split_annotation("test", sel_name)
                if bgr is not None:
                    img_bytes = utils.bgr_to_bytes(bgr)
                    gt_anns   = data.get("annotations", [])
                    state.set("test_src_img_bytes", img_bytes)
                    state.set("test_src_img_name",  sel_name)
                    state.set("test_gt_anns",        gt_anns)
                    state.set("test_detections",     None)
                    state.set("test_result_bytes",   None)
                    state.set("test_msg",            None)
                    import streamlit as st
                    st.rerun()

        n_test = len(utils.list_split_images("test"))
        n_gt   = len(gt_anns)
        if n_test:
            ui.text(f"{n_test} images in test split — current image has **{n_gt}** GT annotation(s)")

    elif test_source == "Camera":
        ui.text("**In-browser capture:**")
        capture = ui.camera(key="test_cam")
        if capture is not None:
            ui.button("📸 Use this image", on_click="set_test_image",
                      params={"raw_bytes": capture}, key="btn_test_cam")
        ui.divider()
        ui.text("**Upload from gallery (full resolution):**")
        upload = ui.file_uploader("Upload photo", key="test_gallery",
                                  accepted_types=None)
        if upload is not None:
            ui.button("💾 Use this image", on_click="set_test_image",
                      params={"raw_bytes": upload}, key="btn_test_gallery")

    else:  # Upload
        upload = ui.file_uploader("Upload image", key="test_upload",
                                  accepted_types=None)
        if upload is not None:
            ui.button("📁 Use this image", on_click="set_test_image",
                      params={"raw_bytes": upload}, key="btn_test_upload")

    # ── Image display + inference ─────────────────────────────────────────────
    if img_bytes is None:
        ui.info("Select an image source above to begin testing.")
        return

    result_bytes = state.get("test_result_bytes")
    dets         = state.get("test_detections")

    if result_bytes:
        ui.image(result_bytes, caption="🟠 Predictions   🟢 Ground Truth")
    elif gt_anns:
        bgr     = utils.bytes_to_bgr(img_bytes)
        preview = utils.draw_detections(bgr, [], gt_anns=gt_anns)
        ui.image(utils.bgr_to_bytes(preview),
                 caption=f"{state.get('test_src_img_name', '')}  — GT only (no inference yet)")
    else:
        ui.image(img_bytes, caption=state.get("test_src_img_name", ""))

    # ── Open-vocabulary override (GDino only) ────────────────────────────────
    effective_prompt = prompt
    if model_type == "gdino_hf":
        use_open_vocab = ui.checkbox("🔍 Open-vocabulary query (override trained prompt)",
                                     key="test_open_vocab", default=False)
        if use_open_vocab:
            raw_query = ui.input("Query", key="test_open_query",
                                 placeholder="e.g. red chocolate box")
            q = (raw_query or "").strip()
            if q:
                effective_prompt = q if q.endswith(".") else q + " ."

    # ── Run button ────────────────────────────────────────────────────────────
    can_run = (model_type == "gdino_hf" and ckpts["gdino_hf"]) or \
              (model_type == "yolo"     and ckpts["yolo"])

    if can_run:
        ui.button("▶️ Run Inference", on_click="run_test_inference",
                  params={"model": model_type, "prompt": effective_prompt,
                          "conf": box_conf, "text_thresh": text_conf},
                  key="btn_run_infer")
    else:
        label = "GroundingDINO" if model_type == "gdino_hf" else "YOLO"
        ui.warning(f"No trained {label} checkpoint found. Train a model first.")

    # ── Checkpoint & parameters info ─────────────────────────────────────────
    ck = utils.get_checkpoint_info(model_type)
    with ui.expander("ℹ️ Checkpoint & Parameters"):
        model_label = "GroundingDINO (fine-tuned)" if model_type == "gdino_hf" else "YOLO (fine-tuned)"
        ui.text(f"**Model:** {model_label}")
        ui.text(f"**Path:** `{ck['path']}`")
        if ck["exists"]:
            ui.text(f"**Size:** {ck['size_mb']:.1f} MB")
            ui.text(f"**Files:** {',  '.join(ck['files'])}")
            warm = "🟢 Loaded in memory (warm)" if ck["loaded"] else "🔵 Will load on first run (cold)"
            ui.text(f"**Runtime status:** {warm}")
        else:
            ui.text("⚠️ Checkpoint not found on disk")
        ui.divider()
        ui.text(f"**Effective prompt:** `{effective_prompt or '(none)'}`")
        ui.text(f"**Box confidence:** {box_conf:.2f}   **Text confidence:** {text_conf:.2f}")

    msg = state.get("test_msg")
    if msg:
        ui.text(msg)

    # ── Detection results ─────────────────────────────────────────────────────
    if dets is None:
        return

    ui.divider()
    if not dets:
        ui.text("No objects detected with current thresholds.")
        return

    with ui.expander(f"**{len(dets)} detection(s)**", expanded=True):
        for i, det in enumerate(dets):
            bbox  = det.get("bbox", [])
            label = det.get("label", "?")
            score = det.get("score", 0.0)

            iou_str = ""
            if gt_anns and len(bbox) == 4:
                best_iou = max(
                    (utils.compute_iou(bbox, ann["bbox"])
                     for ann in gt_anns if len(ann.get("bbox", [])) == 4),
                    default=0.0,
                )
                iou_str = f"  IoU={best_iou:.2f}"

            ui.text(f"**{i+1}.** {label}  conf={score:.3f}{iou_str}  {bbox}")

    # Summary metrics when GT is available
    if gt_anns:
        ui.divider()
        matched = sum(
            1 for det in dets
            if len(det.get("bbox", [])) == 4 and any(
                utils.compute_iou(det["bbox"], ann["bbox"]) >= 0.5
                for ann in gt_anns if len(ann.get("bbox", [])) == 4
            )
        )
        precision = matched / len(dets)    if dets    else 0.0
        recall    = matched / len(gt_anns) if gt_anns else 0.0
        ui.text(
            f"**IoU≥0.5 summary**  matched={matched}/{len(dets)} predictions  "
            f"precision={precision:.2f}  recall={recall:.2f} ({matched}/{len(gt_anns)} GT)"
        )


# ── Main page ──────────────────────────────────────────────────────────────────

@app.page("/")
def home(state):
    # Sidebar — labeling + training config
    with ui.sidebar():
        ui.header("🏷️ Labeling Config", level=2)
        source      = ui.selectbox("Source", key="source",
                                   options=["Camera", "Existing Data"], default=1)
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

        ui.divider()
        ui.header("📦 Dataset", level=2)
        ui.text("**Augmentation Methods**")
        with ui.row([1, 1]) as _aug_cols:
            with ui.column(_aug_cols[0]):
                aug_flip_h  = ui.checkbox("Flip H",     key="aug_flip_h",  default=True)
                aug_rot90   = ui.checkbox("Rotate 90°", key="aug_rot90",   default=False)
                aug_rot180  = ui.checkbox("Rotate 180°",key="aug_rot180",  default=False)
                aug_bright  = ui.checkbox("Brightness", key="aug_bright",  default=True)
                aug_noise   = ui.checkbox("Noise",      key="aug_noise",   default=False)
            with ui.column(_aug_cols[1]):
                aug_flip_v  = ui.checkbox("Flip V",     key="aug_flip_v",  default=False)
                aug_rot270  = ui.checkbox("Rotate 270°",key="aug_rot270",  default=False)
                aug_blur    = ui.checkbox("Blur",       key="aug_blur",    default=False)
        _aug_params = {"flip_h": aug_flip_h, "flip_v": aug_flip_v,
                       "rot90": aug_rot90, "rot180": aug_rot180, "rot270": aug_rot270,
                       "brightness": aug_bright, "blur": aug_blur, "noise": aug_noise}
        with ui.row([1, 1]) as _btn_row:
            with ui.column(_btn_row[0]):
                ui.button("⚡ Generate", on_click="do_augment",
                          params=_aug_params, key="btn_augment")
            with ui.column(_btn_row[1]):
                ui.button("🔍 Test", on_click="do_test_augment",
                          params=_aug_params, key="btn_test_augment")
        aug_msg = state.get("aug_msg")
        if aug_msg:
            ui.text(aug_msg)
        # aug_test_bytes = state.get("aug_test_bytes")
        # if aug_test_bytes:
        #     ui.image(aug_test_bytes, caption="Augmentation preview")

        ui.divider()
        ui.text("**Dataset Split**")
        inc_aug    = ui.checkbox("Include augmented", key="split_inc_aug", default=True)
        train_pct  = ui.slider("Train %", key="split_train", min_value=50.0, max_value=90.0, default=70.0)
        val_pct    = ui.slider("Val %",   key="split_val",   min_value=5.0,  max_value=40.0, default=20.0)
        ui.text(f"Test: {max(0.0, 100.0 - train_pct - val_pct):.0f}%")
        ui.button("✂️ Split Dataset", on_click="do_split",
                  params={"train": train_pct / 100, "val": val_pct / 100, "include_aug": inc_aug},
                  key="btn_split")
        split_msg = state.get("split_msg")
        if split_msg:
            ui.text(split_msg)

        ui.divider()
        ui.header("🧪 Testing Config", level=2)
        ckpts = utils.checkpoint_available()
        model_options = []
        if ckpts["gdino_hf"]:
            model_options.append("GroundingDINO (fine-tuned)")
        if ckpts["yolo"]:
            model_options.append("YOLO (fine-tuned)")
        if not model_options:
            model_options = ["GroundingDINO (fine-tuned)", "YOLO (fine-tuned)"]
            ui.text("⚠️ No trained checkpoint yet — train a model first")
        test_model_sel = ui.selectbox("Model", key="test_model_sel",
                                      options=model_options, default=0)
        test_model_key = "gdino_hf" if "Grounding" in test_model_sel else "yolo"

        all_labels     = utils.get_all_split_labels()
        default_prompt = utils.labels_to_prompt(all_labels) if all_labels else ""
        test_prompt    = ui.input("Text Prompt (GDino)", key="test_prompt",
                                  default=default_prompt,
                                  placeholder="object . other object .")
        test_box_conf  = ui.slider("Box Conf",  key="test_box_conf",
                                   min_value=0.1, max_value=0.9, default=0.35)
        test_text_conf = ui.slider("Text Conf", key="test_text_conf",
                                   min_value=0.05, max_value=0.5, default=0.25)

    # Main tabs
    with ui.tabs(["🏷️ Labeling", "🎓 Training", "🧪 Testing"]) as tab_list:
        with ui.column(tab_list[0]):
            labeling_page(state, source=source, conf=conf, iou=iou, detect_mode=detect_mode)
        with ui.column(tab_list[1]):
            training_page(state, epochs=epochs, batch_size=batch, lr=lr, freeze=freeze)
        with ui.column(tab_list[2]):
            testing_page(state, model_type=test_model_key, prompt=test_prompt,
                         box_conf=test_box_conf, text_conf=test_text_conf)


if __name__ == "__main__":
    app.run()
