"""
StreamlitRenderer — translates Renderer interface calls to Streamlit widgets.
All Streamlit imports are scoped here; user code never imports streamlit.
"""

from __future__ import annotations
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List, Optional
import logging

from .base import Renderer

logger = logging.getLogger(__name__)


class StreamlitRenderer(Renderer):
    """
    Renders UI via Streamlit. Manages layout context stack internally
    so nested row/column/expander/sidebar calls work correctly.
    """

    def __init__(self):
        import streamlit as st
        self._st = st
        self._ctx_stack: list = []  # stack of active streamlit context managers

    # ── Internal helpers ───────────────────────────────────────────────────

    def _st_target(self):
        """Return the current active Streamlit target (column, expander, etc)."""
        if self._ctx_stack:
            return self._ctx_stack[-1]
        return self._st

    def _write(self, fn_name: str, *args, **kwargs):
        target = self._st_target()
        return getattr(target, fn_name)(*args, **kwargs)

    # ── Text & Display ─────────────────────────────────────────────────────

    def text(self, value: str, **kwargs) -> None:
        if value is None:
            return
        self._write("markdown", str(value), **kwargs)

    def header(self, value: str, level: int = 1, **kwargs) -> None:
        prefix = "#" * max(1, min(level, 6))
        self._write("markdown", f"{prefix} {value}")

    def subheader(self, value: str, **kwargs) -> None:
        self._write("subheader", value, **kwargs)

    def code(self, value: str, language: str = "python", **kwargs) -> None:
        self._write("code", value, language=language, **kwargs)

    def divider(self, **kwargs) -> None:
        self._write("divider")

    # ── Inputs ─────────────────────────────────────────────────────────────

    def input(self, label: str, key: str, default: str = "", **kwargs) -> str:
        return self._write("text_input", label, value=default, key=key, **kwargs) or ""

    def textarea(self, label: str, key: str, default: str = "", **kwargs) -> str:
        return self._write("text_area", label, value=default, key=key, **kwargs) or ""

    def number_input(
        self,
        label: str,
        key: str,
        default: float = 0.0,
        min_value: Optional[float] = None,
        max_value: Optional[float] = None,
        **kwargs,
    ) -> float:
        kw = dict(value=default, key=key)
        if min_value is not None:
            kw["min_value"] = min_value
        if max_value is not None:
            kw["max_value"] = max_value
        kw.update(kwargs)
        return self._write("number_input", label, **kw)

    def slider(
        self,
        label: str,
        key: str,
        min_value: float = 0.0,
        max_value: float = 100.0,
        default: float = 50.0,
        **kwargs,
    ) -> float:
        return self._write(
            "slider", label,
            min_value=min_value,
            max_value=max_value,
            value=default,
            key=key,
            **kwargs,
        )

    def checkbox(self, label: str, key: str, default: bool = False, **kwargs) -> bool:
        return self._write("checkbox", label, value=default, key=key, **kwargs)

    def selectbox(
        self,
        label: str,
        key: str,
        options: List[Any],
        default: int = 0,
        **kwargs,
    ) -> Any:
        return self._write("selectbox", label, options=options, index=default, key=key, **kwargs)

    def file_uploader(
        self, label: str, key: str, accepted_types: Optional[List[str]] = None, **kwargs
    ) -> Any:
        kw = dict(key=key)
        if accepted_types:
            kw["type"] = accepted_types
        kw.update(kwargs)
        return self._write("file_uploader", label, **kw)

    # ── Actions ────────────────────────────────────────────────────────────

    def button(
        self,
        label: str,
        key: str,
        callback: Callable[[], None],
        variant: str = "primary",
        **kwargs,
    ) -> bool:
        clicked = self._write("button", label, key=key, type=variant, **kwargs)
        if clicked:
            callback()
        return bool(clicked)

    # ── Media ──────────────────────────────────────────────────────────────

    def image(
        self,
        data: Any,
        caption: str = "",
        width: Optional[int] = None,
        **kwargs,
    ) -> None:
        if data is None:
            return
        kw = {}
        if caption:
            kw["caption"] = caption
        if width:
            kw["width"] = width
        kw.update(kwargs)
        self._write("image", data, **kw)

    def camera(self, key: str, **kwargs) -> Any:
        return self._write("camera_input", "📷 Camera", key=key, **kwargs)

    def clickable_image(self, data: Any, key: str, caption: str = "", **kwargs) -> Optional[dict]:
        """Render an image; return {"x": int, "y": int} of the last click or None."""
        import io
        import numpy as np
        from PIL import Image as _PIL

        # Normalise to PIL image for streamlit_image_coordinates
        if isinstance(data, bytes):
            img = _PIL.open(io.BytesIO(data))
        elif isinstance(data, np.ndarray):
            img = _PIL.fromarray(data)
        else:
            img = data

        try:
            from streamlit_image_coordinates import streamlit_image_coordinates as _sic
            coords = _sic(img, key=key)
            return coords  # {"x": int, "y": int} or None
        except ImportError:
            # Graceful fallback: just display the image, no click support
            self._write("image", img, caption=caption or "Click detection unavailable — pip install streamlit-image-coordinates")
            return None

    def drawable_canvas(self, data: Any, key: str, caption: str = "", **kwargs) -> Optional[dict]:
        """Render a rectangle-drawing canvas; return {"bbox": [x1,y1,x2,y2]} or None."""
        import io
        import base64
        import numpy as np
        from PIL import Image as _PIL

        if isinstance(data, bytes):
            img = _PIL.open(io.BytesIO(data))
        elif isinstance(data, np.ndarray):
            img = _PIL.fromarray(data)
        else:
            img = data

        w, h = img.size

        # streamlit-drawable-canvas calls st_image.image_to_url which was removed
        # in Streamlit ≥1.33. Patch it back as a base64 data-URL converter.
        import streamlit.elements.image as _st_image
        if not hasattr(_st_image, "image_to_url"):
            def _image_to_url(image, width, clamp, channels, output_format, image_id):
                buf = io.BytesIO()
                fmt = (output_format or "PNG").upper()
                if not isinstance(image, _PIL.Image):
                    image = _PIL.fromarray(image)
                image.save(buf, format=fmt)
                b64 = base64.b64encode(buf.getvalue()).decode()
                mime = "image/jpeg" if fmt == "JPEG" else "image/png"
                return f"data:{mime};base64,{b64}"
            _st_image.image_to_url = _image_to_url

        try:
            from streamlit_drawable_canvas import st_canvas
            result = st_canvas(
                fill_color="rgba(0, 212, 170, 0.15)",
                stroke_width=2,
                stroke_color="#00d4aa",
                background_image=img,
                update_streamlit=True,
                height=h,
                width=w,
                drawing_mode="rect",
                key=key,
            )
            if result is not None and result.json_data:
                objects = result.json_data.get("objects", [])
                if objects:
                    obj = objects[-1]
                    if obj.get("type") == "rect":
                        sx = obj.get("scaleX", 1)
                        sy = obj.get("scaleY", 1)
                        x1 = int(obj["left"])
                        y1 = int(obj["top"])
                        x2 = int(obj["left"] + obj["width"] * sx)
                        y2 = int(obj["top"] + obj["height"] * sy)
                        if x2 > x1 and y2 > y1:
                            return {"bbox": [x1, y1, x2, y2]}
            return None
        except ImportError:
            self._write("image", img, caption=caption or "Box drawing unavailable — pip install streamlit-drawable-canvas")
            return None

    def video(self, data: Any, **kwargs) -> None:
        if data is not None:
            self._write("video", data, **kwargs)

    # ── Feedback ───────────────────────────────────────────────────────────

    def success(self, message: str, **kwargs) -> None:
        self._write("success", message, **kwargs)

    def error(self, message: str, **kwargs) -> None:
        self._write("error", message, **kwargs)

    def warning(self, message: str, **kwargs) -> None:
        self._write("warning", message, **kwargs)

    def info(self, message: str, **kwargs) -> None:
        self._write("info", message, **kwargs)

    @contextmanager
    def spinner(self, message: str = "Processing…"):
        with self._st.spinner(message):
            yield

    # ── Layout ─────────────────────────────────────────────────────────────

    def start_row(self, weights: Optional[List[int]] = None, **kwargs) -> List["StreamlitColumnRenderer"]:
        weights = weights or [1]
        st_cols = self._st_target().columns(weights, **kwargs)
        col_renderers = [StreamlitColumnRenderer(col) for col in st_cols]
        # Store the renderers so they can be used by the context manager
        self._ctx_stack.append(_RowMarker(col_renderers))
        return col_renderers

    def end_row(self) -> None:
        if self._ctx_stack and isinstance(self._ctx_stack[-1], _RowMarker):
            self._ctx_stack.pop()

    def start_column(self, weight: int = 1, **kwargs) -> None:
        pass  # columns are started implicitly via start_row

    def end_column(self) -> None:
        pass

    def start_expander(self, label: str, expanded: bool = False, **kwargs) -> None:
        expander = self._st_target().expander(label, expanded=expanded, **kwargs)
        expander.__enter__()
        self._ctx_stack.append(expander)

    def end_expander(self) -> None:
        if self._ctx_stack:
            ctx = self._ctx_stack.pop()
            ctx.__exit__(None, None, None)

    def start_sidebar(self, **kwargs) -> None:
        self._st.sidebar.__enter__()
        self._ctx_stack.append(self._st.sidebar)

    def end_sidebar(self) -> None:
        if self._ctx_stack:
            ctx = self._ctx_stack.pop()
            if hasattr(ctx, "__exit__"):
                ctx.__exit__(None, None, None)

    def start_tabs(self, labels: List[str], **kwargs) -> List["StreamlitColumnRenderer"]:
        st_tabs = self._st_target().tabs(labels)
        tab_renderers = [StreamlitColumnRenderer(tab) for tab in st_tabs]
        self._ctx_stack.append(_TabMarker(tab_renderers, st_tabs))
        return tab_renderers

    def end_tabs(self) -> None:
        if self._ctx_stack and isinstance(self._ctx_stack[-1], _TabMarker):
            self._ctx_stack.pop()

    # ── Lifecycle ──────────────────────────────────────────────────────────

    def setup(self, title: str = "UIApp", **kwargs) -> None:
        self._st.set_page_config(page_title=title, layout="wide", **kwargs)


class StreamlitColumnRenderer(StreamlitRenderer):
    """A renderer scoped to a specific Streamlit column or tab."""

    def __init__(self, col_ctx):
        import streamlit as st
        self._st = st
        self._ctx_stack = []
        self._col_ctx = col_ctx

    def _st_target(self):
        if self._ctx_stack:
            return self._ctx_stack[-1]
        return self._col_ctx


class _RowMarker:
    """Sentinel pushed onto context stack to mark an active row."""
    def __init__(self, col_renderers):
        self.col_renderers = col_renderers


class _TabMarker:
    """Sentinel pushed onto context stack to mark active tabs."""
    def __init__(self, tab_renderers, raw_tabs):
        self.tab_renderers = tab_renderers
        self.raw_tabs = raw_tabs
