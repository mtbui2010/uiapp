"""
UI DSL — the public-facing API that users write against.
All methods forward to the currently active Renderer.
The renderer is set by the App before page rendering begins.
"""

from __future__ import annotations
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from .renderer.base import Renderer
    from .core.events import EventBus, Event


class _UIContext:
    """
    Thread-local-like holder for the active renderer + event bus.
    Set by the App runtime before each page render.
    """

    def __init__(self):
        self._renderer: Optional["Renderer"] = None
        self._bus: Optional["EventBus"] = None

    def configure(self, renderer: "Renderer", bus: "EventBus") -> None:
        self._renderer = renderer
        self._bus = bus

    @property
    def renderer(self) -> "Renderer":
        if self._renderer is None:
            raise RuntimeError(
                "No renderer active. Are you calling ui.* inside a @app.page function?"
            )
        return self._renderer

    @property
    def bus(self) -> "EventBus":
        if self._bus is None:
            raise RuntimeError("No event bus active.")
        return self._bus


_ctx = _UIContext()


# ── Public helper to configure context (called by App) ─────────────────────

def _configure(renderer: "Renderer", bus: "EventBus") -> None:
    _ctx.configure(renderer, bus)


# ── Text & Display ──────────────────────────────────────────────────────────

def text(value: str, **kwargs) -> None:
    """Render markdown / text."""
    if value is not None:
        _ctx.renderer.text(str(value), **kwargs)


def header(value: str, level: int = 1, **kwargs) -> None:
    """Render a heading (level 1–6)."""
    _ctx.renderer.header(value, level=level, **kwargs)


def subheader(value: str, **kwargs) -> None:
    _ctx.renderer.subheader(value, **kwargs)


def code(value: str, language: str = "python", **kwargs) -> None:
    _ctx.renderer.code(value, language=language, **kwargs)


def divider(**kwargs) -> None:
    _ctx.renderer.divider(**kwargs)


# ── Inputs ──────────────────────────────────────────────────────────────────

def input(label: str, key: str, default: str = "", **kwargs) -> str:
    """Text input widget. Returns current value."""
    return _ctx.renderer.input(label, key=key, default=default, **kwargs)


def textarea(label: str, key: str, default: str = "", **kwargs) -> str:
    return _ctx.renderer.textarea(label, key=key, default=default, **kwargs)


def number_input(
    label: str,
    key: str,
    default: float = 0.0,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
    **kwargs,
) -> float:
    return _ctx.renderer.number_input(
        label, key=key, default=default,
        min_value=min_value, max_value=max_value, **kwargs
    )


def slider(
    label: str,
    key: str,
    min_value: float = 0.0,
    max_value: float = 100.0,
    default: float = 50.0,
    **kwargs,
) -> float:
    return _ctx.renderer.slider(
        label, key=key,
        min_value=min_value, max_value=max_value,
        default=default, **kwargs
    )


def checkbox(label: str, key: str, default: bool = False, **kwargs) -> bool:
    return _ctx.renderer.checkbox(label, key=key, default=default, **kwargs)


def selectbox(
    label: str,
    key: str,
    options: List[Any],
    default: int = 0,
    **kwargs,
) -> Any:
    return _ctx.renderer.selectbox(
        label, key=key, options=options, default=default, **kwargs
    )


def file_uploader(
    label: str,
    key: str,
    accepted_types: Optional[List[str]] = None,
    **kwargs,
) -> Any:
    return _ctx.renderer.file_uploader(
        label, key=key, accepted_types=accepted_types, **kwargs
    )


# ── Actions ─────────────────────────────────────────────────────────────────

def button(
    label: str,
    on_click: str,
    params: Optional[Dict[str, Any]] = None,
    key: Optional[str] = None,
    **kwargs,
) -> bool:
    """
    Render a button that fires an action when clicked.

    Args:
        label:    Button text.
        on_click: Action name (e.g. "greet") or "workflow:<name>".
        params:   Dict of params passed into the action function.
        key:      Widget key (defaults to on_click).
    """
    from .core.events import Event

    widget_key = key or f"_btn_{on_click}_{label}"
    effective_params = dict(params or {})

    # Resolve any param values that are widget keys (read from renderer state)
    resolved = _resolve_params(effective_params)

    def _callback():
        event = Event(name=on_click, params=resolved, source_key=widget_key)
        _ctx.bus.emit(event)

    return _ctx.renderer.button(label, key=widget_key, callback=_callback, **kwargs)


def _resolve_params(params: Dict[str, Any]) -> Dict[str, Any]:
    """Params are returned as-is (values already captured via closures in page fn)."""
    return dict(params)


# ── Media ────────────────────────────────────────────────────────────────────

def image(
    data: Any,
    caption: str = "",
    width: Optional[int] = None,
    **kwargs,
) -> None:
    _ctx.renderer.image(data, caption=caption, width=width, **kwargs)


def camera(key: str, **kwargs) -> Any:
    """Camera capture widget. Returns captured image bytes or None."""
    return _ctx.renderer.camera(key, **kwargs)

def clickable_image(data: Any, key: str, caption: str = "", **kwargs) -> Optional[dict]:
    """
    Display an image and return click coordinates {"x": int, "y": int} in the
    original image's pixel space, or None if no click has occurred yet.
    Requires: pip install streamlit-image-coordinates
    """
    return _ctx.renderer.clickable_image(data, key=key, caption=caption, **kwargs)


def drawable_canvas(data: Any, key: str, caption: str = "", **kwargs) -> Optional[dict]:
    """
    Display an image with a rectangle-drawing overlay.
    Returns {"bbox": [x1, y1, x2, y2]} when a rect is drawn, else None.
    Requires: pip install streamlit-drawable-canvas
    """
    return _ctx.renderer.drawable_canvas(data, key=key, caption=caption, **kwargs)


def video(data: Any, **kwargs) -> None:
    _ctx.renderer.video(data, **kwargs)


# ── Feedback ─────────────────────────────────────────────────────────────────

def success(message: str, **kwargs) -> None:
    _ctx.renderer.success(message, **kwargs)


def error(message: str, **kwargs) -> None:
    _ctx.renderer.error(message, **kwargs)


def warning(message: str, **kwargs) -> None:
    _ctx.renderer.warning(message, **kwargs)


def info(message: str, **kwargs) -> None:
    _ctx.renderer.info(message, **kwargs)


@contextmanager
def spinner(message: str = "Processing…") -> Iterator[None]:
    with _ctx.renderer.spinner(message):
        yield


# ── Layout ────────────────────────────────────────────────────────────────────

@contextmanager
def row(weights: Optional[List[int]] = None, **kwargs) -> Iterator[List]:
    """
    Horizontal layout context.

    Usage::

        with ui.row([2, 1]) as cols:
            with cols[0]:
                ui.text("Left")
            with cols[1]:
                ui.text("Right")
    """
    cols = _ctx.renderer.start_row(weights=weights, **kwargs)
    try:
        yield cols
    finally:
        _ctx.renderer.end_row()


@contextmanager
def column(renderer_or_weight=None, **kwargs) -> Iterator[None]:
    """
    Used internally to enter a column renderer context.
    Normally you receive column renderers from ui.row().
    """
    if hasattr(renderer_or_weight, "_col_ctx"):
        # It's a StreamlitColumnRenderer — enter via its column context manager
        with renderer_or_weight._col_ctx:
            old = _ctx._renderer
            _ctx._renderer = renderer_or_weight
            try:
                yield renderer_or_weight
            finally:
                _ctx._renderer = old
    else:
        yield


@contextmanager
def expander(label: str, expanded: bool = False, **kwargs) -> Iterator[None]:
    _ctx.renderer.start_expander(label, expanded=expanded, **kwargs)
    try:
        yield
    finally:
        _ctx.renderer.end_expander()


@contextmanager
def sidebar(**kwargs) -> Iterator[None]:
    _ctx.renderer.start_sidebar(**kwargs)
    try:
        yield
    finally:
        _ctx.renderer.end_sidebar()


@contextmanager
def tabs(labels: List[str], **kwargs) -> Iterator[List]:
    """
    Tabbed layout context.

    Usage::

        with ui.tabs(["Tab A", "Tab B"]) as tab_list:
            with tab_list[0]:
                ui.text("Content A")
    """
    tab_renderers = _ctx.renderer.start_tabs(labels, **kwargs)
    try:
        yield tab_renderers
    finally:
        _ctx.renderer.end_tabs()


# ── Custom widget invocation ─────────────────────────────────────────────────

def widget(name: str, props: Optional[Dict[str, Any]] = None, state=None) -> Any:
    """
    Invoke a registered custom widget.
    The App injects a thin wrapper that calls the plugin fn.
    """
    _widget_registry = _get_widget_registry()
    if _widget_registry is None:
        raise RuntimeError("No widget registry available.")
    fn = _widget_registry.get_widget(name)
    if fn is None:
        raise ValueError(f"Custom widget '{name}' not registered.")
    return fn(props=props or {}, state=state, renderer=_ctx.renderer)


_active_registry = None


def _set_widget_registry(registry) -> None:
    global _active_registry
    _active_registry = registry


def _get_widget_registry():
    return _active_registry
