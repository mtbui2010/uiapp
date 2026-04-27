"""
Renderer interface — all renderers must implement this protocol.
User-facing UI DSL calls are translated to renderer calls.
New renderers (React, Gradio, etc.) only need to implement this class.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List, Optional


class Renderer(ABC):
    """
    Abstract base for all renderers.
    Implementers translate each method into their target UI system.
    """

    # ── Text & Display ─────────────────────────────────────────────────────

    @abstractmethod
    def text(self, value: str, **kwargs) -> None:
        """Render a text / markdown block."""

    @abstractmethod
    def header(self, value: str, level: int = 1, **kwargs) -> None:
        """Render a heading."""

    @abstractmethod
    def subheader(self, value: str, **kwargs) -> None:
        """Render a subheading."""

    @abstractmethod
    def code(self, value: str, language: str = "python", **kwargs) -> None:
        """Render a code block."""

    @abstractmethod
    def divider(self, **kwargs) -> None:
        """Render a horizontal rule."""

    # ── Inputs ─────────────────────────────────────────────────────────────

    @abstractmethod
    def input(self, label: str, key: str, default: str = "", **kwargs) -> str:
        """Text input widget. Returns current value."""

    @abstractmethod
    def textarea(
        self, label: str, key: str, default: str = "", **kwargs
    ) -> str:
        """Multi-line text input. Returns current value."""

    @abstractmethod
    def number_input(
        self,
        label: str,
        key: str,
        default: float = 0.0,
        min_value: Optional[float] = None,
        max_value: Optional[float] = None,
        **kwargs,
    ) -> float:
        """Numeric input. Returns current value."""

    @abstractmethod
    def slider(
        self,
        label: str,
        key: str,
        min_value: float = 0.0,
        max_value: float = 100.0,
        default: float = 50.0,
        **kwargs,
    ) -> float:
        """Slider widget. Returns current value."""

    @abstractmethod
    def checkbox(
        self, label: str, key: str, default: bool = False, **kwargs
    ) -> bool:
        """Checkbox widget. Returns current value."""

    @abstractmethod
    def selectbox(
        self,
        label: str,
        key: str,
        options: List[Any],
        default: int = 0,
        **kwargs,
    ) -> Any:
        """Dropdown select widget. Returns selected value."""

    @abstractmethod
    def file_uploader(
        self, label: str, key: str, accepted_types: Optional[List[str]] = None, **kwargs
    ) -> Any:
        """File upload widget. Returns file-like object or None."""

    # ── Actions ────────────────────────────────────────────────────────────

    @abstractmethod
    def button(
        self,
        label: str,
        key: str,
        callback: Callable[[], None],
        **kwargs,
    ) -> bool:
        """
        Render a button. Calls callback() when clicked.
        Returns True if clicked this cycle.
        """

    # ── Media ──────────────────────────────────────────────────────────────

    @abstractmethod
    def image(
        self,
        data: Any,
        caption: str = "",
        width: Optional[int] = None,
        **kwargs,
    ) -> None:
        """Render an image (numpy array, PIL Image, bytes, or URL)."""

    @abstractmethod
    def camera(self, key: str, **kwargs) -> Any:
        """Camera capture widget. Returns captured image or None."""

    @abstractmethod
    def video(self, data: Any, **kwargs) -> None:
        """Render a video."""

    # ── Feedback ───────────────────────────────────────────────────────────

    @abstractmethod
    def success(self, message: str, **kwargs) -> None:
        """Show a success message."""

    @abstractmethod
    def error(self, message: str, **kwargs) -> None:
        """Show an error message."""

    @abstractmethod
    def warning(self, message: str, **kwargs) -> None:
        """Show a warning message."""

    @abstractmethod
    def info(self, message: str, **kwargs) -> None:
        """Show an info message."""

    @abstractmethod
    def spinner(self, message: str = "Processing…") -> Any:
        """Context manager that shows a loading spinner."""

    # ── Layout ─────────────────────────────────────────────────────────────

    @abstractmethod
    def start_row(self, weights: Optional[List[int]] = None, **kwargs) -> List["Renderer"]:
        """
        Begin a horizontal row of columns.
        Returns a list of child Renderer instances (one per column).
        """

    @abstractmethod
    def end_row(self) -> None:
        """End the current row (if needed by the backend)."""

    @abstractmethod
    def start_column(self, weight: int = 1, **kwargs) -> None:
        """Begin a column context."""

    @abstractmethod
    def end_column(self) -> None:
        """End the current column context."""

    @abstractmethod
    def start_expander(self, label: str, expanded: bool = False, **kwargs) -> None:
        """Begin a collapsible expander."""

    @abstractmethod
    def end_expander(self) -> None:
        """End the expander."""

    @abstractmethod
    def start_sidebar(self, **kwargs) -> None:
        """Begin rendering into the sidebar."""

    @abstractmethod
    def end_sidebar(self) -> None:
        """End sidebar context."""

    @abstractmethod
    def start_tabs(self, labels: List[str], **kwargs) -> List["Renderer"]:
        """Begin a tabbed layout. Returns list of child renderers."""

    @abstractmethod
    def end_tabs(self) -> None:
        """End tabbed layout."""

    # ── Interactive media ───────────────────────────────────────────────────

    def clickable_image(self, data: Any, key: str, caption: str = "", **kwargs) -> Optional[dict]:
        """
        Display an image and return the pixel coords of the last click as
        {"x": int, "y": int}, or None if the user has not clicked yet.
        Coordinates are always in the original image's pixel space.
        """
        return None

    def drawable_canvas(self, data: Any, key: str, caption: str = "", **kwargs) -> Optional[dict]:
        """
        Display an image with a rectangle-drawing overlay.
        Returns {"bbox": [x1, y1, x2, y2]} when a rect is drawn, else None.
        Coordinates are in the original image's pixel space.
        """
        return None

    # ── Lifecycle ──────────────────────────────────────────────────────────

    def setup(self, title: str = "UIApp", **kwargs) -> None:
        """Called once before any rendering."""

    def teardown(self) -> None:
        """Called after all rendering is complete."""
