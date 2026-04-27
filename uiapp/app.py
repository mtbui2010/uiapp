"""
App — the top-level object users instantiate.
Provides decorators and the run() entry point.
"""

from __future__ import annotations
from typing import Any, Callable, Dict, Optional, Type
import logging
import sys

from .core.engine import Engine
from .core.registry import Registry
from .core.state import StreamlitState
from .renderer.base import Renderer

logger = logging.getLogger(__name__)


class App:
    """
    Central application object.

    Usage::

        app = App(title="My App")

        @app.page("/")
        def home(state):
            ...

        @app.action("greet")
        def greet(params, state):
            state.set("message", f"Hello {params['name']}")

        app.run()
    """

    def __init__(
        self,
        title: str = "UIApp",
        renderer: Optional[Renderer] = None,
        log_level: int = logging.WARNING,
    ):
        self.title = title
        self._registry = Registry()
        self._state = StreamlitState()
        self._engine = Engine(self._registry, self._state)
        self._renderer: Optional[Renderer] = renderer
        self._default_page: Optional[str] = None

        logging.basicConfig(
            level=log_level,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        )

    # ── Decorators ──────────────────────────────────────────────────────────

    def page(self, path: str = "/"):
        """Register a page render function."""
        def decorator(fn: Callable):
            self._registry.register_page(path, fn)
            if self._default_page is None or path == "/":
                self._default_page = path
            return fn
        return decorator

    def action(self, name: str):
        """Register an action handler."""
        def decorator(fn: Callable):
            self._registry.register_action(name, fn)
            return fn
        return decorator

    def workflow(self, name: str):
        """Register a workflow."""
        def decorator(fn: Callable):
            self._registry.register_workflow(name, fn)
            return fn
        return decorator

    def widget(self, name: str):
        """Register a custom widget plugin."""
        def decorator(fn: Callable):
            self._registry.register_widget(name, fn)
            return fn
        return decorator

    # ── Runtime ─────────────────────────────────────────────────────────────

    def _get_renderer(self) -> Renderer:
        if self._renderer is not None:
            return self._renderer
        # Default to Streamlit
        try:
            from .renderer.streamlit_renderer import StreamlitRenderer
            return StreamlitRenderer()
        except ImportError:
            raise RuntimeError(
                "streamlit is not installed. Run: pip install streamlit\n"
                "Or pass a custom renderer to App(renderer=...)."
            )

    def run(self, page: Optional[str] = None) -> None:
        """
        Execute a single render cycle (called on every Streamlit rerun).
        Users should NOT call app.run() manually when using the CLI.
        """
        import uiapp.ui as ui_module

        renderer = self._get_renderer()
        renderer.setup(title=self.title)

        # Wire up the UI DSL
        ui_module._configure(renderer, self._engine.bus)
        ui_module._set_widget_registry(self._registry)

        # Show global error banner if any
        err = self._state.get("_error")
        if err:
            renderer.error(f"⚠️ {err}")

        # Determine which page to render
        target_page = page or self._default_page or "/"
        page_fn = self._registry.get_page(target_page)

        if page_fn is None:
            renderer.error(f"No page registered at '{target_page}'.")
            logger.error(f"Page not found: {target_page}")
            return

        # Render the page
        try:
            page_fn(self._state)
        except Exception as exc:
            logger.error(f"Page '{target_page}' raised: {exc}", exc_info=True)
            renderer.error(f"Page error: {exc}")

        # Process any events emitted during render
        count = self._engine.process_pending()
        if count:
            logger.debug(f"Processed {count} event(s)")
            try:
                import streamlit as st
                st.rerun()
            except Exception:
                pass

        renderer.teardown()

    def run_multipage(self) -> None:
        """
        Multi-page mode: render a sidebar nav + the selected page.
        """
        import uiapp.ui as ui_module

        renderer = self._get_renderer()
        renderer.setup(title=self.title)
        ui_module._configure(renderer, self._engine.bus)
        ui_module._set_widget_registry(self._registry)

        pages = self._registry.list_pages()
        if not pages:
            renderer.error("No pages registered.")
            return

        # Sidebar navigation
        renderer.start_sidebar()
        renderer.text(f"## {self.title}")
        page_names = list(pages.keys())
        selected = renderer.selectbox(
            "Navigate", key="_uiapp_page_nav", options=page_names, default=0
        )
        renderer.end_sidebar()

        # Global error
        err = self._state.get("_error")
        if err:
            renderer.error(f"⚠️ {err}")

        # Render selected page
        page_fn = pages.get(selected)
        if page_fn:
            try:
                page_fn(self._state)
            except Exception as exc:
                logger.error(f"Page '{selected}' raised: {exc}", exc_info=True)
                renderer.error(f"Page error: {exc}")

        self._engine.process_pending()
        renderer.teardown()

    # ── Debug ────────────────────────────────────────────────────────────────

    def debug_info(self) -> Dict[str, Any]:
        return {
            "title": self.title,
            "registry": self._registry.summary(),
            "state": self._state.snapshot(),
        }
