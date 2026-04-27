"""
Registry — stores actions, workflows, pages, and custom widgets.
Single registry instance per App; injected into the engine.
"""

from __future__ import annotations
from typing import Any, Callable, Dict, Optional
import logging

logger = logging.getLogger(__name__)


class Registry:
    def __init__(self):
        self._actions: Dict[str, Callable] = {}
        self._workflows: Dict[str, Callable] = {}
        self._pages: Dict[str, Callable] = {}
        self._widgets: Dict[str, Callable] = {}

    # ── Actions ────────────────────────────────────────────────────────────

    def register_action(self, name: str, fn: Callable) -> None:
        if name in self._actions:
            logger.warning(f"Action '{name}' is being overwritten.")
        self._actions[name] = fn
        logger.debug(f"Action registered: {name}")

    def get_action(self, name: str) -> Optional[Callable]:
        return self._actions.get(name)

    def has_action(self, name: str) -> bool:
        return name in self._actions

    # ── Workflows ──────────────────────────────────────────────────────────

    def register_workflow(self, name: str, fn: Callable) -> None:
        self._workflows[name] = fn
        logger.debug(f"Workflow registered: {name}")

    def get_workflow(self, name: str) -> Optional[Callable]:
        return self._workflows.get(name)

    # ── Pages ──────────────────────────────────────────────────────────────

    def register_page(self, path: str, fn: Callable) -> None:
        self._pages[path] = fn
        logger.debug(f"Page registered: {path}")

    def get_page(self, path: str) -> Optional[Callable]:
        return self._pages.get(path)

    def list_pages(self) -> Dict[str, Callable]:
        return dict(self._pages)

    # ── Custom Widgets ─────────────────────────────────────────────────────

    def register_widget(self, name: str, fn: Callable) -> None:
        self._widgets[name] = fn
        logger.debug(f"Widget registered: {name}")

    def get_widget(self, name: str) -> Optional[Callable]:
        return self._widgets.get(name)

    # ── Debug ──────────────────────────────────────────────────────────────

    def summary(self) -> Dict[str, Any]:
        return {
            "actions": list(self._actions.keys()),
            "workflows": list(self._workflows.keys()),
            "pages": list(self._pages.keys()),
            "widgets": list(self._widgets.keys()),
        }
