"""
State management - single source of truth for UI state.
Wraps session state with a clean API and change tracking.
"""

from __future__ import annotations
from typing import Any, Dict, Optional
import logging

logger = logging.getLogger(__name__)


class State:
    """
    Manages application state with a dict-like interface.
    Tracks dirty keys for efficient re-rendering.
    """

    def __init__(self, initial: Optional[Dict[str, Any]] = None):
        self._data: Dict[str, Any] = dict(initial or {})
        self._dirty: set = set()

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        old = self._data.get(key)
        self._data[key] = value
        if old != value:
            self._dirty.add(key)
            logger.debug(f"State updated: {key} = {repr(value)[:80]}")

    def update(self, data: Dict[str, Any]) -> None:
        for k, v in data.items():
            self.set(k, v)

    def delete(self, key: str) -> None:
        if key in self._data:
            del self._data[key]
            self._dirty.add(key)

    def clear(self) -> None:
        self._dirty.update(self._data.keys())
        self._data.clear()

    def is_dirty(self, key: str) -> bool:
        return key in self._dirty

    def flush_dirty(self) -> set:
        dirty = self._dirty.copy()
        self._dirty.clear()
        return dirty

    def snapshot(self) -> Dict[str, Any]:
        return dict(self._data)

    def __contains__(self, key: str) -> bool:
        return key in self._data

    def __repr__(self) -> str:
        return f"State({self._data})"


class StreamlitState(State):
    """
    State backed by Streamlit session_state for persistence across reruns.
    Falls back to in-memory if Streamlit is not available.
    """

    NAMESPACE = "_uiapp_"

    def __init__(self):
        # Don't call super().__init__() — we use st.session_state as backing store
        self._dirty: set = set()
        self._ensure_streamlit()

    def _ensure_streamlit(self):
        try:
            import streamlit as st
            if self.NAMESPACE not in st.session_state:
                st.session_state[self.NAMESPACE] = {}
        except ImportError:
            pass

    def _store(self) -> Dict[str, Any]:
        try:
            import streamlit as st
            return st.session_state.setdefault(self.NAMESPACE, {})
        except ImportError:
            if not hasattr(self, "_fallback"):
                self._fallback: Dict[str, Any] = {}
            return self._fallback

    def get(self, key: str, default: Any = None) -> Any:
        return self._store().get(key, default)

    def set(self, key: str, value: Any) -> None:
        store = self._store()
        old = store.get(key)
        store[key] = value
        try:
            changed = old != value
            if hasattr(changed, "__iter__"):
                changed = True
        except Exception:
            changed = True
        if changed:
            self._dirty.add(key)

    def update(self, data: Dict[str, Any]) -> None:
        for k, v in data.items():
            self.set(k, v)

    def delete(self, key: str) -> None:
        store = self._store()
        if key in store:
            del store[key]
            self._dirty.add(key)

    def clear(self) -> None:
        store = self._store()
        self._dirty.update(store.keys())
        store.clear()

    def snapshot(self) -> Dict[str, Any]:
        return dict(self._store())
