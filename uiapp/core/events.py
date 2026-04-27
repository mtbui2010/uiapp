"""
Event system — dispatches UI events to actions/workflows.
Keeps the event loop decoupled from renderer and user code.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, Optional
import logging

logger = logging.getLogger(__name__)


@dataclass
class Event:
    """Represents a UI interaction event."""
    name: str                           # action name or "workflow:<name>"
    params: Dict[str, Any] = field(default_factory=dict)
    source_key: Optional[str] = None   # widget key that fired the event
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_workflow(self) -> bool:
        return self.name.startswith("workflow:")

    @property
    def workflow_name(self) -> str:
        return self.name.removeprefix("workflow:")


class EventBus:
    """
    Collects and dispatches events within a single render cycle.
    Thread-safe for single-threaded Streamlit execution model.
    """

    def __init__(self):
        self._pending: list[Event] = []

    def emit(self, event: Event) -> None:
        self._pending.append(event)
        logger.debug(f"Event emitted: {event.name} params={event.params}")

    def drain(self) -> list[Event]:
        events = list(self._pending)
        self._pending.clear()
        return events

    def has_pending(self) -> bool:
        return bool(self._pending)

    def clear(self) -> None:
        self._pending.clear()
