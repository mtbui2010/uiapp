"""
Engine — orchestrates the event loop:
  emit event → dispatch action/workflow → update state → rerender
"""

from __future__ import annotations
from typing import Any, Dict
import logging

from .events import Event, EventBus
from .registry import Registry
from .state import State
from .workflow import WorkflowEngine

logger = logging.getLogger(__name__)


class Engine:
    def __init__(self, registry: Registry, state: State):
        self._registry = registry
        self._state = state
        self._bus = EventBus()
        self._workflow_engine = WorkflowEngine(registry)

    @property
    def bus(self) -> EventBus:
        return self._bus

    @property
    def state(self) -> State:
        return self._state

    def dispatch(self, event: Event) -> None:
        """Dispatch a single event synchronously."""
        logger.debug(f"Dispatching: {event.name}")

        if event.is_workflow:
            self._dispatch_workflow(event)
        else:
            self._dispatch_action(event)

    def process_pending(self) -> int:
        """Drain event bus and dispatch all pending events. Returns count."""
        events = self._bus.drain()
        for event in events:
            self.dispatch(event)
        return len(events)

    def _dispatch_action(self, event: Event) -> None:
        fn = self._registry.get_action(event.name)
        if fn is None:
            registered = list(self._registry._actions.keys())
            logger.error(
                f"Action '{event.name}' not found. Registered: {registered}"
            )
            self._state.set(
                "_error",
                f"Action '{event.name}' not found. "
                f"Did you register it with @app.action('{event.name}')?",
            )
            return

        try:
            fn(params=event.params, state=self._state)
            self._state.delete("_error")
        except Exception as exc:
            logger.error(f"Action '{event.name}' raised: {exc}", exc_info=True)
            self._state.set("_error", f"Action '{event.name}' failed: {exc}")

    def _dispatch_workflow(self, event: Event) -> None:
        try:
            self._workflow_engine.run(
                name=event.workflow_name,
                params=event.params,
                state=self._state,
            )
            self._state.delete("_error")
        except Exception:
            pass  # error already set inside workflow engine
