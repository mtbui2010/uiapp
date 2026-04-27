"""
Workflow engine — executes named multi-step workflows.
Workflows are plain Python generators or functions that call steps.
"""

from __future__ import annotations
from typing import Any, Callable, Dict
import logging

from .state import State
from .registry import Registry

logger = logging.getLogger(__name__)


class WorkflowEngine:
    def __init__(self, registry: Registry):
        self._registry = registry

    def run(self, name: str, params: Dict[str, Any], state: State) -> None:
        fn = self._registry.get_workflow(name)
        if fn is None:
            raise ValueError(
                f"Workflow '{name}' not found. "
                f"Registered workflows: {list(self._registry._workflows.keys())}"
            )
        logger.info(f"Running workflow: {name}")
        try:
            fn(params=params, state=state)
        except Exception as exc:
            logger.error(f"Workflow '{name}' raised: {exc}", exc_info=True)
            state.set("_error", f"Workflow '{name}' failed: {exc}")
            raise
