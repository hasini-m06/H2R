"""Name -> implementation registries. This is the "swap by name" mechanism.

Concrete robots, models and tasks register themselves on import (see framework/__init__.py, which imports
them). Look them up with ``get_robot("g1_inspire")`` etc. The registered value is whatever was decorated:
robots/models register their class, tasks register a built TaskSpec instance.
"""

from __future__ import annotations

from typing import Callable, TypeVar

_ROBOTS: dict[str, type] = {}
_MODELS: dict[str, type] = {}
_TASKS: dict[str, object] = {}

T = TypeVar("T")


def _make_register(table: dict[str, object], kind: str) -> Callable[[str], Callable[[T], T]]:
    def register(name: str) -> Callable[[T], T]:
        def decorator(value: T) -> T:
            if name in table:
                raise ValueError(f"{kind} '{name}' already registered")
            table[name] = value
            return value
        return decorator
    return register


def _make_get(table: dict[str, object], kind: str) -> Callable[[str], object]:
    def get(name: str) -> object:
        if name not in table:
            raise KeyError(f"unknown {kind} '{name}'; registered: {sorted(table)}")
        return table[name]
    return get


register_robot = _make_register(_ROBOTS, "robot")
register_model = _make_register(_MODELS, "model")
register_task = _make_register(_TASKS, "task")

get_robot = _make_get(_ROBOTS, "robot")
get_model = _make_get(_MODELS, "model")
get_task = _make_get(_TASKS, "task")


def list_robots() -> list[str]:
    return sorted(_ROBOTS)


def list_models() -> list[str]:
    return sorted(_MODELS)


def list_tasks() -> list[str]:
    return sorted(_TASKS)
