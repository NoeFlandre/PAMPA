"""Run first by every Python of a rehearsed job: its Hub client is the fake one, and so is its clock.

The modules beside this one stand in for the GPU libraries, which the tests' environment does not have.
"""

from __future__ import annotations

import importlib.abc
import importlib.util
import os
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence
    from importlib.machinery import ModuleSpec
    from types import ModuleType

sys.path.append(str(Path(__file__).resolve().parents[1]))

import hub
from cluster import Cluster

_real_time, _real_monotonic, _real_sleep = time.time, time.monotonic, time.sleep


class _Patched(importlib.abc.Loader):
    """Loads a module as usual, then gives it the fake Hub's functions and the test's settings."""

    def __init__(self, loader: Any) -> None:
        self._loader = loader

    def create_module(self, spec: ModuleSpec) -> ModuleType | None:
        return self._loader.create_module(spec)

    def exec_module(self, module: ModuleType) -> None:
        self._loader.exec_module(module)
        for name, value in _settings().get(module.__name__, {}).items():
            setattr(module, name, value)
        hub.PATCHES.get(module.__name__, _as_it_is)(module)


def _settings() -> dict[str, dict[str, Any]]:
    """The constants a test changed to fit its tiny data (`Cluster.configure`), by module."""
    return Cluster.current().settings()


def _as_it_is(_module: Any) -> None:
    pass


class _Finder(importlib.abc.MetaPathFinder):
    """Finds the modules to patch when they are first imported: most commands never need them."""

    def find_spec(  # Python calls it with all three
        self,
        fullname: str,
        path: Sequence[str] | None,  # noqa: ARG002
        target: ModuleType | None = None,  # noqa: ARG002
    ) -> ModuleSpec | None:
        if fullname not in hub.PATCHES and fullname not in _settings():
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            sys.meta_path.insert(0, self)
        if spec is not None and spec.loader is not None:
            spec.loader = _Patched(spec.loader)
        return spec


def _ahead() -> float:
    return Cluster.current().ahead()


def _stay_offline(event: str, args: tuple[Any, ...]) -> None:
    """Refuse a connection: a call the fakes miss must fail, not reach the real Hub."""
    if event == "socket.getaddrinfo" and args[0] not in (None, "localhost", "127.0.0.1"):
        raise ConnectionError(f"a rehearsed job tried to reach {args[0]}")


def _sleep(seconds: float) -> None:
    """A short sleep is real: `subprocess` naps for up to 50 ms while it waits, and no job may run then."""
    if seconds < 1:
        _real_sleep(seconds)
    else:
        Cluster.current().sleep(seconds)


if "REHEARSAL_ROOT" in os.environ:
    sys.addaudithook(_stay_offline)
    sys.meta_path.insert(0, _Finder())
    time.time = lambda: _real_time() + _ahead()
    time.monotonic = lambda: _real_monotonic() + _ahead()
    time.sleep = _sleep
