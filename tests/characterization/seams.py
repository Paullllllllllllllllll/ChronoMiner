"""Replace external objects by identity wherever the tool binds them.

The fakes name what they replace by the object's public home (such as
``langchain_openai.ChatOpenAI``) or, for a tool function, by its name alone,
never by the tool module that imports it. ``replace`` swaps the object in its
public home, in the module that defines it and in every tool module that
binds it under any name; the test's ``MonkeyPatch`` restores all of them.
Every module of the tool packages (``TOOL_PACKAGES``) is imported first, so
no module imported later during a test can keep a stand-in bound after the
test.
"""

from __future__ import annotations

import functools
import importlib
import pkgutil
import sys
from types import ModuleType

import pytest

TOOL_PACKAGES: tuple[str, ...] = ("chronominer",)


def _is_tool_module(name: str) -> bool:
    return any(
        name == package or name.startswith(f"{package}.") for package in TOOL_PACKAGES
    )


@functools.cache
def load_tool_modules() -> tuple[str, ...]:
    """Import every module of the tool packages once; return their names.

    ``__main__`` modules and modules whose optional dependencies are missing
    are skipped.
    """
    names: list[str] = []
    for package_name in TOOL_PACKAGES:
        package = importlib.import_module(package_name)
        names.append(package_name)
        for info in pkgutil.walk_packages(
            package.__path__, prefix=f"{package_name}.", onerror=lambda _name: None
        ):
            if info.name.rsplit(".", 1)[-1] == "__main__":
                continue
            try:
                importlib.import_module(info.name)
            except ImportError:
                continue
            names.append(info.name)
    return tuple(names)


def tool_modules() -> list[ModuleType]:
    """Return every loaded module of the tool packages."""
    load_tool_modules()
    return [
        module
        for name, module in list(sys.modules.items())
        if module is not None and _is_tool_module(name)
    ]


def replace(
    monkeypatch: pytest.MonkeyPatch, module_name: str, name: str, stand_in: object
) -> object:
    """Replace the object ``module_name.name`` holds wherever it is bound.

    The object is swapped in *module_name*, in its defining module and in
    every tool module attribute that holds it. Returns the replaced object.
    """
    load_tool_modules()
    module = importlib.import_module(module_name)
    target = getattr(module, name)
    monkeypatch.setattr(module, name, stand_in)
    defining = sys.modules.get(str(getattr(target, "__module__", "")))
    if defining is not None and vars(defining).get(name) is target:
        monkeypatch.setattr(defining, name, stand_in)
    for tool_module in tool_modules():
        for attribute, value in list(vars(tool_module).items()):
            if value is target:
                monkeypatch.setattr(tool_module, attribute, stand_in)
    return target


__all__ = [
    "TOOL_PACKAGES",
    "load_tool_modules",
    "replace",
    "tool_modules",
]
