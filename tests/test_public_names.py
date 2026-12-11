"""Every name in an ``__all__`` list of the package resolves."""

from __future__ import annotations

import importlib
import pkgutil

import pytest

import carto_flow

MODULES = ["carto_flow", *(m.name for m in pkgutil.walk_packages(carto_flow.__path__, "carto_flow."))]


@pytest.mark.parametrize("name", MODULES)
def test_exported_names_resolve(name):
    module = importlib.import_module(name)
    exported = getattr(module, "__all__", [])
    assert [n for n in exported if not hasattr(module, n)] == []
