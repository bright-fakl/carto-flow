"""The grid and mosaic layouts were removed in carto-flow 3.0.0; the tiles layout replaces both."""

from __future__ import annotations

import importlib

import geopandas as gpd
import pytest
from shapely.geometry import box

import carto_flow
from carto_flow.symbol_cartogram import create_layout, create_symbol_cartogram
from carto_flow.symbol_cartogram.layouts.base import _LAYOUT_REGISTRY, get_layout

REMOVED_NAMES = {
    "GridBasedLayout": "TileLayout",
    "MosaicLayout": "TileLayout",
    "GridBasedLayoutOptions": "TileLayoutOptions",
    "MosaicLayoutOptions": "TileLayoutOptions",
    "GridMetrics": "TileMetrics",
    "MosaicMetrics": "TileMetrics",
    "HungarianOptions": None,
    "SymbolShape": None,
    "SymbolOrientation": None,
}
PACKAGES = ["carto_flow.symbol_cartogram", "carto_flow.symbol_cartogram.layouts"]


def _gdf() -> gpd.GeoDataFrame:
    geoms = [box(c, r, c + 1, r + 1) for r in range(2) for c in range(2)]
    return gpd.GeoDataFrame({"v": [1.0, 2.0, 3.0, 4.0]}, geometry=geoms)


@pytest.mark.parametrize("name", ["grid", "mosaic"])
class TestRemovedLayoutKeys:
    def test_get_layout_raises(self, name):
        with pytest.raises(ValueError) as info:
            get_layout(name)
        assert str(info.value) == (
            f"The '{name}' layout was removed in carto-flow 3.0.0; use 'tiles'. See the 3.0 migration guide."
        )

    def test_entry_points_raise(self, name):
        with pytest.raises(ValueError, match=rf"The '{name}' layout was removed in carto-flow 3\.0\.0; use 'tiles'"):
            create_symbol_cartogram(_gdf(), "v", layout=name, show_progress=False)
        with pytest.raises(ValueError, match=r"removed in carto-flow 3\.0\.0"):
            create_layout(_gdf(), "v", layout=name, show_progress=False)

    def test_not_registered(self, name):
        assert name not in _LAYOUT_REGISTRY


def test_other_unknown_keys_keep_the_generic_message():
    with pytest.raises(ValueError, match=r"Unknown layout 'nope'\. Valid layouts: .*tiles"):
        get_layout("nope")


def _message(name: str, new: str | None) -> str:
    hint = f"use {new}" if new else "there is no replacement"
    return f"{name} was removed in carto-flow 3.0.0; {hint}. See the 3.0 migration guide."


@pytest.mark.parametrize(("name", "new"), sorted(REMOVED_NAMES.items()))
@pytest.mark.parametrize("module", PACKAGES)
class TestRemovedNames:
    def test_getattr_raises_import_error(self, module, name, new):
        with pytest.raises(ImportError) as info:
            getattr(importlib.import_module(module), name)
        assert str(info.value) == _message(name, new)

    def test_from_import_keeps_the_message(self, module, name, new):
        with pytest.raises(ImportError) as info:
            exec(f"from {module} import {name}", {})  # noqa: S102
        assert str(info.value) == _message(name, new)

    def test_hasattr_raises_instead_of_returning_false(self, module, name, new):
        with pytest.raises(ImportError):
            hasattr(importlib.import_module(module), name)

    def test_not_in_all(self, module, name, new):
        assert name not in importlib.import_module(module).__all__


@pytest.mark.parametrize("name", ["SymbolShape", "SymbolOrientation"])
def test_enums_removed_from_the_package_root(name):
    with pytest.raises(ImportError, match=f"{name} was removed in carto-flow 3.0.0; there is no replacement"):
        getattr(carto_flow, name)
    assert name not in carto_flow.__all__


@pytest.mark.parametrize("module", [*PACKAGES, "carto_flow"])
def test_other_missing_names_are_attribute_errors(module):
    mod = importlib.import_module(module)
    with pytest.raises(AttributeError, match="has no attribute 'NoSuchName'"):
        mod.NoSuchName  # noqa: B018
    assert not hasattr(mod, "NoSuchName")


@pytest.mark.parametrize("sub", ["grid", "mosaic"])
def test_layout_modules_are_gone(sub):
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(f"carto_flow.symbol_cartogram.layouts.{sub}")
    with pytest.raises(ImportError):
        exec(f"from carto_flow.symbol_cartogram.layouts import {sub}", {})  # noqa: S102


@pytest.mark.parametrize("name", ["GridLayoutResult", "MosaicLayoutResult"])
def test_result_classes_are_gone(name):
    from carto_flow.symbol_cartogram.layouts import layout_result

    assert not hasattr(layout_result, name)
