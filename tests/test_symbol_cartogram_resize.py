"""Symbol sizes and gap after creation: ``restyle`` and ``from_tilegram`` of tile cartograms."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import box

from carto_flow.symbol_cartogram import SymbolCartogram, TileLayout, create_symbol_cartogram


@pytest.fixture(scope="module")
def gdf() -> gpd.GeoDataFrame:
    boxes = [box(i, j, i + 1, j + 1) for j in range(3) for i in range(4)]
    return gpd.GeoDataFrame(
        {
            "a": np.arange(1.0, 13.0),
            "b": np.arange(12.0, 0.0, -1.0) ** 2,
            "k": [1, 2, 3] * 4,
            "grp": ["x", "y"] * 6,
        },
        geometry=boxes,
        index=[f"r{i}" for i in range(12)],
    )


def _make(gdf, size="a", spacing=0.05, **kwargs):
    return create_symbol_cartogram(gdf, size, layout=TileLayout(spacing=spacing), show_progress=False, **kwargs)


def _assert_same(got: SymbolCartogram, want: SymbolCartogram) -> None:
    """The same symbols, in any order of the tiles of a region."""

    def rows(c):
        bounds = shapely.bounds(np.asarray(c.symbols.geometry.values))
        table = np.column_stack([c.symbols["original_index"], c.symbols[["_symbol_x", "_symbol_y"]], bounds])
        return table[np.lexsort(np.round(table[:, 2::-1], 6).T)]

    np.testing.assert_allclose(rows(got), rows(want), atol=1e-5)


_SETTINGS = [
    {"size": "b"},
    {"size": "b", "size_scale": "linear", "spacing": 0.3},
    {"size": "b", "size_reference": "mean", "size_scale": "log"},
    {"size": "b", "size_reference": 40.0, "size_clip": False},
]


@pytest.mark.parametrize("base", [{}, {"tile_count": "k"}, {"group_by": "grp"}, {"projection": "sphere"}])
def test_restyle_and_from_tilegram_match_creation(gdf, base, tmp_path):
    if base.get("projection") == "sphere":
        gdf = gdf.set_crs("EPSG:4326").set_geometry(gdf.geometry.scale(8, 8, origin=(0, 0)))
    start = _make(gdf, **base)
    document = start.to_tilegram(properties=["a", "b"])
    for settings in _SETTINGS:
        want = _make(gdf, **base, **settings)
        loaded = {"spacing": 0.05, **settings}
        _assert_same(start.restyle(**settings), want)
        _assert_same(SymbolCartogram.from_tilegram(document, **loaded), want)
        _assert_same(SymbolCartogram.from_tilegram(document).restyle(**loaded), want)


def test_settings_stay_and_replace(gdf):
    start = _make(gdf)
    two_steps = start.restyle(size="b", size_scale="linear").restyle(spacing=0.2)
    _assert_same(two_steps, _make(gdf, "b", spacing=0.2, size_scale="linear"))
    _assert_same(two_steps.restyle(size="a"), _make(gdf, spacing=0.2, size_scale="linear"))


def test_styling_is_kept(gdf):
    styled = _make(gdf).restyle(symbol="circle")
    resized = styled.restyle(size="b")
    assert resized.styling is styled.styling
    assert len(resized.symbols.geometry.iloc[0].exterior.coords) == len(styled.symbols.geometry.iloc[0].exterior.coords)


def test_from_tilegram_has_the_gap_of_the_tile_layout(gdf):
    computed = _make(gdf, None)
    document = computed.to_tilegram()
    _assert_same(SymbolCartogram.from_tilegram(document), computed)
    full = SymbolCartogram.from_tilegram(document, spacing=0)
    np.testing.assert_allclose([t.scale for t in full.layout_result.transforms], 1.0)
    _assert_same(full.restyle(spacing=TileLayout()._options.spacing), computed)


@pytest.mark.parametrize("spacing", [None, 0.0, 0.3])
def test_apply_tilegram_keeps_the_gap_of_a_loaded_cartogram(gdf, spacing, tmp_path):
    loaded = SymbolCartogram.from_tilegram(_make(gdf).to_tilegram(), spacing=spacing)
    loaded.save(tmp_path / "c.json")
    for cartogram in (loaded, SymbolCartogram.load(tmp_path / "c.json")):
        _assert_same(cartogram.apply_tilegram(cartogram.to_tilegram()), loaded)


def test_from_tilegram_without_an_assigned_tile(gdf):
    document = _make(gdf).to_tilegram()
    document["assignment"] = []
    for region in document["regions"]:
        del region["tiles"]
    assert len(SymbolCartogram.from_tilegram(document).symbols) == 0


@pytest.mark.parametrize("from_document", [False, True])
def test_saved_and_edited_cartograms_keep_the_settings(gdf, from_document, tmp_path):
    cartogram = _make(gdf)
    if from_document:
        cartogram = SymbolCartogram.from_tilegram(cartogram.to_tilegram(properties=["a", "b"]))
    resized = cartogram.restyle(size="b", spacing=0.2)
    resized.save(tmp_path / "c.json")
    loaded = SymbolCartogram.load(tmp_path / "c.json")
    _assert_same(loaded, resized)
    _assert_same(loaded.restyle(size_scale="linear"), resized.restyle(size_scale="linear"))
    _assert_same(resized.apply_tilegram(resized.to_tilegram()), resized)


def test_other_layouts_reject_size_and_gap(gdf):
    cartogram = create_symbol_cartogram(gdf, "a", show_progress=False)
    for settings in ({"size": "b"}, {"spacing": 0.1}, {"size_scale": "linear"}):
        with pytest.raises(ValueError, match="only tile cartograms"):
            cartogram.restyle(**settings)
    assert len(cartogram.restyle(scale=0.5).symbols) == len(gdf)


def test_errors(gdf):
    cartogram = _make(gdf.assign(n=gdf["a"].mask(gdf["a"] == 3)), "a")
    with pytest.raises(ValueError, match=r"no value for 1 region\(s\): 'r2'"):
        cartogram.restyle(size="n")
    with pytest.raises(ValueError, match="not found"):
        cartogram.restyle(size="missing")
    with pytest.raises(ValueError, match="spacing"):
        cartogram.restyle(spacing=2)
    with pytest.raises(ValueError, match="size_reference"):
        cartogram.restyle(size_reference="median")
