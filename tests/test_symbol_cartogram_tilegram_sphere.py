"""Tilegram documents of tile layouts on the sphere: the ``sphere`` lattice."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import copy
import json
from pathlib import Path

import geopandas as gpd
import jsonschema
import matplotlib.pyplot as plt
import numpy as np
import pytest
from shapely.geometry import box

from carto_flow import create_symbol_cartogram, plot_globe
from carto_flow.symbol_cartogram import (
    SymbolCartogram,
    TileLayout,
    plot_adjacency,
    plot_comparison,
    plot_displacement,
    tilegram_schema,
)


def _belt():
    """Twelve regions side by side along the equator, the last two across longitude 180."""
    boxes = [box(-180 + 30 * i, -10, -150 + 30 * i, 10) for i in range(12)]
    geometry = gpd.GeoSeries(boxes, crs="EPSG:4326").segmentize(1)
    n = [1, 2, 3, 1, 1, 2, 1, 1, 4, 1, 1, 2]
    return gpd.GeoDataFrame({"value": [1.0] * 12, "n": n, "side": ["a"] * 6 + ["b"] * 6}, geometry=geometry)


def _tiles(**kwargs):
    return create_symbol_cartogram(_belt(), "value", layout="tiles", projection="sphere", show_progress=False, **kwargs)


@pytest.fixture(scope="module", params=[{}, {"tile_count": "n"}, {"group_by": "side"}], ids=["one", "count", "group"])
def computed(request):
    return _tiles(**request.param)


@pytest.fixture(scope="module")
def document(computed):
    return json.loads(json.dumps(computed.to_tilegram()))


def _computed_in(projection):
    """A layout of twelve regions that lie well inside the map of every projection used here."""
    boxes = [box(10 * i, 10 * j, 10 * (i + 1), 10 * (j + 1)) for j in range(3) for i in range(4)]
    gdf = gpd.GeoDataFrame(geometry=gpd.GeoSeries(boxes, crs="EPSG:4326").segmentize(1))
    return create_symbol_cartogram(gdf, layout="tiles", projection=projection, show_progress=False)


def _without_references(projection):
    document = _computed_in(projection).to_tilegram()
    document.pop("references")
    return document


def _counts(cartogram):
    m = cartogram.layout_result.metrics.algorithm
    return (m.n_tiles, m.regions_correct, m.n_split_groups, m.n_stray_tiles, m.n_pockets, m.n_holes, m.n_land_holes)


def _same_symbols(a, b):
    assert a.symbols.geometry.geom_equals_exact(b.symbols.geometry, 1e-5).all()


def _moved(document):
    """A copy with the first tile of the assignment moved to the last free tile."""
    out = copy.deepcopy(document)
    used = {t for t, _ in out["assignment"]}
    out["assignment"][0][0] = max(t for t in range(len(out["lattice"]["tiles"])) if t not in used)
    return out


def test_the_document_holds_the_complete_grid(computed, document):
    jsonschema.validate(document, tilegram_schema())
    lattice = document["lattice"]
    n = computed.layout_result.metrics.algorithm.n_tiles
    assert lattice["type"] == "sphere" and len(lattice["tiles"]) == n
    assert document["crs"] == "EPSG:4326" and document["version"] == "1.0"
    assert [t for t, _ in document["assignment"]] == computed.layout_result.assignments.tolist()
    degrees = np.bincount(np.ravel(lattice["edges"]), minlength=n)
    assert degrees.tolist() == [len(t["corners"]) for t in lattice["tiles"]]
    assert sorted(set(degrees.tolist())) == [5, 6]
    points = np.array([p for t in lattice["tiles"] for p in [t["center"], *t["corners"]]])
    assert points[:, 0].min() > -180 and points[:, 0].max() <= 180
    assert [0.0, 90.0] in [t["center"] for t in lattice["tiles"]]
    # references are longitude and latitude, cut at 180
    xy = np.array([p for s in document["references"][0]["shapes"] for r in s["polygons"] for p in r[0]])
    assert np.abs(xy[:, 0]).max() <= 180 and np.abs(xy[:, 1]).max() <= 90


def test_apply_of_the_unchanged_document_keeps_the_cartogram(computed, document):
    edited = computed.apply_tilegram(document)
    _same_symbols(edited, computed)
    assert _counts(edited) == _counts(computed)
    before, after = computed.layout_result, edited.layout_result
    np.testing.assert_array_equal(after.assignments, before.assignments)
    assert after.tiles_gdf.geometry.geom_equals_exact(before.tiles_gdf.geometry, 1e-9).all()
    assert after.regions_gdf.geometry.geom_equals_exact(before.regions_gdf.geometry, 1e-9).all()
    assert after.regions_gdf.drop(columns="geometry").equals(before.regions_gdf.drop(columns="geometry"))


def test_apply_takes_a_moved_tile(computed, document):
    moved = _moved(document)
    edited = computed.apply_tilegram(moved)
    assert moved["assignment"][0][0] in edited.layout_result.assignments
    assert edited.to_tilegram()["assignment"] == sorted(
        moved["assignment"], key=lambda e: ([r["id"] for r in moved["regions"]].index(e[1]), e[0])
    )


def test_from_tilegram_gives_the_cartogram_back(computed, document):
    loaded = SymbolCartogram.from_tilegram(document)
    assert loaded.projection == "sphere" and loaded.layout_result.tiling_result is None
    # the document holds 6 decimals
    assert loaded.layout_result.tiles_gdf.geometry.geom_equals_exact(
        computed.layout_result.tiles_gdf.geometry, 1e-5
    ).all()
    assert _counts(loaded)[:2] == _counts(computed)[:2]
    again = loaded.to_tilegram()
    jsonschema.validate(again, tilegram_schema())
    assert again["lattice"] == document["lattice"] and again["assignment"] == document["assignment"]
    assert _counts(computed.apply_tilegram(again)) == _counts(computed)
    assert _counts(loaded.apply_tilegram(_moved(document)))[:2] == _counts(loaded)[:2]


def test_saved_results_export_and_apply(computed, document, tmp_path):
    for i, cartogram in enumerate([computed, SymbolCartogram.from_tilegram(document)]):
        cartogram.save(tmp_path / f"{i}.json")
        loaded = SymbolCartogram.load(tmp_path / f"{i}.json")
        assert loaded.to_tilegram() == cartogram.to_tilegram()
        _same_symbols(loaded.apply_tilegram(document), cartogram)


def test_a_loaded_document_plots():
    loaded = SymbolCartogram.from_tilegram(_tiles().to_tilegram())
    n = loaded.layout_result.metrics.algorithm.n_tiles
    plot = loaded.plot_tiling()
    assert len(plot.assigned_tiles.get_paths()) + len(plot.unassigned_tiles.get_paths()) >= n
    loaded.plot_tiling(projection="+proj=ortho +lat_0=30")
    loaded.plot("value")
    plot_globe(loaded, "value", view=(10, 20))
    plt.close("all")


def test_a_document_needs_no_references_relations_or_crs(document):
    bare = {k: v for k, v in document.items() if k not in ("references", "relations", "crs")}
    loaded = SymbolCartogram.from_tilegram(bare)
    assert loaded.layout_result.metrics.algorithm.n_land_holes is None
    assert np.isnan(loaded.layout_result.positions).all()
    assert loaded.symbols.crs == "EPSG:4326"
    loaded.plot()
    plt.close("all")


def test_a_projected_crs_is_ignored(document):
    with pytest.warns(UserWarning, match="geographic"):
        loaded = SymbolCartogram.from_tilegram({**document, "crs": "EPSG:3857"})
    assert "crs" not in loaded.to_tilegram()


def test_corners_in_either_direction_and_from_any_start_are_the_same_tiles(computed, document):
    turned = copy.deepcopy(document)
    for tile in turned["lattice"]["tiles"]:
        tile["corners"] = tile["corners"][::-1][2:] + tile["corners"][::-1][:2]
    _same_symbols(computed.apply_tilegram(turned), computed)
    corners = SymbolCartogram.from_tilegram(turned).to_tilegram()["lattice"]["tiles"][3]["corners"]
    original = document["lattice"]["tiles"][3]["corners"]
    start = corners.index(original[0])
    assert corners[start:] + corners[:start] == original  # written counterclockwise again


def test_apply_refuses_a_changed_lattice(computed, document):
    changed = copy.deepcopy(document)
    changed["lattice"]["tiles"][5]["center"][0] += 0.5
    with pytest.raises(ValueError, match="lattice differs"):
        computed.apply_tilegram(changed)
    fewer = copy.deepcopy(document)
    fewer["lattice"]["tiles"].pop()
    fewer["lattice"]["edges"] = [e for e in fewer["lattice"]["edges"] if len(fewer["lattice"]["tiles"]) not in e]
    fewer["assignment"] = [e for e in fewer["assignment"] if e[0] < len(fewer["lattice"]["tiles"])]
    with pytest.raises(ValueError, match="lattice differs"):
        computed.apply_tilegram(fewer)
    SymbolCartogram.from_tilegram(fewer)  # a grid with tiles missing is valid


@pytest.mark.parametrize(
    ("tile", "problem"),
    [
        ({"center": [0, 91], "corners": [[0, 0], [1, 0], [0, 1]]}, "field 'center' has a wrong value"),
        ({"center": [0, 0], "corners": [[0, 0], [1, 0]]}, "field 'corners' has a wrong value"),
        ({"center": [0, 0], "corners": [[181, 0], [1, 0], [0, 1]]}, "field 'corners' has a wrong value"),
        ({"center": [0, 0], "corners": [[90, 0], [-1, -1], [-1, 1]]}, "90 degrees or more"),
        ({"center": [0, 0], "corners": [[-1, -1], [1, 1], [1, -1], [-1, 1]]}, "crosses itself"),
        ({"center": [0, 0], "corners": [[5, 5], [6, 5], [6, 6]]}, "does not contain the center"),
        ({"center": [0, 0], "corners": [[-1, 0], [0, 0], [1, 0]]}, "no area"),
    ],
)
def test_invalid_tiles_are_rejected(tile, problem):
    document = {
        "format": "tilegram",
        "version": "1.0",
        "lattice": {"type": "sphere", "tiles": [tile], "edges": []},
        "regions": [],
        "assignment": [],
    }
    with pytest.raises(ValueError, match=problem):
        SymbolCartogram.from_tilegram(document)


def test_the_sphere_example_of_the_format_page():
    page = (Path(__file__).parent.parent / "docs" / "explanations" / "tilegram-format.md").read_text(encoding="utf-8")
    document = json.loads(page.split("```json\n")[2].split("```")[0])
    jsonschema.validate(document, tilegram_schema())
    result = SymbolCartogram.from_tilegram(document).layout_result
    assert result.projection == "sphere"
    assert result.regions_gdf.tile_count.tolist() == [2, 1]


@pytest.mark.parametrize("projection", ["sphere", "EPSG:8857"])
@pytest.mark.parametrize("show_symbols", [True, False])
def test_plots_of_positions_need_reference_outlines(projection, show_symbols):
    document = _without_references(projection)
    loaded = SymbolCartogram.from_tilegram(document)
    plt.close("all")
    for plot in (
        lambda: plot_displacement(loaded, show_symbols=show_symbols),
        lambda: plot_adjacency(loaded, use_original_positions=True, show_symbols=show_symbols),
        lambda: plot_adjacency(loaded, use_original_positions=True, original_gdf=loaded._source_gdf),
        lambda: plot_comparison(loaded._source_gdf, loaded),
    ):
        with pytest.raises(ValueError, match="reference outlines"):
            plot()
    assert plt.get_fignums() == []  # nothing was drawn
    assert np.isnan(loaded.get_displacement_vectors()).all()


@pytest.mark.parametrize("projection", ["sphere", "EPSG:8857"])
def test_applying_a_tilegram_without_references_keeps_the_positions(projection):
    computed = _computed_in(projection)
    document = computed.to_tilegram()
    document.pop("references")
    applied = computed.apply_tilegram(document)
    plot_displacement(applied)
    plot_adjacency(applied, use_original_positions=True)
    plt.close("all")


@pytest.mark.parametrize("projection", ["sphere", "EPSG:8857"])
@pytest.mark.parametrize("view", ["auto", "EPSG:4326", "+proj=ortho +lon_0=10"])
def test_plots_skip_regions_without_a_reference_outline(projection, view):
    document = _computed_in(projection).to_tilegram()
    shapes = document["references"][0]["shapes"]
    document["references"][0]["shapes"] = shapes[: len(shapes) // 2]
    loaded = SymbolCartogram.from_tilegram(document)
    plot_displacement(loaded, projection=view)
    plot_adjacency(loaded, use_original_positions=True, projection=view)
    plot_adjacency(loaded, use_original_positions=True, original_gdf=loaded._source_gdf, projection=view)
    plt.close("all")


@pytest.mark.parametrize("kwargs", [{}, {"tile_count": "n"}, {"group_by": "side"}], ids=["one", "count", "group"])
def test_square_tiles_are_a_sphere_lattice_with_corner_edges(kwargs):
    computed = create_symbol_cartogram(
        _belt(), "value", layout=TileLayout(tiling="square"), projection="sphere", show_progress=False, **kwargs
    )
    document = json.loads(json.dumps(computed.to_tilegram()))
    jsonschema.validate(document, tilegram_schema())
    lattice = document["lattice"]
    assert lattice["type"] == "sphere"
    assert {len(tile["corners"]) for tile in lattice["tiles"]} == {4}
    k = computed.layout_result._grid[0]
    assert len(lattice["edges"]) == 12 * k * k
    assert len(lattice["corner_edges"]) == 12 * k * k - 12
    assert not {tuple(e) for e in lattice["edges"]} & {tuple(e) for e in lattice["corner_edges"]}

    loaded = SymbolCartogram.from_tilegram(document)
    assert type(loaded.layout_result.canonical_symbol).__name__ == "SquareSymbol"
    assert loaded.to_tilegram()["lattice"] == lattice
    assert _counts(loaded) == _counts(computed)
    _same_symbols(computed.apply_tilegram(document), computed)


def test_hexagon_tiles_have_no_corner_edges(document):
    assert "corner_edges" not in document["lattice"]
