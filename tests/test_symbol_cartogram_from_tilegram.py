"""SymbolCartogram.from_tilegram: cartograms of tilegram documents from any producer."""

from __future__ import annotations

import copy
import json

import jsonschema
import matplotlib
import numpy as np
import pytest
from shapely.geometry import box

matplotlib.use("Agg")

from carto_flow.symbol_cartogram import SymbolCartogram, tilegram_schema

SQUARE = [[0, 0], [1, 0], [1, 1], [0, 1]]
NEAR = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]]
CORNERS = [[1, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0]]


def _squares(assignment: list, regions: list, **extra) -> dict:
    """A minimal document on a square lattice."""
    prototile = {"polygon": SQUARE, "center": [0.5, 0.5], "neighbors": NEAR, "corner_neighbors": CORNERS}
    return {
        "format": "tilegram",
        "version": "1.0",
        "lattice": {"type": "periodic", "basis": [[1, 0], [0, 1]], "prototiles": [prototile]},
        "regions": regions,
        "assignment": [[[i, j, 0], r] for (i, j), r in assignment],
        **extra,
    }


def _ring_document() -> dict:
    """Region ``a`` on the eight tiles around the empty tile (1, 1)."""
    ring = [(i, j) for j in range(3) for i in range(3) if (i, j) != (1, 1)]
    return _squares([(cell, "a") for cell in ring], [{"id": "a"}])


def _octagons() -> dict:
    """A lattice of two shapes with different neighbor counts: octagons and the squares between them."""
    c = 1 - 1 / np.sqrt(2)
    octagon = [[c, 0], [2 - c, 0], [2, c], [2, 2 - c], [2 - c, 2], [c, 2], [0, 2 - c], [0, c]]
    square = [[2, 2 - c], [2 + c, 2], [2, 2 + c], [2 - c, 2]]
    doc = _squares([], [{"id": "o"}, {"id": "s"}])
    doc["lattice"] = {
        "type": "periodic",
        "basis": [[2, 0], [0, 2]],
        "prototiles": [
            {
                "polygon": octagon,
                "center": [1, 1],
                "neighbors": [
                    [1, 0, 0],
                    [-1, 0, 0],
                    [0, 1, 0],
                    [0, -1, 0],
                    [0, 0, 1],
                    [-1, 0, 1],
                    [0, -1, 1],
                    [-1, -1, 1],
                ],
            },
            {"polygon": square, "center": [2, 2], "neighbors": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]]},
        ],
    }
    doc["assignment"] = [[[0, 0, 0], "o"], [[0, 0, 1], "s"]]
    return doc


def _explicit() -> dict:
    """Four tiles of different sizes in a row."""
    tiles = [box(0, 0, 2, 2), box(2, 0, 3, 2), box(3, 0, 4, 2), box(4, 0, 6, 2)]
    doc = _squares([], [{"id": "a", "tiles": 2}, {"id": "b", "tiles": 1}])
    doc["lattice"] = {
        "type": "explicit",
        "tiles": [
            {"polygon": [list(c) for c in t.exterior.coords][:-1], "center": list(t.centroid.coords[0])} for t in tiles
        ],
        "edges": [[0, 1], [1, 2], [2, 3]],
    }
    doc["assignment"] = [[0, "a"], [1, "a"], [3, "b"]]
    return doc


def _tiles_of(cartogram: SymbolCartogram) -> list:
    return list(cartogram.layout_result.tiles_gdf.geometry)


# --- Loading ---------------------------------------------------------------------------------


def test_minimal_document():
    doc = _squares([((0, 0), "x"), ((1, 0), "y"), ((2, 0), "y")], [{"id": "x"}, {"id": "y"}])
    jsonschema.validate(doc, tilegram_schema())
    cartogram = SymbolCartogram.from_tilegram(doc)
    result = cartogram.layout_result
    assert result.layout_type == "tilegram"
    assert cartogram.symbols["original_index"].tolist() == [0, 1, 1]
    assert cartogram.to_geodataframe().geometry.area.tolist() == pytest.approx([1.0, 1.0, 1.0])
    assert result.counts.tolist() == [1, 2]
    assert result.regions_gdf.index.tolist() == ["x", "y"]
    assert np.isnan(cartogram.symbols["_displacement"]).all()
    assert result.metrics.algorithm.n_land_holes is None
    assert result.metrics.converged
    cartogram.plot()
    cartogram.plot_tiling()
    cartogram.restyle(symbol="circle").plot()


def test_properties_name_group_and_scale():
    regions = [
        {"id": "x", "name": "Ex", "group": "north", "properties": {"pop": 3}, "scale": 0.5},
        {"id": "y", "properties": {"pop": 5, "extra": "e"}},
    ]
    cartogram = SymbolCartogram.from_tilegram(_squares([((0, 0), "x"), ((1, 0), "y")], regions))
    data = cartogram._source_gdf
    assert data.loc["x", ["name", "group", "pop"]].tolist() == ["Ex", "north", 3]
    assert data.loc["y", "extra"] == "e"
    assert cartogram.symbols.geometry.area.tolist() == pytest.approx([0.25, 1.0])
    assert cartogram.layout_result.regions_gdf.group_id.tolist() == [0, 1]
    cartogram.plot(facecolor="pop")


def test_references_give_input_geometry():
    shapes = [{"region": "x", "polygons": [[[[0, 0], [1, 0], [1, 1], [0, 1]]]]}]
    doc = _squares(
        [((3, 0), "x"), ((4, 0), "y")], [{"id": "x"}, {"id": "y"}], references=[{"id": "in", "shapes": shapes}]
    )
    cartogram = SymbolCartogram.from_tilegram(doc)
    assert cartogram.symbols["_displacement"].iloc[0] == pytest.approx(3.0)
    assert np.isnan(cartogram.symbols["_displacement"].iloc[1])
    assert cartogram.placement_metrics["displacement_mean"] == pytest.approx(3.0)
    assert cartogram.layout_result.metrics.algorithm.n_land_holes == 0


def test_hole_and_split_region_without_window():
    result = SymbolCartogram.from_tilegram(_ring_document()).layout_result
    assert result.metrics.algorithm.n_holes == 1
    assert result.metrics.algorithm.n_split_groups == 0
    split = SymbolCartogram.from_tilegram(_squares([((0, 0), "a"), ((5, 0), "a")], [{"id": "a"}]))
    assert split.layout_result.metrics.algorithm.n_split_groups == 1
    assert split.layout_result.metrics.algorithm.n_holes == 0


def test_lattice_with_two_shapes():
    cartogram = SymbolCartogram.from_tilegram(_octagons())
    areas = cartogram.symbols.geometry.area.tolist()
    assert areas == pytest.approx([4 - 2 * (1 - 1 / np.sqrt(2)) ** 2, 2 * (1 - 1 / np.sqrt(2)) ** 2])
    for symbol, tile in zip(cartogram.symbols.geometry, _tiles_of(cartogram), strict=True):
        assert symbol.symmetric_difference(tile).area < 1e-9
    assert cartogram.layout_result.metrics.algorithm.n_holes == 0
    cartogram.restyle(symbol="circle").plot()


def test_explicit_lattice():
    doc = _explicit()
    jsonschema.validate(doc, tilegram_schema())
    cartogram = SymbolCartogram.from_tilegram(doc)
    assert cartogram.symbols.geometry.area.tolist() == pytest.approx([4.0, 2.0, 4.0])
    for symbol, tile in zip(cartogram.symbols.geometry, _tiles_of(cartogram), strict=True):
        assert symbol.symmetric_difference(tile).area < 1e-9
    assert cartogram.layout_result.metrics.algorithm.n_holes == 0


def test_window_limits_the_tiles():
    doc = _squares([((0, 0), "x")], [{"id": "x"}])
    doc["lattice"]["window"] = [[0, 0, 0], [1, 0, 0]]
    assert SymbolCartogram.from_tilegram(doc).layout_result.tiling_result.n_tiles == 2
    doc["assignment"] = [[[2, 0, 0], "x"]]
    with pytest.raises(ValueError, match="not in the lattice or its window"):
        SymbolCartogram.from_tilegram(doc)


def test_free_tile_counts_are_not_checked():
    doc = _squares([((0, 0), "x")], [{"id": "x", "tiles": 3}])
    with pytest.raises(ValueError, match="'x' has 1 of 3"):
        SymbolCartogram.from_tilegram(doc)
    doc["constraints"] = {"tile_counts": "free"}
    result = SymbolCartogram.from_tilegram(doc).layout_result
    assert result.regions_gdf.target_count.tolist() == [3]
    assert result.metrics.algorithm.regions_correct == 0


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.update(format="map"), "Not a tilegram"),
        (lambda d: d.update(version="2.0"), "Unsupported"),
        (lambda d: d.pop("lattice"), "'lattice' must be"),
        (lambda d: d["lattice"].pop("basis"), "no field 'basis'"),
        (lambda d: d["lattice"].update(basis=[[1, 0], [2, 0]]), "independent"),
        (lambda d: d["lattice"]["prototiles"][0].update(polygon=[[0, 0], [1, 0], [2, 0]]), "with an area"),
        (lambda d: d.update(regions=[{"id": "x"}, {"id": "x"}]), "duplicate region ids"),
        (lambda d: d.update(regions=[{"id": 1}]), "text 'id'"),
        (lambda d: d["assignment"].append([[0, 0, 0], "x"]), "used more than once"),
        (lambda d: d["assignment"].append([[1, 0, 0], "z"]), "not in the data: z"),
        (lambda d: d["assignment"].append("tile"), "malformed assignment"),
        (lambda d: d.update(assignment=[]), "no tile is assigned"),
        (lambda d: d.update(relations=[{"a": "x", "b": "q"}]), "must name two regions"),
    ],
)
def test_invalid_documents(change, message):
    doc = _squares([((0, 0), "x")], [{"id": "x"}])
    change(doc)
    with pytest.raises(ValueError, match=message):
        SymbolCartogram.from_tilegram(doc)


def test_document_must_be_a_dictionary():
    with pytest.raises(TypeError):
        SymbolCartogram.from_tilegram([])


# --- Export, apply, save ---------------------------------------------------------------------


def test_export_keeps_every_field():
    doc = _squares([((0, 0), "x")], [{"id": "x", "color": "red", "ext": {"me": {"a": 1}}}], title="T")
    doc["note"] = "unknown field"
    original = copy.deepcopy(doc)
    cartogram = SymbolCartogram.from_tilegram(doc)
    assert doc == original
    out = cartogram.to_tilegram()
    assert out.pop("producer")["name"] == "carto-flow"
    assert out == original


def test_export_writes_columns_of_the_data():
    cartogram = SymbolCartogram.from_tilegram(_squares([((0, 0), "x")], [{"id": "x", "properties": {"a": 1}}]))
    cartogram._source_gdf["label"] = ["Ex"]
    region = cartogram.to_tilegram(name="label", properties=["label"], title="New")["regions"][0]
    assert region == {"id": "x", "properties": {"a": 1, "label": "Ex"}, "name": "Ex"}
    with pytest.raises(ValueError, match="not in the data"):
        cartogram.to_tilegram(properties=["missing"])


def test_apply_edited_document():
    cartogram = SymbolCartogram.from_tilegram(_explicit()).restyle(scale=0.5)
    cartogram._source_gdf = SymbolCartogram.from_tilegram(_explicit())._source_gdf.assign(mine=[1, 2])
    edited = cartogram.to_tilegram()
    edited["assignment"] = [[0, "a"], [1, "a"], [2, "b"]]
    edited["regions"].reverse()
    applied = cartogram.apply_tilegram(edited)
    assert applied.layout_result.assignments.tolist() == [0, 1, 2]
    assert applied.symbols.geometry.area.tolist() == pytest.approx([1.0, 0.5, 0.5])
    assert applied._source_gdf is cartogram._source_gdf
    assert applied.to_tilegram()["assignment"] == edited["assignment"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d["assignment"].pop(), "'b' has 0 of 1"),
        (lambda d: d["regions"].append({"id": "c"}), "not in the data: c"),
        (lambda d: d["lattice"]["tiles"][0].update(polygon=[[0, 0], [1, 0], [1, 1]]), "lattice differs"),
    ],
)
def test_apply_rejects_other_data(change, message):
    cartogram = SymbolCartogram.from_tilegram(_explicit())
    document = cartogram.to_tilegram()
    change(document)
    with pytest.raises(ValueError, match=message):
        cartogram.apply_tilegram(document)


def test_apply_without_window_may_use_any_tile():
    cartogram = SymbolCartogram.from_tilegram(_ring_document())
    document = cartogram.to_tilegram()
    document["assignment"][0] = [[40, 40, 0], "a"]
    assert cartogram.apply_tilegram(document).layout_result.metrics.algorithm.n_split_groups == 1


@pytest.mark.parametrize("make", [_ring_document, _octagons, _explicit])
def test_save_and_load(tmp_path, make):
    cartogram = SymbolCartogram.from_tilegram(make())
    path = tmp_path / "cartogram.json"
    cartogram.save(path)
    loaded = SymbolCartogram.load(path)
    assert loaded.layout_result.layout_type == "tilegram"
    assert loaded.layout_result.metrics == cartogram.layout_result.metrics
    assert loaded.to_tilegram() == cartogram.to_tilegram()
    assert np.allclose(loaded.restyle().symbols.geometry.area, cartogram.symbols.geometry.area)
    json.loads(path.read_text())
