"""SymbolCartogram.from_tilegram: cartograms of tilegram documents from any producer."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import geopandas as gpd
import jsonschema
import matplotlib
import numpy as np
import pytest
import shapely
from shapely.geometry import box

matplotlib.use("Agg")

from carto_flow.symbol_cartogram import SymbolCartogram, TileLayout, create_symbol_cartogram, tilegram_schema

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
    cartogram = SymbolCartogram.from_tilegram(doc, spacing=0)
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
        {"id": "x", "name": "Ex", "group": "north", "properties": {"pop": 3}},
        {"id": "y", "properties": {"pop": 5, "extra": "e"}},
    ]
    doc = _squares([((0, 0), "x"), ((1, 0), "y")], regions, groups=[{"id": "north", "name": "North"}])
    cartogram = SymbolCartogram.from_tilegram(doc, spacing=0)
    data = cartogram._source_gdf
    assert data.loc["x", ["name", "group", "pop"]].tolist() == ["Ex", "north", 3]
    assert data.loc["y", "extra"] == "e"
    assert cartogram.symbols.geometry.area.tolist() == pytest.approx([1.0, 1.0])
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
    cartogram = SymbolCartogram.from_tilegram(_octagons(), spacing=0)
    areas = cartogram.symbols.geometry.area.tolist()
    assert areas == pytest.approx([4 - 2 * (1 - 1 / np.sqrt(2)) ** 2, 2 * (1 - 1 / np.sqrt(2)) ** 2])
    for symbol, tile in zip(cartogram.symbols.geometry, _tiles_of(cartogram), strict=True):
        assert symbol.symmetric_difference(tile).area < 1e-9
    assert cartogram.layout_result.metrics.algorithm.n_holes == 0
    cartogram.restyle(symbol="circle").plot()


def test_explicit_lattice():
    doc = _explicit()
    jsonschema.validate(doc, tilegram_schema())
    cartogram = SymbolCartogram.from_tilegram(doc, spacing=0)
    assert cartogram.symbols.geometry.area.tolist() == pytest.approx([4.0, 2.0, 4.0])
    for symbol, tile in zip(cartogram.symbols.geometry, _tiles_of(cartogram), strict=True):
        assert symbol.symmetric_difference(tile).area < 1e-9
    assert cartogram.layout_result.metrics.algorithm.n_holes == 0


def test_any_number_of_tiles_is_loaded():
    regions = [{"id": "x", "tiles": 3}, {"id": "y", "tiles": 1}]
    result = SymbolCartogram.from_tilegram(_squares([((0, 0), "x")], regions)).layout_result
    assert result.regions_gdf.target_count.tolist() == [3, 1]
    assert result.regions_gdf.tile_count.tolist() == [1, 0]
    assert result.metrics.algorithm.regions_correct == 0


def test_document_without_any_tile():
    cartogram = SymbolCartogram.from_tilegram(_squares([], [{"id": "x", "tiles": 2}]))
    assert len(cartogram.symbols) == 0
    assert cartogram.to_tilegram()["assignment"] == []


def test_center_is_used_as_given():
    doc = _squares([((0, 0), "x")], [{"id": "x"}])
    doc["lattice"]["prototiles"][0]["center"] = [0.25, 0.75]
    cartogram = SymbolCartogram.from_tilegram(doc, spacing=0)
    assert cartogram.symbols[["_symbol_x", "_symbol_y"]].iloc[0].tolist() == [0.25, 0.75]
    assert cartogram.symbols.geometry.iloc[0].bounds == pytest.approx((0, 0, 1, 1))


def test_unreadable_crs_is_ignored_with_a_warning():
    doc = _squares([((0, 0), "x")], [{"id": "x"}], crs="a local grid in millimetres")
    with pytest.warns(UserWarning, match="crs"):
        cartogram = SymbolCartogram.from_tilegram(doc)
    assert cartogram.symbols.crs is None and "crs" not in cartogram.to_tilegram()
    doc["crs"] = "EPSG:5070"
    assert SymbolCartogram.from_tilegram(doc).symbols.crs.to_epsg() == 5070


def test_group_pieces():
    """Two regions of a group that do not touch split it, unless the group need not be contiguous."""
    regions = [{"id": "x", "group": "g"}, {"id": "y", "group": "g"}]
    doc = _squares([((0, 0), "x"), ((3, 0), "y")], regions, groups=[{"id": "g"}])
    metrics = SymbolCartogram.from_tilegram(doc).layout_result.metrics.algorithm
    assert (metrics.n_split_groups, metrics.n_stray_tiles) == (1, 1)
    doc["groups"][0]["contiguous"] = False
    assert SymbolCartogram.from_tilegram(doc).layout_result.metrics.algorithm.n_split_groups == 0


def test_each_region_of_a_group_is_checked():
    regions = [{"id": "x", "group": "g"}, {"id": "y", "group": "g"}]
    doc = _squares([((0, 0), "x"), ((1, 0), "y"), ((2, 0), "x")], regions, groups=[{"id": "g"}])
    metrics = SymbolCartogram.from_tilegram(doc).layout_result.metrics.algorithm
    assert (metrics.n_split_groups, metrics.n_stray_tiles) == (1, 1)


@pytest.mark.parametrize(("size", "split"), [(1.0, 0), (0.01, 1)], ids=["large part", "small island"])
def test_only_land_large_enough_for_a_tile_is_a_piece(size, split):
    outline = [[[[0, 0], [2, 0], [2, 1], [0, 1]]], [[[6, 0], [6 + size, 0], [6 + size, size], [6, size]]]]
    doc = _squares(
        [((0, 0), "x"), ((3, 0), "x")],
        [{"id": "x"}],
        references=[{"id": "in", "shapes": [{"region": "x", "polygons": outline}]}],
    )
    assert SymbolCartogram.from_tilegram(doc).layout_result.metrics.algorithm.n_split_groups == split


@pytest.mark.parametrize(
    ("kind", "reference"),
    [("periodic", 0), ("explicit", [0, 0, 0])],
)
def test_schema_ties_the_tile_reference_to_the_lattice(kind, reference):
    doc = _squares([((0, 0), "x")], [{"id": "x"}]) if kind == "periodic" else _explicit()
    jsonschema.validate(doc, tilegram_schema())
    doc["assignment"][0][0] = reference
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(doc, tilegram_schema())


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.update(format="map"), "Not a tilegram"),
        (lambda d: d.update(version="2.0"), "Unsupported"),
        (lambda d: d.update(version="1"), "major.minor"),
        (lambda d: d.pop("lattice"), "no field 'lattice'"),
        (lambda d: d["lattice"].pop("basis"), "no field 'basis'"),
        (lambda d: d["lattice"].update(basis=[[1, 0], [2, 0]]), "independent"),
        (lambda d: d["lattice"]["prototiles"][0].update(polygon=[[0, 0], [1, 0], [2, 0]]), "'polygon' has a wrong"),
        (lambda d: d["lattice"]["prototiles"][0].pop("center"), "no field 'center'"),
        (lambda d: d["lattice"]["prototiles"][0]["neighbors"].pop(), "'neighbors' disagree"),
        (lambda d: d["lattice"]["prototiles"][0]["neighbors"].append([1, 0, 4]), "prototile that does not exist"),
        (lambda d: d.update(regions=[{"id": "x"}, {"id": "x"}]), "duplicate region ids"),
        (lambda d: d.update(regions=[{"id": 1}]), "'id' has a wrong value"),
        (lambda d: d.update(regions=[{"id": "x", "tiles": 1.5}]), "'tiles' has a wrong value"),
        (lambda d: d.update(regions=[{"id": "x", "group": "g"}]), "not in 'groups': g"),
        (lambda d: d.update(groups=[{"id": "g"}, {"id": "g"}]), "duplicate group ids"),
        (lambda d: d["assignment"].append([[0, 0, 0], "x"]), "used more than once"),
        (lambda d: d["assignment"].append([[1, 0, 0], "z"]), "not in 'regions': z"),
        (lambda d: d["assignment"].append([[1.5, 0, 0], "x"]), "not a tile of the lattice"),
        (lambda d: d["assignment"].append("tile"), "malformed assignment"),
        (lambda d: d.update(relations=[{"a": "x", "b": "q"}]), "relations name regions"),
        (lambda d: d.update(relations=[{"a": "x", "b": "x", "weight": 7}]), "'weight' has a wrong value"),
        (lambda d: d.update(references=[{"id": "r", "shapes": [{"region": "q", "polygons": []}]}]), "shapes name"),
        (lambda d: d.update(crs=5), "'crs' has a wrong value"),
        (lambda d: d.update(producer={"name": 1}), "'producer' has a wrong value"),
        (lambda d: d["lattice"].update(basis=[[1, 0], [1, 1e-12]]), "independent"),
        (lambda d: d["lattice"]["prototiles"][0].update(polygon=[[0, 0], [1, 0], [2, 1e-12]]), "'polygon' has a wrong"),
        (
            lambda d: d.update(references=[{"id": "r", "shapes": [{"group": "q", "polygons": []}]}]),
            "not in 'groups': q",
        ),
    ],
)
def test_invalid_documents(change, message):
    doc = _squares([((0, 0), "x")], [{"id": "x"}])
    doc["lattice"]["prototiles"][0]["neighbors"] = list(NEAR)
    change(doc)
    with pytest.raises(ValueError, match=message):
        SymbolCartogram.from_tilegram(doc)


def test_document_must_be_a_dictionary():
    with pytest.raises(TypeError):
        SymbolCartogram.from_tilegram([])


# --- Export, apply, save ---------------------------------------------------------------------


def test_export_keeps_the_fields_in_use():
    regions = [{"id": "x", "color": "red", "ext": {"me": {"a": 1}}, "group": "g", "name": "Ex"}]
    doc = _squares([((0, 0), "x")], regions, groups=[{"id": "g", "contiguous": False}], title="T")
    doc["note"] = "unknown field"
    original = copy.deepcopy(doc)
    cartogram = SymbolCartogram.from_tilegram(doc)
    assert doc == original
    out = cartogram.to_tilegram()
    assert out["regions"] == [{"id": "x", "group": "g", "name": "Ex"}]
    assert out["groups"] == [{"id": "g", "contiguous": False}]
    assert "note" not in out and "title" not in out
    ring = out["lattice"]["prototiles"][0]["polygon"]
    assert ring[0] == ring[-1] and len(ring) == 5
    jsonschema.validate(out, tilegram_schema())


def test_export_writes_columns_of_the_data():
    cartogram = SymbolCartogram.from_tilegram(_squares([((0, 0), "x")], [{"id": "x", "properties": {"a": 1}}]))
    cartogram._source_gdf["label"] = ["Ex"]
    region = cartogram.to_tilegram(name="label", properties=["label"], title="New")["regions"][0]
    assert region == {"id": "x", "properties": {"a": 1, "label": "Ex"}, "name": "Ex"}
    with pytest.raises(ValueError, match="'missing' is not in"):
        cartogram.to_tilegram(properties=["missing"])


def test_apply_edited_document():
    cartogram = SymbolCartogram.from_tilegram(_explicit(), spacing=0).restyle(scale=0.5)
    cartogram._source_gdf = SymbolCartogram.from_tilegram(_explicit(), spacing=0)._source_gdf.assign(mine=[1, 2])
    edited = cartogram.to_tilegram()
    edited["assignment"] = [[0, "a"], [1, "a"], [2, "b"]]
    edited["regions"].reverse()
    edited["ext"] = {"me": {}}
    applied = cartogram.apply_tilegram(edited)
    assert applied.layout_result.assignments.tolist() == [0, 1, 2]
    assert applied.symbols.geometry.area.tolist() == pytest.approx([1.0, 0.5, 0.5])
    assert applied._source_gdf is cartogram._source_gdf
    assert applied.to_tilegram()["assignment"] == edited["assignment"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d["assignment"].pop(), "'b' has 0 of 1"),
        (lambda d: d["regions"].append({"id": "c"}), "not in the cartogram: c"),
        (lambda d: d["lattice"]["tiles"][0].update(polygon=[[0, 0], [1, 0], [1, 1]]), "lattice differs"),
    ],
)
def test_apply_rejects_other_data(change, message):
    cartogram = SymbolCartogram.from_tilegram(_explicit())
    document = cartogram.to_tilegram()
    change(document)
    with pytest.raises(ValueError, match=message):
        cartogram.apply_tilegram(document)


def test_apply_to_a_periodic_lattice_may_use_any_tile():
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


def test_example_of_the_format_page():
    page = (Path(__file__).parent.parent / "docs" / "explanations" / "tilegram-format.md").read_text(encoding="utf-8")
    document = json.loads(page.split("```json\n")[1].split("```")[0])
    jsonschema.validate(document, tilegram_schema())
    result = SymbolCartogram.from_tilegram(document).layout_result
    assert result.counts.tolist() == [2, 2]
    assert result.regions_gdf.tile_count.tolist() == [3]


# --- The tiles of a cartogram: those of the file ---------------------------------------------


def test_without_a_canvas_only_the_assigned_tiles_are_loaded():
    cartogram = SymbolCartogram.from_tilegram(_ring_document())
    result = cartogram.layout_result

    assert result.tiling_result.n_tiles == result.metrics.algorithm.n_tiles == 8
    assert result.metrics.algorithm.n_holes == 1  # the empty place inside the ring is no tile of the cartogram
    assert "canvas" not in cartogram.to_tilegram()["lattice"]
    cartogram.layout_result.plot_tiling(cartogram)


@pytest.mark.parametrize("canvas", [[[0, 0, 0, 3]], []])
def test_document_without_any_assignment(canvas):
    document = _squares([], [{"id": "x"}])
    document["lattice"]["canvas"] = canvas
    cartogram = SymbolCartogram.from_tilegram(document)

    assert cartogram.layout_result.tiling_result.n_tiles == sum(last - first + 1 for _, _, first, last in canvas)
    cartogram.layout_result.plot_tiling(cartogram)


def test_a_tile_assigned_outside_the_canvas_joins_it():
    document = _ring_document()
    document["lattice"]["canvas"] = [[0, 0, 0, 2]]
    jsonschema.validate(document, tilegram_schema())

    cartogram = SymbolCartogram.from_tilegram(document)

    assert cartogram.layout_result.tiling_result.n_tiles == 8
    assert cartogram.to_tilegram()["lattice"]["canvas"] == [[0, 0, 0, 2], [1, 0, 0, 0], [1, 0, 2, 2], [2, 0, 0, 2]]
    moved = copy.deepcopy(cartogram.to_tilegram())
    moved["assignment"][0] = [[5, 5, 0], "a"]
    edited = cartogram.apply_tilegram(moved)
    assert edited.layout_result.tiling_result.n_tiles == 9
    assert [5, 0, 5, 5] in edited.to_tilegram()["lattice"]["canvas"]


@pytest.mark.parametrize("run", [[0, 0, 3, 1], [0, 1, 0, 1], [0, 0, 0]])
def test_invalid_canvas(run):
    document = _ring_document()
    document["lattice"]["canvas"] = [run]

    with pytest.raises(ValueError, match="'canvas'"):
        SymbolCartogram.from_tilegram(document)


@pytest.mark.parametrize("tiling", ["hexagon", "square", "triangle"])
def test_a_computed_layout_is_loaded_with_its_tiles(tiling, tmp_path):
    geoms = [shapely.segmentize(box(-180 + 30 * i, -10, -150 + 30 * i, 10), 1.0) for i in range(12)]
    computed = create_symbol_cartogram(
        gpd.GeoDataFrame(geometry=geoms, crs="EPSG:4326"),
        layout=TileLayout(tiling=tiling, tile_scale=0.5),
        projection="EPSG:8857",
        show_progress=False,
    )
    document = computed.to_tilegram()
    jsonschema.validate(document, tilegram_schema())

    loaded = SymbolCartogram.from_tilegram(document)
    loaded.save(tmp_path / "cartogram.json")

    saved = SymbolCartogram.load(tmp_path / "cartogram.json")
    expected = sorted(map(tuple, np.round(computed.layout_result.tiling_result.centers, 2)))
    for cartogram in (loaded, loaded.apply_tilegram(document), saved, saved.apply_tilegram(document)):
        assert sorted(map(tuple, np.round(cartogram.layout_result.tiling_result.centers, 2))) == expected
        cartogram.layout_result.plot_tiling(cartogram, projection="EPSG:4326")
    assert loaded.to_tilegram()["lattice"]["canvas"] == document["lattice"]["canvas"]


@pytest.mark.parametrize("tiling", ["hexagon", "square", "triangle"])
def test_gaps_without_a_canvas_are_those_of_the_computed_map(tiling):
    geoms = [box(i, j, i + 1, j + 1) for j in range(6) for i in range(6)]
    computed = create_symbol_cartogram(
        gpd.GeoDataFrame(geometry=geoms), layout=TileLayout(tiling=tiling, compactness=0.0), show_progress=False
    )
    cells = computed.layout_result.tiling_result.tile_set
    canvas = [[int(i), int(j), int(k)] for (i, j), k in zip(cells.cell, cells.aspect, strict=True)]
    centers = computed.layout_result.tiling_result.centers
    rng = np.random.default_rng(0)
    holes = 0
    for _ in range(5):
        document = computed.to_tilegram()
        # 36 of the 45 tiles nearest the middle: a block with empty places in it.
        block = np.argsort(np.linalg.norm(centers - centers.mean(axis=0), axis=1))[:45]
        for entry, t in zip(document["assignment"], rng.choice(block, 36, replace=False), strict=True):
            entry[0] = canvas[t]
        on_canvas = computed.apply_tilegram(document).layout_result.metrics.algorithm
        del document["lattice"]["canvas"]
        bare = SymbolCartogram.from_tilegram(document).layout_result.metrics.algorithm

        assert (bare.n_pockets, bare.n_holes, bare.n_land_holes) == (
            on_canvas.n_pockets,
            on_canvas.n_holes,
            on_canvas.n_land_holes,
        )
        holes += bare.n_holes
    assert holes > 0


def test_listed_tiles_beyond_the_map_are_shown_but_not_plotted_elsewhere():
    # Three squares on the Equal Earth map; the first one listed reaches beyond it.
    size = 1.0e6
    document = {
        "format": "tilegram",
        "version": "1.0",
        "crs": "EPSG:8857",
        "lattice": {
            "type": "explicit",
            "tiles": [
                {
                    "polygon": [[x, 0.0], [x + size, 0.0], [x + size, size], [x, size], [x, 0.0]],
                    "center": [x + size / 2, size / 2],
                }
                for x in [30.0e6, 0.0, size]
            ],
            "edges": [[1, 2], [0, 2]],
        },
        "regions": [{"id": "a"}],
        "assignment": [[2, "a"]],
    }

    cartogram = SymbolCartogram.from_tilegram(document)

    assert cartogram.layout_result.tiling_result.n_tiles == 3
    cartogram.layout_result.plot_tiling(cartogram)
    cartogram.layout_result.plot_tiling(cartogram, projection="EPSG:4326")


@pytest.mark.parametrize("canvas", [True, False])
def test_symbol_sizes_with_and_without_a_canvas(canvas):
    data = gpd.GeoDataFrame(
        {"v": np.arange(1.0, 10.0)}, geometry=[box(i, j, i + 1, j + 1) for j in range(3) for i in range(3)]
    )
    computed = create_symbol_cartogram(data, "v", layout="tiles", show_progress=False)
    document = computed.to_tilegram()
    if not canvas:
        del document["lattice"]["canvas"]

    sized = SymbolCartogram.from_tilegram(document, size="v")
    restyled = SymbolCartogram.from_tilegram(document).restyle(size="v")

    for cartogram in (sized, restyled, sized.apply_tilegram(document)):
        np.testing.assert_allclose(cartogram.symbols.geometry.area, computed.symbols.geometry.area)
