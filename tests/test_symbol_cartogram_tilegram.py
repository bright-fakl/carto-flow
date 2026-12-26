"""Tilegram document: export of a tile layout, import of the edited tiles, and the schema."""

from __future__ import annotations

import copy
import json
from decimal import Decimal

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import pyproj
import pytest
import shapely
from shapely import union_all
from shapely.geometry import LinearRing, box

matplotlib.use("Agg")

from carto_flow.geo_utils.sphere import _Inverse
from carto_flow.symbol_cartogram import (
    IsohedralTiling,
    SymbolCartogram,
    TileLayout,
    create_symbol_cartogram,
    tilegram_schema,
)


def _grid(nx: int, ny: int, x0: float = 0.0, y0: float = 0.0) -> list:
    return [box(x0 + i, y0 + j, x0 + i + 1, y0 + j + 1) for j in range(ny) for i in range(nx)]


def _gdf(geoms, **cols) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(cols, geometry=geoms)


def _make(kind: str = "single", tiling: str = "hexagon", **layout) -> SymbolCartogram:
    geoms = _grid(5, 4)
    if kind == "single":
        gdf = _gdf(geoms, v=np.arange(1.0, 21.0), name=[f"r{i}" for i in range(20)])
        return create_symbol_cartogram(gdf, "v", layout=TileLayout(tiling=tiling, **layout), show_progress=False)
    if kind == "count":
        gdf = _gdf(geoms + _grid(2, 2, x0=8.0), n=[2] * 20 + [3] * 4)
        return create_symbol_cartogram(
            gdf, tile_count="n", layout=TileLayout(tiling=tiling, compactness=0.6, **layout), show_progress=False
        )
    if kind == "group":
        groups = [f"g{(i // 2) % 3 + 3 * (j // 2)}" for j in range(4) for i in range(5)]
        gdf = _gdf(geoms, g=groups)
        return create_symbol_cartogram(
            gdf, group_by="g", layout=TileLayout(tiling=tiling, compactness=0.6, **layout), show_progress=False
        )
    raise ValueError(kind)


def _same_tiles(a: SymbolCartogram, b: SymbolCartogram) -> None:
    la, lb = a.layout_result, b.layout_result
    assert np.array_equal(la.assignments, lb.assignments)
    assert np.array_equal(la.source_indices, lb.source_indices)
    assert la.tiles_gdf.geometry_id.tolist() == lb.tiles_gdf.geometry_id.tolist()
    assert la.regions_gdf.drop(columns="geometry").equals(lb.regions_gdf.drop(columns="geometry"))
    assert la.metrics == lb.metrics
    assert np.allclose(a.symbols.geometry.area, b.symbols.geometry.area)
    assert np.allclose(a.symbols["_symbol_x"], b.symbols["_symbol_x"])


def _window(cartogram: SymbolCartogram) -> list[list[int]]:
    tile_set = cartogram.layout_result.tiling_result.tile_set
    return [
        [int(u), int(v), int(a)] for (u, v), a in zip(tile_set.cell.tolist(), tile_set.aspect.tolist(), strict=True)
    ]


def _free_tile(cartogram: SymbolCartogram, document: dict) -> list[int]:
    """A window tile that no region holds."""
    taken = {tuple(tile) for tile, _ in document["assignment"]}
    return next(t for t in _window(cartogram) if tuple(t) not in taken)


# --- Round trip ------------------------------------------------------------------------------


@pytest.mark.parametrize("tiling", ["hexagon", "square", "triangle", "quadrilateral"])
def test_round_trip_one_tile_per_region(tiling):
    cartogram = _make("single", tiling)
    document = json.loads(json.dumps(cartogram.to_tilegram()))
    _same_tiles(cartogram, cartogram.apply_tilegram(document))


@pytest.mark.parametrize("kind", ["count", "group"])
def test_round_trip_tile_count_and_group_by(kind):
    cartogram = _make(kind)
    document = json.loads(json.dumps(cartogram.to_tilegram()))
    _same_tiles(cartogram, cartogram.apply_tilegram(document))


def test_round_trip_rotated_and_offset_lattice():
    cartogram = _make("single", "triangle", rotation=17.0, offset=(0.3, 0.2))
    _same_tiles(cartogram, cartogram.apply_tilegram(cartogram.to_tilegram()))


def test_round_trip_with_null_sizes_and_string_labels():
    gdf = _gdf(_grid(4, 3), v=[1.0, 2.0, np.nan, 3.0] * 3)
    gdf.index = [f"id{i}" for i in range(12)]
    cartogram = create_symbol_cartogram(gdf, "v", layout=TileLayout(), show_progress=False)
    document = cartogram.to_tilegram()
    ids = [r["id"] for r in document["regions"]]
    assert ids == [f"id{i}" for i in range(12) if i % 4 != 2]
    assert {r for _, r in document["assignment"]} == set(ids)
    _same_tiles(cartogram, cartogram.apply_tilegram(document))


# --- Content of the document -----------------------------------------------------------------


def test_document_content():
    cartogram = _make("single", "triangle")
    document = cartogram.to_tilegram(properties=["v"], name="name", title="grid")
    assert document["format"] == "tilegram" and document["version"] == "1.0" and document["title"] == "grid"
    lattice = document["lattice"]
    assert lattice["type"] == "periodic" and len(lattice["prototiles"]) == 2
    first = document["regions"][3]
    assert first["id"] == "3" and first["tiles"] == 1 and first["name"] == "r3"
    assert first["properties"] == {"v": 4.0}
    assert "groups" not in document
    pairs = {(r["a"], r["b"]) for r in document["relations"]}
    assert ("0", "1") in pairs and ("0", "5") in pairs and ("0", "2") not in pairs
    shapes = document["references"][0]["shapes"]
    assert len(shapes) == 20 and shapes[0]["region"] == "0"
    # the prototile of the lattice is the tile of cell (0, 0): neighbors are given as cell offsets
    for tile in lattice["prototiles"]:
        assert len(tile["neighbors"]) == 3


def test_tile_count_and_group_by_in_the_document():
    document = _make("count").to_tilegram()
    assert [r["tiles"] for r in document["regions"]] == [2] * 20 + [3] * 4
    assert len(document["assignment"]) == 52
    document = _make("group").to_tilegram()
    assert {g["id"] for g in document["groups"]} == {r["group"] for r in document["regions"]}
    assert len(document["groups"]) == 6


def test_document_is_valid_against_the_schema():
    jsonschema = pytest.importorskip("jsonschema")
    schema = tilegram_schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)
    for kind, tiling in [("single", "hexagon"), ("single", "triangle"), ("count", "square"), ("group", "hexagon")]:
        validator.validate(_make(kind, tiling).to_tilegram(properties=["g"] if kind == "group" else None, name=None))


def test_schema_rejects_a_broken_document():
    jsonschema = pytest.importorskip("jsonschema")
    validator = jsonschema.Draft202012Validator(tilegram_schema())
    document = _make("single").to_tilegram()
    for key in ("format", "version", "lattice", "regions", "assignment"):
        broken = {k: v for k, v in document.items() if k != key}
        assert not validator.is_valid(broken)
    broken = copy.deepcopy(document)
    broken["assignment"][0] = [[1, 2], "0"]
    assert not validator.is_valid(broken)


def test_schema_accepts_an_explicit_lattice_and_unknown_fields():
    jsonschema = pytest.importorskip("jsonschema")
    document = {
        "format": "tilegram",
        "version": "1.3",
        "lattice": {
            "type": "explicit",
            "tiles": [{"polygon": [[0, 0], [1, 0], [0, 1]], "center": [0.3, 0.3]}] * 2,
            "edges": [[0, 1]],
        },
        "regions": [{"id": "a", "tiles": 1, "future": 1}],
        "assignment": [[0, "a"]],
        "something_new": {},
    }
    jsonschema.Draft202012Validator(tilegram_schema()).validate(document)


# --- Edits -----------------------------------------------------------------------------------


def test_edit_moves_a_tile_and_recomputes_the_metrics():
    cartogram = _make("single")
    document = cartogram.to_tilegram()
    free = _free_tile(cartogram, document)
    document["assignment"] = [[free if r == "0" else t, r] for t, r in document["assignment"]]
    edited = cartogram.apply_tilegram(document)
    centers = np.asarray(edited.layout_result.tiling_result.centers)
    moved = edited.layout_result.assignments[edited.layout_result.source_indices == 0][0]
    in_document = edited.layout_result.tiling_result.tile_set
    assert (*in_document.cell[moved].tolist(), int(in_document.aspect[moved])) == tuple(free)
    assert np.allclose(edited.symbols.geometry.iloc[0].centroid.coords[0], centers[moved], atol=1e-6)
    assert cartogram.layout_result.assignments is not edited.layout_result.assignments
    assert edited.layout_result.metrics.algorithm.regions_correct == 20


def test_swapping_tiles_between_regions():
    cartogram = _make("single")
    document = cartogram.to_tilegram()
    entries = document["assignment"]
    entries[0][1], entries[19][1] = entries[19][1], entries[0][1]
    edited = cartogram.apply_tilegram(document)
    assert edited.layout_result.tiles_gdf.geometry_id.tolist() == list(range(20))
    tile_of = dict(
        zip(edited.layout_result.source_indices.tolist(), edited.layout_result.assignments.tolist(), strict=False)
    )
    old_of = dict(
        zip(cartogram.layout_result.source_indices.tolist(), cartogram.layout_result.assignments.tolist(), strict=False)
    )
    assert tile_of[0] == old_of[19] and tile_of[19] == old_of[0]


def test_splitting_a_group_is_counted():
    cartogram = _make("group")
    document = cartogram.to_tilegram()
    assert cartogram.layout_result.metrics.algorithm.n_split_groups == 0
    by_group: dict[str, list[int]] = {}
    group_of = {r["id"]: r["group"] for r in document["regions"]}
    for i, (_, region) in enumerate(document["assignment"]):
        by_group.setdefault(group_of[region], []).append(i)
    g0, g1 = list(by_group.values())[:2]
    # swap one tile of each group with a tile of the other that is far away: the groups split
    far = max(
        g1,
        key=lambda i: np.hypot(*(np.subtract(document["assignment"][i][0][:2], document["assignment"][g0[0]][0][:2]))),
    )
    a, b = document["assignment"][g0[0]], document["assignment"][far]
    a[1], b[1] = b[1], a[1]
    edited = cartogram.apply_tilegram(document)
    metrics = edited.layout_result.metrics.algorithm
    assert metrics.n_split_groups >= 1 and metrics.n_stray_tiles >= 1
    assert not edited.layout_result.metrics.converged


def test_a_hole_is_counted():
    cartogram = _make("single")
    document = cartogram.to_tilegram()
    tiling = cartogram.layout_result.tiling_result
    cell, aspect = tiling.tile_set.cell, tiling.tile_set.aspect
    key = [[int(u), int(v), int(a)] for (u, v), a in zip(cell.tolist(), aspect.tolist(), strict=False)]
    used = {tuple(t) for t, _ in document["assignment"]}
    adjacency = tiling.adjacency.tocsr()
    inner = next(
        key[t]
        for t in range(len(key))
        if tuple(key[t]) in used
        and all(tuple(key[n]) in used for n in adjacency.indices[adjacency.indptr[t] : adjacency.indptr[t + 1]])
    )
    free = _free_tile(cartogram, document)
    document["assignment"] = [[free if t == inner else t, r] for t, r in document["assignment"]]
    edited = cartogram.apply_tilegram(document)
    assert edited.layout_result.metrics.algorithm.n_holes == 1


def test_edits_and_unknown_fields_are_ignored():
    cartogram = _make("single")
    document = cartogram.to_tilegram()
    document["edits"] = [{"op": "swap", "changes": []}]
    document["version"] = "1.7"
    document["ext"] = {"editor": {"state": 1}}
    document["regions"][0]["future"] = True
    _same_tiles(cartogram, cartogram.apply_tilegram(document))


# --- Result behaves like a computed one ------------------------------------------------------


@pytest.mark.parametrize("kind", ["single", "count", "group"])
def test_applied_result_plots_restyles_and_saves(kind, tmp_path):
    cartogram = _make(kind)
    edited = cartogram.apply_tilegram(cartogram.to_tilegram())
    assert edited.styling is cartogram.styling or edited.styling == cartogram.styling
    assert len(edited.symbols) == len(cartogram.symbols)
    edited.plot()
    edited.plot_tiling()
    edited.restyle(symbol="circle")
    edited.to_geodataframe()
    edited.to_geojson()
    path = tmp_path / "edited.json"
    edited.save(path)
    loaded = SymbolCartogram.load(path)
    assert np.allclose(loaded.symbols.geometry.area, edited.symbols.geometry.area)
    loaded.plot()


def test_applied_result_can_be_exported_again():
    cartogram = _make("single")
    document = cartogram.to_tilegram()
    entries = document["assignment"]
    entries[0][1], entries[1][1] = entries[1][1], entries[0][1]
    again = cartogram.apply_tilegram(document).to_tilegram()
    assert sorted(map(str, again["assignment"])) == sorted(map(str, document["assignment"]))


def test_styling_is_kept():
    gdf = _gdf(_grid(4, 3), v=np.arange(1.0, 13.0))
    cartogram = create_symbol_cartogram(
        gdf, "v", layout=TileLayout(), styling={"symbol": "circle", "scale": 0.8}, show_progress=False
    )
    edited = cartogram.apply_tilegram(cartogram.to_tilegram())
    assert np.allclose(edited.symbols.geometry.area, cartogram.symbols.geometry.area)


# --- Errors ----------------------------------------------------------------------------------


def _problems(cartogram, document) -> str:
    with pytest.raises(ValueError) as info:
        cartogram.apply_tilegram(document)
    return str(info.value)


def test_a_tile_used_twice_and_missing_tiles():
    cartogram = _make("single")
    document = cartogram.to_tilegram()
    document["assignment"][1][0] = document["assignment"][0][0]
    text = _problems(cartogram, document)
    assert "used more than once" in text


def test_wrong_number_of_tiles():
    cartogram = _make("count")
    document = cartogram.to_tilegram()
    del document["assignment"][0]
    assert "'0' has 1 of 2" in _problems(cartogram, document)
    document = cartogram.to_tilegram()
    document["regions"][0]["tiles"] = 5
    assert "'tiles' differs from the cartogram: '0' (5 instead of 2)" in _problems(cartogram, document)


def test_labels_must_match_the_data():
    cartogram = _make("single")
    document = cartogram.to_tilegram()
    for key in ("relations", "references"):
        del document[key]
    document["regions"][0]["id"] = "zz"
    document["assignment"] = [[t, "zz" if r == "0" else r] for t, r in document["assignment"]]
    text = _problems(cartogram, document)
    assert "missing from the document: 0" in text and "not in the cartogram: zz" in text
    assert "from_tilegram" in text


@pytest.mark.parametrize("tiling", ["hexagon", "square", "triangle"])
def test_any_tile_of_the_lattice_may_be_used(tmp_path, tiling):
    cartogram = _make("single", tiling)
    document = cartogram.to_tilegram()
    far = [max(t[0] for t in _window(cartogram)) + 5, 0, 0]
    document["assignment"][0][0] = far
    edited = cartogram.apply_tilegram(document)
    result = edited.layout_result
    tile_set = result.tiling_result.tile_set
    n = len(tile_set.cell)
    assert n > len(_window(cartogram)) and result.metrics.algorithm.n_tiles == n
    assert len(result.tiling_result.polygons) == n and result.tiling_result.adjacency.shape == (n, n)
    # the added tiles are those of the lattice
    expected = tile_set.polygons()
    for t in result.assignments.tolist():
        assert result.tiling_result.polygons[t].symmetric_difference(expected[t]).area < 1e-6 * expected[t].area
    assert far in [pair[0] for pair in edited.to_tilegram()["assignment"]]
    path = tmp_path / "edited.json"
    edited.save(path)
    _same_tiles(edited, SymbolCartogram.load(path).apply_tilegram(edited.to_tilegram()))


def test_very_distant_tiles_are_refused_for_size():
    cartogram = _make("single")
    document = cartogram.to_tilegram()
    document["assignment"][0][0] = [1000, -1000, 0]
    with pytest.raises(ValueError, match="span more than") as error:
        cartogram.apply_tilegram(document)
    assert "Invalid" not in str(error.value)


def test_a_document_that_cannot_be_applied_is_not_called_invalid():
    cartogram = _make("single")
    document = cartogram.to_tilegram()
    document["assignment"] = document["assignment"][1:]
    text = _problems(cartogram, document)
    assert "cannot apply" in text and "Invalid" not in text


def test_other_lattice_is_rejected():
    cartogram = _make("single", "hexagon")
    other = _make("single", "square").to_tilegram()
    assert "differs from the lattice of the cartogram" in _problems(cartogram, other)
    document = cartogram.to_tilegram()
    document["lattice"]["basis"][0][0] *= 1.01
    assert "differs from the lattice" in _problems(cartogram, document)
    document = cartogram.to_tilegram()
    tile = {"polygon": [[0, 0], [1, 0], [0, 1]], "center": [0.3, 0.3]}
    document["lattice"] = {"type": "explicit", "tiles": [tile], "edges": []}
    document["assignment"] = [[0, "0"]]
    assert "differs from the lattice" in _problems(cartogram, document)


@pytest.mark.parametrize("change", [lambda r: r[:-1], lambda r: r[2:] + r[1:3], lambda r: r[::-1]])
def test_the_same_outline_written_differently_is_accepted(change):
    cartogram = _make("single")
    document = cartogram.to_tilegram()
    prototile = document["lattice"]["prototiles"][0]
    prototile["polygon"] = change(prototile["polygon"])
    _same_tiles(cartogram, cartogram.apply_tilegram(document))


def test_a_rounded_lattice_is_accepted():
    cartogram = _make("single")
    document = cartogram.to_tilegram()
    lattice = document["lattice"]
    lattice["basis"] = np.round(lattice["basis"], 5).tolist()
    lattice["prototiles"][0]["polygon"] = np.round(lattice["prototiles"][0]["polygon"], 5).tolist()
    _same_tiles(cartogram, cartogram.apply_tilegram(document))


@pytest.mark.parametrize("value", [[0.4, 2.4, 0.4], ["0", "2", "0"], [0, 2], [0, 0, 7]])
def test_tile_references_must_be_tiles(value):
    cartogram = _make("single")
    document = cartogram.to_tilegram()
    document["assignment"][0][0] = value
    assert "not a tile of the lattice" in _problems(cartogram, document)


def test_format_and_version():
    cartogram = _make("single")
    document = cartogram.to_tilegram()
    for key, value, message in [
        ("format", "other", "Not a tilegram"),
        ("version", "2.0", "Unsupported"),
        ("version", "x", "major.minor"),
        ("version", "1", "major.minor"),
        ("version", 1.0, "major.minor"),
    ]:
        broken = {**document, key: value}
        with pytest.raises(ValueError, match=message):
            cartogram.apply_tilegram(broken)
    with pytest.raises(TypeError):
        cartogram.apply_tilegram([])  # type: ignore[arg-type]


def test_malformed_assignment_entries():
    cartogram = _make("single")
    document = cartogram.to_tilegram()
    document["assignment"][0] = "oops"
    assert "malformed assignment entry" in _problems(cartogram, document)


def test_all_problems_are_listed_together():
    cartogram = _make("single")
    document = cartogram.to_tilegram()
    document["assignment"] = document["assignment"][5:]
    document["lattice"]["basis"][0][0] += 1.0
    text = _problems(cartogram, document)
    assert text.count("\n- ") == 2 and "differs from the lattice" in text and "'0' has 0 of 1" in text
    assert "and 0 more" not in text


def test_cartogram_that_cannot_be_exported(tmp_path):
    cartogram = _make("single")
    path = tmp_path / "saved.json"
    cartogram.save(path)
    data = json.loads(path.read_text())
    del data["tile_data"]  # a file written by carto-flow 2
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="no tile set"):
        SymbolCartogram.load(path).to_tilegram()
    gdf = _gdf(_grid(3, 3), v=np.arange(1.0, 10.0))
    packed = create_symbol_cartogram(gdf, "v", layout="packing", show_progress=False)
    with pytest.raises(ValueError, match="layout='tiles'"):
        packed.to_tilegram()


def test_duplicate_index_labels_and_unknown_columns():
    gdf = _gdf(_grid(3, 3), v=np.arange(1.0, 10.0))
    gdf.index = [0, 0, *range(2, 9)]
    cartogram = create_symbol_cartogram(gdf, "v", layout=TileLayout(), show_progress=False)
    with pytest.raises(ValueError, match="must be unique"):
        cartogram.to_tilegram()
    with pytest.raises(ValueError, match="'nope'"):
        _make("single").to_tilegram(properties=["nope"])


# --- Saving and loading --------------------------------------------------------------------

_CURVED = IsohedralTiling(4, edge_curves={0: [(0.0, 0.0), (0.25, 0.1), (0.75, -0.1), (1.0, 0.0)]})

CASES = [
    ("single", "hexagon", {}),
    ("single", "square", {}),
    ("single", "triangle", {"rotation": 17.0, "offset": (0.3, 0.2)}),
    ("single", "quadrilateral", {}),
    ("count", "hexagon", {}),
    ("group", "hexagon", {}),
    ("single", _CURVED, {}),
]


@pytest.mark.parametrize(("kind", "tiling", "options"), CASES)
def test_loaded_result_has_the_data_of_the_computed_one(tmp_path, kind, tiling, options):
    cartogram = _make(kind, tiling, **options)
    path = tmp_path / "cartogram.json"
    cartogram.save(path)
    loaded = SymbolCartogram.load(path)
    a, b = cartogram.layout_result, loaded.layout_result

    assert a.metrics == b.metrics
    assert np.array_equal(a.counts, b.counts)
    assert np.array_equal(a.allowed_tile_indices, b.allowed_tile_indices)
    assert np.array_equal(a.valid_mask, b.valid_mask)
    for name in ("tiles_gdf", "regions_gdf"):
        saved, restored = getattr(a, name), getattr(b, name)
        assert restored.index.equals(saved.index)
        assert list(restored.columns) == list(saved.columns)
        assert restored.crs == saved.crs
        assert restored.drop(columns="geometry").equals(saved.drop(columns="geometry"))
        assert all(x.equals(y) for x, y in zip(restored.geometry, saved.geometry, strict=True))
    ta, tb = a.tiling_result, b.tiling_result
    for name in ("adjacency", "vertex_adjacency"):
        assert (getattr(ta, name) != getattr(tb, name)).nnz == 0
    assert np.array_equal(ta.tile_set.cell, tb.tile_set.cell)
    assert np.array_equal(ta.tile_set.aspect, tb.tile_set.aspect)
    assert np.allclose(ta.tile_set.transforms, tb.tile_set.transforms, rtol=0, atol=1e-9 * ta.tile_size)


@pytest.mark.parametrize(("kind", "tiling", "options"), CASES)
def test_loaded_result_can_be_exported_and_applied(tmp_path, kind, tiling, options):
    cartogram = _make(kind, tiling, **options)
    path = tmp_path / "cartogram.json"
    cartogram.save(path)
    loaded = SymbolCartogram.load(path)
    document = json.loads(json.dumps(cartogram.to_tilegram()))
    _same_tiles(cartogram, loaded.apply_tilegram(document))
    assert loaded.to_tilegram()["assignment"] == document["assignment"]


def test_saving_a_loaded_result_again(tmp_path):
    cartogram = _make("group")
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    cartogram.save(first)
    SymbolCartogram.load(first).save(second)
    assert json.loads(first.read_text())["tile_data"] == json.loads(second.read_text())["tile_data"]


@pytest.mark.parametrize("tiling", ["triangle", "quadrilateral"])
def test_load_triangle_file_without_symbol_polygon(tmp_path, tiling):
    cartogram = _make("single", tiling)
    path = tmp_path / "cartogram.json"
    cartogram.save(path)
    data = json.loads(path.read_text())
    del data["tile_data"], data["layout_result"]["canonical_symbol"]["params"]["polygon"]
    path.write_text(json.dumps(data))
    restyled = SymbolCartogram.load(path).restyle()
    assert np.allclose(restyled.symbols.geometry.area, cartogram.symbols.geometry.area)


@pytest.mark.parametrize(("kind", "tiling", "options"), CASES)
def test_from_tilegram_gives_the_tiles_and_metrics_of_the_computed_one(kind, tiling, options):
    cartogram = _make(kind, tiling, **options)
    loaded = SymbolCartogram.from_tilegram(json.loads(json.dumps(cartogram.to_tilegram())), spacing=0)
    computed, built = cartogram.layout_result.metrics.algorithm, loaded.layout_result.metrics.algorithm
    for name in ("regions_correct", "n_split_groups", "n_stray_tiles", "n_pockets", "n_holes", "n_land_holes"):
        assert getattr(built, name) == getattr(computed, name)
    assert np.array_equal(loaded.layout_result.source_indices, cartogram.layout_result.source_indices)
    regions = cartogram.layout_result.source_indices
    for g in np.unique(regions):
        a = union_all(cartogram.layout_result.tiles_gdf.geometry[regions == g])
        b = union_all(loaded.symbols.geometry[loaded.layout_result.source_indices == g])
        assert a.symmetric_difference(b).area < 1e-6 * a.area


# --- Content of the document -----------------------------------------------------------------


def test_group_values_are_the_group_ids_and_names(tmp_path):
    cartogram = _make("group")
    document = cartogram.to_tilegram()
    names = sorted(set(cartogram._source_gdf["g"]))
    assert document["groups"] == [{"id": n, "name": n} for n in names]
    assert [r["group"] for r in document["regions"]] == cartogram._source_gdf["g"].tolist()
    path = tmp_path / "saved.json"
    cartogram.save(path)
    assert SymbolCartogram.load(path).to_tilegram()["groups"] == document["groups"]


def test_no_fields_of_the_layout_or_the_drawing():
    document = _make("single").to_tilegram()
    assert not {"constraints", "edits"} & set(document)
    assert "window" not in document["lattice"]
    assert not {"scale", "color"} & set(document["regions"][0])
    rings = [document["lattice"]["prototiles"][0]["polygon"], document["references"][0]["shapes"][0]["polygons"][0][0]]
    for ring in rings:
        assert ring[0] == ring[-1]
        assert LinearRing(ring).is_ccw


def test_sizing_column_is_a_property_and_values_are_converted():
    gdf = _gdf(
        _grid(3, 3),
        v=np.arange(1.0, 10.0),
        d=[Decimal("1.5"), Decimal("2"), *[None] * 7],
        when=pd.to_datetime(["2020-01-02", None, *["2021-03-04"] * 7]),
        n=pd.array([1, pd.NA, *range(3, 10)], dtype="Int64"),
        label=["a", None, *"cdefghi"],
    )
    cartogram = create_symbol_cartogram(gdf, "v", layout=TileLayout(), show_progress=False)
    plain = cartogram.to_tilegram()
    assert plain["regions"][0]["properties"] == {"v": 1.0} and "name" not in plain["regions"][0]
    document = cartogram.to_tilegram(properties=["d", "when", "n"], name="label")
    first, second = document["regions"][:2]
    assert first["properties"] == {"v": 1.0, "d": 1.5, "when": "2020-01-02T00:00:00", "n": 1}
    assert second["properties"] == {"v": 2.0, "d": 2, "when": None, "n": None}
    assert first["name"] == "a" and "name" not in second
    assert cartogram.to_tilegram(properties="label")["regions"][0]["properties"] == {"v": 1.0, "label": "a"}
    json.dumps(document, allow_nan=False)


def test_tile_count_column_is_a_property():
    assert _make("count").to_tilegram()["regions"][0]["properties"] == {"n": 2}


def test_write_and_read_a_file(tmp_path):
    cartogram = _make("single")
    path = tmp_path / "map.tilegram.json"
    document = cartogram.to_tilegram(path)
    assert json.loads(path.read_text()) == document
    _same_tiles(cartogram, cartogram.apply_tilegram(path))
    assert len(SymbolCartogram.from_tilegram(str(path)).symbols) == 20


def test_apply_rejects_a_changed_group():
    cartogram = _make("group")
    document = cartogram.to_tilegram()
    document["regions"][0]["group"] = document["groups"][-1]["id"]
    assert "group differs from the cartogram: 0" in _problems(cartogram, document)


def _world() -> gpd.GeoDataFrame:
    """Twelve boxes side by side around the equator: the lattice of their map reaches beyond the outline."""
    geoms = [shapely.segmentize(box(-180 + 30 * i, -10, -150 + 30 * i, 10), 1.0) for i in range(12)]
    return gpd.GeoDataFrame(geometry=geoms, crs="EPSG:4326")


@pytest.mark.parametrize("tiling", ["hexagon", "square", "triangle"])
def test_round_trip_of_a_lattice_trimmed_to_the_map(tiling):
    cartogram = create_symbol_cartogram(
        _world(), layout=TileLayout(tiling=tiling), projection="EPSG:8857", show_progress=False
    )
    result = cartogram.layout_result.tiling_result
    assert len(result.tile_set) == result.n_tiles
    centroids = shapely.get_coordinates(shapely.centroid(np.asarray(result.polygons, dtype=object)))
    np.testing.assert_allclose(result.tile_set.centroids, centroids, atol=1e-3)

    document = cartogram.to_tilegram()
    loaded = SymbolCartogram.from_tilegram(document)
    before, after = cartogram.layout_result.tiles_gdf, loaded.layout_result.tiles_gdf
    np.testing.assert_allclose(after.bounds, before.bounds, atol=1e-3)
    assert after.geometry_id.tolist() == before.geometry_id.tolist()
    loaded.plot(projection="EPSG:4326")
    _same_tiles(cartogram, cartogram.apply_tilegram(document))


def _move_first_region(cartogram: SymbolCartogram, off_map: bool) -> tuple[dict, list[int]]:
    """A document with the first tile moved along its row to outside the lattice, on or beyond the map."""
    tiling = cartogram.layout_result.tiling_result
    iso = tiling.tile_set.tiling
    basis = np.array([iso.translation_u, iso.translation_v])
    window = {tuple(reference) for reference in _window(cartogram)}
    document = cartogram.to_tilegram()
    i, j, k = document["assignment"][0][0]
    inverse = _Inverse(pyproj.CRS("EPSG:8857"))
    t = _window(cartogram).index([i, j, k])
    for d in range(1, 60):
        shifted = shapely.get_coordinates(tiling.polygons[t]) + d * basis[0]
        if (i + d, j, k) not in window and inverse.covers(shifted).all() != off_map:
            document["assignment"][0][0] = [i + d, j, k]
            return document, [i + d, j, k]
    raise AssertionError(f"no such tile beside tile {t}")


def test_apply_tilegram_outside_the_window_adds_no_tiles_beyond_the_map():
    # Data in the western half of the map: the lattice does not reach the eastern half.
    cartogram = create_symbol_cartogram(_world().iloc[:5], layout="tiles", projection="EPSG:8857", show_progress=False)
    tiling = cartogram.layout_result.tiling_result
    document, _ = _move_first_region(cartogram, off_map=False)

    edited = cartogram.apply_tilegram(document)
    extended = edited.layout_result.tiling_result

    assert extended.n_tiles > tiling.n_tiles
    assert len(extended.tile_set) == extended.n_tiles
    assert extended.polygons[: tiling.n_tiles] == tiling.polygons
    assert sorted(map(str, edited.to_tilegram()["assignment"])) == sorted(map(str, document["assignment"]))
    assert _Inverse(pyproj.CRS("EPSG:8857")).covers(shapely.get_coordinates(extended.polygons)).all()
    SymbolCartogram.from_tilegram(edited.to_tilegram())


@pytest.mark.parametrize("load", ["computed", "document"])
def test_tile_beyond_the_map_is_rejected(load):
    cartogram = create_symbol_cartogram(_world(), layout="tiles", projection="EPSG:8857", show_progress=False)
    document, reference = _move_first_region(cartogram, off_map=True)
    if load == "document":
        cartogram = SymbolCartogram.from_tilegram(cartogram.to_tilegram())
    message = rf"beyond the outline of the map.*\[{reference[0]}, {reference[1]}, {reference[2]}\] \(region '0'\)"

    with pytest.raises(ValueError, match=message):
        cartogram.apply_tilegram(document)
    with pytest.raises(ValueError, match=message):
        SymbolCartogram.from_tilegram(document)


@pytest.mark.parametrize("crs", ["EPSG:8857", "ESRI:54009", "ESRI:54008", "EPSG:3575"])
@pytest.mark.parametrize("tiling", ["hexagon", "square", "triangle"])
def test_written_documents_hold_no_tile_beyond_the_map(crs, tiling):
    geoms = [shapely.segmentize(box(-180 + 45 * i, 35, -135 + 45 * i, 80), 1.0) for i in range(8)]
    data = gpd.GeoDataFrame(geometry=geoms, crs="EPSG:4326")
    cartogram = create_symbol_cartogram(
        data, layout=TileLayout(tiling=tiling, tile_scale=0.5), projection=crs, show_progress=False
    )
    document = cartogram.to_tilegram()

    cartogram.apply_tilegram(document)
    SymbolCartogram.from_tilegram(document).apply_tilegram(document)
