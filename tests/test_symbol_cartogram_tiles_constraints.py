"""Tests for the hole and anchor constraints of TileLayout."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import box

from carto_flow.symbol_cartogram import TileLayout, TileLayoutOptions, create_symbol_cartogram
from carto_flow.symbol_cartogram.layouts.tiles._constraints import (
    border_tiles,
    count_large_holes,
    find_holes,
    resolve_anchors,
    validate_anchors,
)

from carto_flow.symbol_cartogram import SquareTiling  # isort: skip
from carto_flow.symbol_cartogram.layouts.tiles._assignment import neighbor_lists  # isort: skip


def _ring(inner: int = 1) -> gpd.GeoDataFrame:
    """Regions of one unit square around a square empty center of side *inner*."""
    side = inner + 2
    geoms, names = [], []
    for j in range(side):
        for i in range(side):
            if 0 < i < side - 1 and 0 < j < side - 1:
                continue
            geoms.append(box(i, j, i + 1, j + 1))
            names.append(f"r{i}{j}")
    return gpd.GeoDataFrame(geometry=geoms, index=names)


def _grid(nx: int, ny: int) -> gpd.GeoDataFrame:
    geoms = [box(i, j, i + 1, j + 1) for j in range(ny) for i in range(nx)]
    return gpd.GeoDataFrame(geometry=geoms, index=[f"c{i}_{j}" for j in range(ny) for i in range(nx)])


def _islands() -> gpd.GeoDataFrame:
    """A 4 x 3 mainland and a one-tile island two tiles to its right."""
    geoms = [box(i, j, i + 1, j + 1) for j in range(3) for i in range(4)] + [box(6, 1, 7, 2)]
    return gpd.GeoDataFrame(geometry=geoms, index=[f"m{k}" for k in range(12)] + ["isle"])


def _run(gdf, **kw):
    kw.setdefault("tiling", "square")
    return create_symbol_cartogram(gdf, layout=TileLayout(**kw), show_progress=False).layout_result


def _position(lr, gdf, label):
    row = list(gdf.index).index(label)
    k = int(np.flatnonzero(lr.source_indices == row)[0])
    return np.asarray(lr.transforms[k].position)


def _tile_step(lr) -> float:
    return lr.metrics.algorithm.tile_size


# ---------------------------------------------------------------- holes


def test_defaults_are_off_and_leave_results_unchanged():
    opts = TileLayoutOptions()
    assert opts.max_hole_tiles is None and opts.anchors is None
    gdf = _grid(5, 4)
    a, b = _run(gdf, compactness=0.6), _run(gdf, compactness=0.6, max_hole_tiles=None, anchors=None)
    assert np.array_equal(a.source_indices, b.source_indices)
    assert np.array_equal([t.position for t in a.transforms], [t.position for t in b.transforms])


@pytest.mark.parametrize("value", [-1, 1.5, "0", True])
def test_max_hole_tiles_validation(value):
    with pytest.raises(ValueError, match="max_hole_tiles"):
        TileLayout(max_hole_tiles=value)


def test_find_holes_and_count_large_holes():
    tr = SquareTiling().generate(bounds=(0, 0, 6, 6), tile_size=1.0)
    centers = np.asarray(tr.centers)
    nbrs = neighbor_lists(tr.adjacency)
    border = border_tiles(nbrs)
    occupied = np.zeros(len(centers), dtype=bool)
    ring = [
        t
        for t, (x, y) in enumerate(centers)
        if max(abs(x - 3), abs(y - 3)) in (1.0, 1.5, 2.0) and max(abs(x - 3), abs(y - 3)) >= 1.5 - 1e-9
    ]
    occupied[ring] = True
    holes = find_holes(occupied, nbrs, border)
    assert [len(h) for h in holes] == [4]
    occupant = np.where(occupied, 0, -1)
    assert count_large_holes([holes[0][0]], occupant, nbrs, border, 3) == 1
    assert count_large_holes([holes[0][0]], occupant, nbrs, border, 4) == 0
    assert count_large_holes([border.nonzero()[0][0]], occupant, nbrs, border, 0) == 0


@pytest.fixture(scope="module")
def states() -> gpd.GeoDataFrame:
    from carto_flow.data import load_us_census

    return load_us_census(population=True, contiguous_only=True).reset_index(drop=True)


@pytest.fixture(scope="module")
def africa() -> gpd.GeoDataFrame:
    from carto_flow.data import load_world

    world = load_world()
    return world[world.continent == "Africa"].to_crs("ESRI:102022").reset_index(drop=True)


def test_forbid_fills_a_hole_and_keeps_counts(states):
    base = _run(states, tiling="hexagon", compactness=0.25)
    assert base.metrics.algorithm.n_holes == 1
    lr = _run(states, tiling="hexagon", compactness=0.25, max_hole_tiles=0)
    alg = lr.metrics.algorithm
    assert alg.n_holes == 0 and alg.n_hole_tiles == 0
    assert alg.regions_correct == alg.regions_total == len(states)
    assert np.bincount(lr.source_indices, minlength=len(states)).tolist() == [1] * len(states)
    assert alg.n_allowed >= base.metrics.algorithm.n_allowed


def test_hole_up_to_the_limit_is_allowed(states):
    base = _run(states, tiling="hexagon", compactness=0.25)
    kept = _run(states, tiling="hexagon", compactness=0.25, max_hole_tiles=1)
    assert kept.metrics.algorithm.n_holes == 1
    assert np.array_equal(kept.source_indices, base.source_indices)
    assert np.array_equal([t.position for t in kept.transforms], [t.position for t in base.transforms])


def test_hole_larger_than_the_limit_is_filled(africa):
    kw = {"tiling": "hexagon", "compactness": 0.25, "components": "connected"}
    assert _run(africa, **kw).metrics.algorithm.n_hole_tiles == 2
    alg = _run(africa, max_hole_tiles=1, **kw).metrics.algorithm
    assert alg.n_hole_tiles == alg.n_holes  # only holes of one tile are left
    assert _run(africa, max_hole_tiles=2, **kw).metrics.algorithm.n_hole_tiles == 2
    assert alg.regions_correct == alg.regions_total


def test_forbid_leaves_a_ring_with_a_hole_filled_when_the_center_is_unallowed():
    # an empty center inside a ring of regions is outside the allocation and joins it when holes are forbidden
    gdf = _ring(inner=1)
    lr = _run(gdf, compactness=0.5, max_hole_tiles=0)
    assert lr.metrics.algorithm.n_holes == 0
    assert np.bincount(lr.source_indices, minlength=len(gdf)).tolist() == [1] * len(gdf)


def test_forbid_with_tile_counts():
    gdf = _ring(inner=1)
    gdf["n"] = 2
    r = create_symbol_cartogram(
        gdf, tile_count="n", layout=TileLayout(tiling="square", compactness=0.5, max_hole_tiles=0), show_progress=False
    )
    lr = r.layout_result
    assert lr.metrics.algorithm.n_hole_tiles == 0
    assert (np.bincount(lr.source_indices, minlength=len(gdf)) == 2).all()


# ---------------------------------------------------------------- anchor validation


def test_anchor_form_validation():
    with pytest.raises(ValueError, match="dict"):
        TileLayout(anchors=[("a", (0, 0))])
    with pytest.raises(ValueError, match="pair of numbers"):
        TileLayout(anchors={"a": (1, 2, 3)})
    with pytest.raises(ValueError, match="pair of numbers"):
        TileLayout(anchors={"a": "xy"})
    with pytest.raises(ValueError, match="finite"):
        TileLayout(anchors={"a": (np.nan, 0)})
    with pytest.raises(ValueError, match="relative_to"):
        TileLayout(anchors={"a": {"offset": (1, 0)}})
    with pytest.raises(ValueError, match="itself"):
        TileLayout(anchors={"a": {"relative_to": "a", "offset": (1, 0)}})
    TileLayout(anchors={"a": {"relative_to": "b", "offset": (1, 0)}, "b": (0, 0)})


def test_cycle_in_relative_anchors():
    anchors = {
        "a": {"relative_to": "b", "offset": (1, 0)},
        "b": {"relative_to": "c", "offset": (1, 0)},
        "c": {"relative_to": "a", "offset": (1, 0)},
    }
    with pytest.raises(ValueError, match="cycle"):
        validate_anchors(anchors)
    with pytest.raises(ValueError, match="cycle"):
        TileLayout(anchors=anchors)


def test_unknown_labels():
    gdf = _islands()
    with pytest.raises(ValueError, match="'nope' is not an index label"):
        _run(gdf, anchors={"nope": (0.0, 0.0)})
    with pytest.raises(ValueError, match="'nope' is not an index label"):
        _run(gdf, anchors={"isle": {"relative_to": "nope", "offset": (1, 0)}})


def test_two_anchors_on_one_tile_and_on_one_region():
    gdf = _islands()
    with pytest.raises(ValueError, match="same lattice tile"):
        _run(gdf, anchors={"isle": (-1.0, 1.5), "m0": (-1.0, 1.5)})
    gdf2 = gdf.copy()
    gdf2["g"] = ["a"] * 6 + ["b"] * 7
    with pytest.raises(ValueError, match="same region or group"):
        create_symbol_cartogram(
            gdf2,
            group_by="g",
            layout=TileLayout(tiling="square", anchors={"m0": (0.5, 0.5), "m1": (1.5, 0.5)}),
            show_progress=False,
        )


def test_anchor_outside_window():
    with pytest.raises(ValueError, match="outside the lattice window"):
        _run(_islands(), anchors={"isle": (1000.0, 1000.0)})


def test_window_growth_does_not_change_the_number_of_usable_tiles():
    gdf = _islands()
    base = _run(gdf, compactness=0.5).metrics.algorithm
    grown = _run(gdf, compactness=0.5, anchors={"isle": (-5.0, 1.5)}).metrics.algorithm
    assert grown.n_tiles > base.n_tiles
    assert grown.n_allowed <= base.n_allowed + 1  # the pinned tile may be added


@pytest.mark.parametrize("tiling", ["square", "hexagon"])
def test_window_growth_keeps_the_lattice_in_place(tiling):
    gdf = _islands()
    base = np.asarray(_run(gdf, tiling=tiling).tiling_result.centers)
    grown = np.asarray(_run(gdf, tiling=tiling, anchors={"isle": (-5.0, 1.5)}).tiling_result.centers)
    assert len(grown) > len(base)
    gap = np.abs(base[:, None, :] - grown[None, :, :]).sum(-1).min(1)
    assert gap.max() < 1e-6


def test_duplicate_index_labels_are_rejected():
    gdf = _grid(3, 3)
    gdf.index = ["x"] * 9
    with pytest.raises(ValueError, match="unique"):
        _run(gdf, anchors={"x": (0.5, 0.5)})


def test_resolve_anchors_relative_chain():
    tr = SquareTiling().generate(bounds=(0, 0, 10, 10), tile_size=1.0)
    centers = np.asarray(tr.centers)
    out = resolve_anchors(
        {"a": (2.5, 2.5), "b": {"relative_to": "a", "offset": (2, 1)}, "c": {"relative_to": "b", "offset": (0, 3)}},
        ["a", "b", "c", "d"],
        np.arange(4),
        np.ones(4, dtype=int),
        np.zeros((4, 2)),
        centers,
        1.0,
    )
    got = {u: centers[tile].tolist() for u, (_, tile) in out.items()}
    assert got == {0: [2.5, 2.5], 1: [4.5, 3.5], 2: [4.5, 6.5]}


# ---------------------------------------------------------------- anchor placement


def test_fixed_anchor_places_the_island_on_its_tile():
    gdf = _islands()
    base = _run(gdf, compactness=0.5)
    step = _tile_step(base)
    lr = _run(gdf, compactness=0.5, anchors={"isle": (-3.0, 1.5)})
    pos = _position(lr, gdf, "isle")
    assert np.hypot(*(pos - np.array([-3.0, 1.5]))) <= step
    assert lr.metrics.algorithm.regions_correct == len(gdf)
    assert not np.allclose(pos, _position(base, gdf, "isle"))
    assert len(set(map(tuple, np.round([t.position for t in lr.transforms], 6)))) == len(gdf)


def test_relative_anchor_offsets_from_an_anchored_region():
    gdf = _islands()
    base = _run(gdf, compactness=0.5)
    step = _tile_step(base)
    anchors = {"m0": (0.5, 0.5), "isle": {"relative_to": "m0", "offset": (4, 0)}}
    lr = _run(gdf, compactness=0.5, anchors=anchors)
    d = _position(lr, gdf, "isle") - _position(lr, gdf, "m0")
    assert abs(d[0] - 4 * step) < 1e-6 and abs(d[1]) < 1e-6


def test_relative_anchor_to_unanchored_region_uses_its_geometry_centroid():
    gdf = _islands()
    lr = _run(gdf, compactness=0.5, anchors={"isle": {"relative_to": "m11", "offset": (0, 3)}})
    step = _tile_step(lr)
    pos = _position(lr, gdf, "isle")
    assert np.hypot(*(pos - np.array([3.5, 2.5 + 3 * step]))) <= step


def test_anchored_tile_is_not_taken_by_another_region():
    gdf = _grid(4, 3)
    lr = _run(gdf, compactness=0.5, anchors={"c0_0": (3.5, 2.5)})
    pos = np.round([t.position for t in lr.transforms], 6)
    assert len({tuple(p) for p in pos}) == 12
    assert np.hypot(*(_position(lr, gdf, "c0_0") - np.array([3.5, 2.5]))) < 1e-6 + _tile_step(lr) / 2
    assert lr.metrics.algorithm.regions_correct == 12


def test_anchor_with_hexagon_and_pre_morph():
    gdf = _islands()
    lr = _run(gdf, tiling="hexagon", compactness=0.5, pre_morph=True, anchors={"isle": (-2.0, 1.5)})
    assert lr.metrics.algorithm.regions_correct == len(gdf)
    step = _tile_step(lr)
    assert np.hypot(*(_position(lr, gdf, "isle") - np.array([-2.0, 1.5]))) <= step


def test_anchored_group_moves_with_its_centroid():
    gdf = _islands()
    gdf["g"] = ["main"] * 12 + ["isle"]
    gdf["n"] = 1
    gdf2 = gdf.copy()
    gdf2["n"] = [1] * 12 + [3]
    lr = create_symbol_cartogram(
        gdf2,
        tile_count="n",
        layout=TileLayout(tiling="square", compactness=0.5, anchors={"isle": (-4.0, 1.5)}),
        show_progress=False,
    ).layout_result
    idx = list(gdf2.index).index("isle")
    pos = np.array([t.position for t in lr.transforms])[lr.source_indices == idx]
    assert len(pos) == 3
    assert np.hypot(*(pos.mean(0) - np.array([-4.0, 1.5]))) < 2 * _tile_step(lr)
    assert lr.metrics.algorithm.regions_correct == len(gdf2)


def test_anchors_and_holes_together():
    gdf = _ring(inner=1)
    lr = _run(gdf, compactness=0.5, max_hole_tiles=0, anchors={"r00": (-2.0, -2.0)})
    assert lr.metrics.algorithm.n_hole_tiles == 0
    assert lr.metrics.algorithm.regions_correct == len(gdf)
    assert np.hypot(*(_position(lr, gdf, "r00") - np.array([-2.0, -2.0]))) <= _tile_step(lr)
