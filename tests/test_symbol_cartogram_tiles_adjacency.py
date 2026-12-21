"""A user-supplied adjacency matrix in TileLayout."""

from __future__ import annotations

import warnings

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import box

from carto_flow.symbol_cartogram import TileLayout, create_symbol_cartogram
from carto_flow.symbol_cartogram.layouts.tiles import _links, _single
from carto_flow.symbol_cartogram.layouts.tiles._lattice import Lattice


def _grid(nx: int, ny: int) -> list:
    return [box(i, j, i + 1, j + 1) for j in range(ny) for i in range(nx)]


def _matrix(n: int, pairs) -> np.ndarray:
    out = np.zeros((n, n))
    for a, b in pairs:
        out[a, b] = out[b, a] = 1.0
    return out


def _grid_pairs(nx: int, ny: int) -> list[tuple[int, int]]:
    """Pairs of cells of a grid that share an edge."""
    right = [(j * nx + i, j * nx + i + 1) for j in range(ny) for i in range(nx - 1)]
    up = [(j * nx + i, (j + 1) * nx + i) for j in range(ny - 1) for i in range(nx)]
    return right + up


def _layout(geoms, columns=None, **kwargs):
    gdf = gpd.GeoDataFrame(columns or {}, geometry=geoms)
    return create_symbol_cartogram(gdf, layout=TileLayout(), show_progress=False, **kwargs).layout_result


def _tiles(geoms, columns=None, **kwargs) -> tuple[np.ndarray, object]:
    """Tile index of each geometry (one tile each), and the tiling result."""
    lr = _layout(geoms, columns, **kwargs)
    centers = np.asarray(lr.tiling_result.centers)
    pos = np.array([t.position for t in lr.transforms])
    tile = np.argmin(((pos[:, None] - centers[None]) ** 2).sum(-1), axis=1)
    src = np.arange(len(tile)) if lr.source_indices is None else np.asarray(lr.source_indices)
    out = np.empty(len(geoms), dtype=int)
    out[src] = tile
    return out, lr.tiling_result


def _touching(tile_of, tiling, pairs) -> int:
    adjacency = tiling.adjacency.tocsr()
    return sum(bool(adjacency[tile_of[a], tile_of[b]]) for a, b in pairs)


def test_strengths_are_symmetric_and_full_from_a_quarter():
    matrix = np.array([[7.0, 0.5, 0.0], [0.1, 0.0, 0.0], [0.125, 0.05, 0.0]])
    got = _links.link_strengths(matrix, 3)
    assert np.allclose(got, [[0.0, 1.0, 0.5], [1.0, 0.0, 0.2], [0.5, 0.2, 0.0]])
    assert matrix[0, 0] == 7.0  # the input is not changed


def test_a_binary_matrix_has_full_strength():
    matrix = _matrix(4, [(0, 1), (2, 3)])
    assert np.array_equal(_links.link_strengths(matrix, 4), matrix)


def test_the_built_in_adjacency_modes_are_accepted():
    from carto_flow.symbol_cartogram.adjacency import compute_adjacency

    gdf = gpd.GeoDataFrame(geometry=[box(0, 0, 3, 3).difference(box(1, 1, 2, 2)), box(1, 1, 2, 2), box(3, 0, 4, 3)])
    for mode in ("binary", "weighted", "area_weighted"):
        assert _links.link_strengths(compute_adjacency(gdf, mode=mode), 3).max() <= 1.0


def test_strengths_of_an_empty_matrix_are_zero():
    assert not _links.link_strengths(np.zeros((3, 3)), 3).any()


@pytest.mark.parametrize(
    ("matrix", "message"),
    [
        (np.zeros((2, 3)), "shape"),
        (np.full((3, 3), np.nan), "NaN"),
        (np.full((3, 3), np.inf), "between 0 and 1"),
        (np.eye(3) - 1.0, "between 0 and 1"),
        (np.full((3, 3), 1.5), "between 0 and 1"),
    ],
)
def test_invalid_matrices_are_rejected(matrix, message):
    with pytest.raises(ValueError, match=message):
        _links.link_strengths(matrix, 3)


def test_invalid_matrix_raises_from_the_layout():
    matrix = _matrix(3, [(0, 1)])
    matrix[1, 2] = -1.0
    with pytest.raises(ValueError, match="between 0 and 1"):
        _layout(_grid(3, 1), adjacency=matrix)


def test_weights_run_from_one_to_four_and_bridges_weigh_ten():
    # a triangle 0-1-2 with a tail 2-3
    pairs = [(0, 1), (0, 2), (1, 2), (2, 3)]
    border = _single._pair_terms(4, pairs, [1.0, 0.5, 0.0, 0.1])["border"]
    assert [border[a, b] for a, b in pairs] == [4.0, 2.5, 1.0, 10.0]


def test_a_supplied_pair_is_brought_into_contact():
    # a row of three regions whose outer two are linked through each other, not through the middle one
    geoms = _grid(3, 1)
    before, tiling = _tiles(geoms)
    assert _touching(before, tiling, [(0, 2)]) == 0
    after, tiling = _tiles(geoms, adjacency=_matrix(3, [(0, 2), (1, 2)]))
    assert _touching(after, tiling, [(0, 2), (1, 2)]) == 2


def test_a_one_sided_entry_counts_as_a_pair():
    matrix = np.zeros((3, 3))
    matrix[2, 0] = matrix[1, 2] = 1.0
    tile_of, tiling = _tiles(_grid(3, 1), adjacency=matrix)
    assert _touching(tile_of, tiling, [(0, 2), (1, 2)]) == 2


def test_the_supplied_matrix_is_used_for_every_pair():
    # the pairs of a grid whose labels are shuffled: only the matrix describes them
    rng = np.random.default_rng(3)
    label = rng.permutation(12)
    pairs = [(int(label[a]), int(label[b])) for a, b in _grid_pairs(4, 3)]
    before, tiling = _tiles(_grid(4, 3))
    after, tiling = _tiles(_grid(4, 3), adjacency=_matrix(12, pairs))
    assert _touching(after, tiling, pairs) > _touching(before, tiling, pairs)


def test_an_empty_matrix_gives_every_region_its_own_tile():
    tile_of, _ = _tiles(_grid(3, 3), adjacency=np.zeros((9, 9)))
    assert len(set(tile_of.tolist())) == 9


@pytest.mark.parametrize("columns", [None, {"g": ["a", "a", "b", "b"] * 3}])
def test_row_order_does_not_matter(columns):
    geoms = _grid(4, 3)
    matrix = _matrix(12, [*_grid_pairs(4, 3), (0, 11), (3, 8)])
    kwargs = {} if columns is None else {"group_by": "g"}
    first, _ = _tiles(geoms, columns, adjacency=matrix, **kwargs)
    order = np.random.default_rng(1).permutation(12)
    shuffled = None if columns is None else {"g": [columns["g"][i] for i in order]}
    second, _ = _tiles([geoms[i] for i in order], shuffled, adjacency=matrix[np.ix_(order, order)], **kwargs)
    assert np.array_equal(second, first[order])


def test_groups_keep_their_tiles_and_members_follow_the_supplied_pairs():
    geoms = _grid(6, 4)
    group = np.array([int(i % 6 >= 3) for i in range(24)])
    columns = {"g": group}
    # two members of the left group trade their pairs
    label = np.arange(24)
    label[[0, 14]] = label[[14, 0]]
    pairs = [(int(label[a]), int(label[b])) for a, b in _grid_pairs(6, 4)]
    before, tiling = _tiles(geoms, columns, group_by="g")
    after, tiling = _tiles(geoms, columns, group_by="g", adjacency=_matrix(24, pairs))
    for g in (0, 1):
        assert set(after[group == g].tolist()) == set(before[group == g].tolist())
    assert _touching(after, tiling, pairs) > _touching(before, tiling, pairs)


def test_tiles_of_a_group_do_not_depend_on_pairs_that_nothing_can_change():
    # every region is its own group, so no members can exchange tiles
    columns = {"g": list(range(6))}
    matrix = _matrix(6, [(0, 5), (1, 4)])
    before, _ = _tiles(_grid(3, 2), columns, group_by="g")
    after, _ = _tiles(_grid(3, 2), columns, group_by="g", adjacency=matrix)
    assert np.array_equal(before, after)


def test_arranging_without_pairs_changes_nothing():
    tile_of = np.array([0, 1])
    lattice = Lattice.planar(np.zeros((3, 2)), [[]])
    got = _links.arrange_members(tile_of, np.zeros(2), np.zeros((2, 2)), np.zeros((2, 3)), lattice, 1.0)
    assert np.array_equal(got, tile_of)


def test_a_tile_count_ignores_the_matrix_with_a_warning():
    columns = {"n": [2, 1, 1, 1]}
    before = _layout(_grid(4, 1), columns, tile_count="n")
    with pytest.warns(UserWarning, match="adjacency is ignored"):
        after = _layout(_grid(4, 1), columns, tile_count="n", adjacency=_matrix(5, [(0, 4)]))
    assert [t.position for t in after.transforms] == [t.position for t in before.transforms]


def test_a_tile_count_accepts_a_matrix_with_one_row_per_region():
    columns = {"n": [2, 1, 1, 1]}
    before = _layout(_grid(4, 1), columns, tile_count="n")
    with pytest.warns(UserWarning, match="adjacency is ignored"):
        after = _layout(_grid(4, 1), columns, tile_count="n", adjacency=_matrix(4, [(0, 3)]))
    assert [t.position for t in after.transforms] == [t.position for t in before.transforms]
    # one row per tile: the two tiles of the first region neighbor each other
    want = np.zeros((5, 5))
    want[[0, 1], [1, 0]] = 1.0
    want[[0, 1, 4, 4], [4, 4, 0, 1]] = 1.0
    assert np.array_equal(after.adjacency, want)


def test_a_tile_count_rejects_a_matrix_of_another_size():
    with pytest.raises(ValueError, match=r"shape \(5, 5\) or \(4, 4\)"):
        _layout(_grid(4, 1), {"n": [2, 1, 1, 1]}, tile_count="n", adjacency=np.zeros((3, 3)))


def test_a_tile_count_of_one_everywhere_uses_the_matrix():
    matrix = _matrix(3, [(0, 1), (1, 2), (0, 2)])
    plain, _ = _tiles(_grid(3, 1), adjacency=matrix)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        counted, _ = _tiles(_grid(3, 1), {"n": [1, 1, 1]}, tile_count="n", adjacency=matrix)
    assert np.array_equal(plain, counted)


def test_only_a_supplied_matrix_is_marked_as_the_users():
    from carto_flow.symbol_cartogram.layouts import prepare_layout_data

    assert not prepare_layout_data(gpd.GeoDataFrame(geometry=_grid(2, 1))).user_adjacency
    seen = []

    class Spy(TileLayout):
        def _compute(self, data, **kwargs):
            seen.append(data.user_adjacency)
            return super()._compute(data, **kwargs)

    gdf = gpd.GeoDataFrame(geometry=_grid(2, 1))
    create_symbol_cartogram(gdf, layout=Spy(), show_progress=False)
    create_symbol_cartogram(gdf, layout=Spy(), adjacency=_matrix(2, [(0, 1)]), show_progress=False)
    assert seen == [False, True]
