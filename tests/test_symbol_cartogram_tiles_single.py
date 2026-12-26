"""One tile per region in TileLayout: simulated annealing from the shape-aware assignment."""

from __future__ import annotations

import warnings

import geopandas as gpd
import numpy as np
import pytest
import shapely
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_array
from scipy.sparse.csgraph import connected_components
from shapely.geometry import box

from carto_flow.symbol_cartogram import HexagonTiling, SquareTiling, TileLayout, create_symbol_cartogram
from carto_flow.symbol_cartogram.layouts.tiles import _anneal, _single
from carto_flow.symbol_cartogram.layouts.tiles._assignment import enclosed_tiles, neighbor_lists
from carto_flow.symbol_cartogram.layouts.tiles._lattice import Lattice


def _grid(nx: int, ny: int, x0: float = 0.0, y0: float = 0.0) -> list:
    return [box(x0 + i, y0 + j, x0 + i + 1, y0 + j + 1) for j in range(ny) for i in range(nx)]


def _tiles(geoms, **options) -> np.ndarray:
    """Tile index of each geometry, and the tiling result."""
    gdf = gpd.GeoDataFrame(geometry=geoms)
    lr = create_symbol_cartogram(gdf, layout=TileLayout(**options), show_progress=False).layout_result
    centers = np.asarray(lr.tiling_result.centers)
    pos = np.array([t.position for t in lr.transforms])
    tile = np.argmin(((pos[:, None] - centers[None]) ** 2).sum(-1), axis=1)
    out = np.empty(len(geoms), dtype=int)
    out[lr.source_indices] = tile
    return out, lr.tiling_result


def _touch(tiling, a: int, b: int) -> bool:
    adjacency = tiling.adjacency.tocsr()
    return b in adjacency.indices[adjacency.indptr[a] : adjacency.indptr[a + 1]]


@pytest.mark.parametrize("tiling", ["hexagon", "square", "triangle"])
def test_every_region_gets_its_own_tile(tiling):
    tile_of, _ = _tiles(_grid(5, 4), tiling=tiling)
    assert len(set(tile_of.tolist())) == 20


def test_a_chain_of_regions_stays_connected_and_in_order():
    tile_of, tiling = _tiles(_grid(6, 1))
    assert all(_touch(tiling, tile_of[i], tile_of[i + 1]) for i in range(5))
    x = np.asarray(tiling.centers)[tile_of, 0]
    assert np.all(np.diff(x) > 0)


def test_separate_land_masses_do_not_touch_the_largest():
    mainland = _grid(4, 4)
    island = _grid(2, 1, x0=5.5, y0=1.0)
    tile_of, tiling = _tiles(mainland + island)
    assert not any(_touch(tiling, tile_of[a], tile_of[b]) for a in range(16) for b in (16, 17))
    assert _touch(tiling, tile_of[16], tile_of[17])


def test_bridges_are_the_pairs_whose_removal_splits_the_graph():
    # a triangle 0-1-2 with a tail 2-3-4
    assert _single._bridges(5, [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4)]) == {(2, 3), (3, 4)}


@pytest.mark.parametrize("seed", range(5))
def test_bridges_of_random_graphs(seed):
    rng = np.random.default_rng(seed)
    n = 12
    pairs = [(a, b) for a in range(n) for b in range(a + 1, n) if rng.random() < 0.15]

    def pieces(keep):
        return connected_components(csr_array(_single._pairs_matrix(n, keep)), directed=False)[0]

    want = {p for p in pairs if pieces([q for q in pairs if q != p]) > pieces(pairs)}
    assert _single._bridges(n, pairs) == want


def test_coast_share_and_direction():
    share, direction = _single._coasts(_grid(3, 3), 1.0)
    assert share[4] < 0.1  # the center is surrounded
    assert share[5] > 0.2  # middle of the right edge
    assert direction[5][0] > 0.9


@pytest.mark.parametrize("collapsed", [shapely.Point(5.5, 5.5), shapely.Polygon([(5.5, 5.5)] * 4)])
def test_region_without_outline_has_no_coast(collapsed):
    share, direction = _single._coasts([*_grid(2, 2), collapsed], 1.0)
    assert share[4] == 0.0
    assert not direction[4].any()
    assert share[0] > 0.2  # the other regions are unaffected


def test_pre_scale_with_collapsed_island_assigns_every_region():
    gdf = gpd.GeoDataFrame({"size": [4.0, 4.0, 4.0, 4.0, 0.0]}, geometry=[*_grid(2, 2), box(5, 5, 6, 6)])
    result = create_symbol_cartogram(gdf, layout=TileLayout(), size="size", pre_scale=True, show_progress=False)
    assert len(result.layout_result.transforms) == len(gdf)


def test_only_nearby_small_land_masses_form_an_island_group():
    # a land mass of two regions, two islands 0.3 apart and one far away
    geoms = [box(0, 0, 10, 10), box(0, 10, 10, 11), box(20, 0, 21, 1), box(21.3, 0, 22.3, 1), box(40, 0, 41, 1)]
    part = np.array([0, 0, 1, 2, 3])
    groups = _single._island_groups(geoms, part, 1.0)
    assert groups[0] == groups[1] == -1
    assert groups[2] == groups[3] != groups[4]


def test_default_options_do_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        _tiles(_grid(3, 3))


def _problem(geoms, tiling) -> _single._Problem:
    result = tiling.generate(bounds=(-3, -3, 9, 9), tile_size=1.0)
    nbrs = neighbor_lists(result.adjacency)
    centers = np.asarray(result.centers)
    step = float(np.linalg.norm(centers[nbrs[0][0]] - centers[0]))
    return _single._Problem(
        geoms, geoms, np.zeros(len(geoms), dtype=np.intp), Lattice.planar(centers, nbrs), result.polygons, step
    )


def test_energy_arrays_grow_linearly_with_the_lattice():
    """A matrix of all pairs of tiles would take gigabytes for a lattice of 100,000 tiles."""
    problem = _problem(_grid(3, 3), HexagonTiling())
    terms = problem.terms()
    m = len(problem.lattice)
    assert max(np.size(value) for value in terms) <= 16 * m < m * m


def _energy(terms: _anneal.Terms, tiles: np.ndarray) -> float:
    """The energy evaluated from scratch."""
    n, m = terms.cost.shape
    occupant = np.full(m, -1)
    occupant[tiles] = np.arange(n)
    total = terms.cost[np.arange(n), tiles].sum()
    touch = (terms.nbr[tiles][:, :, None] == tiles[None, None, :]).any(axis=1)
    offset = terms.centers[tiles][None] - terms.centers[tiles][:, None]
    true = terms.position[None] - terms.position[:, None]
    norm = np.linalg.norm(offset, axis=-1) * np.linalg.norm(true, axis=-1)
    cos = (offset * true).sum(-1) / np.where(norm > 0, norm, 1.0)
    skew = np.clip((terms.right - cos) / (terms.right - terms.wrong), 0.0, 1.0)
    total += np.triu(terms.border * np.where(touch, skew, 1.0), 1).sum() + np.triu(terms.contact * touch, 1).sum()
    side = terms.side[np.arange(n), tiles]
    total += terms.coast[(side >= 0) & (occupant[side] >= 0)].sum()
    used = (occupant[terms.nbr] >= 0) & (terms.nbr >= 0)
    total += terms.hole[(occupant < 0) & used.all(axis=1)].sum()
    for part in range(terms.part.max() + 1):
        mine = np.flatnonzero(terms.part == part)
        total += terms.split * (connected_components(csr_array(touch[np.ix_(mine, mine)]), directed=False)[0] - 1)
    return float(total)


@pytest.mark.parametrize("tiling", [HexagonTiling(), SquareTiling()])
def test_annealing_lowers_the_energy_and_returns_the_best_state_it_counted(tiling):
    problem = _problem(_grid(4, 3), tiling)
    terms = problem.terms()
    regions, tiles = linear_sum_assignment(problem.cost)
    start = np.empty(problem.n, dtype=np.int64)
    start[regions] = tiles
    # a scrambled start gives moves of every kind something to repair
    scrambled = np.random.default_rng(0).permutation(start)
    anywhere = np.ones_like(terms.cost, dtype=bool)
    found, energy = _anneal.anneal(terms, scrambled, anywhere, 200_000, 3.0, 0.15, 0)
    again, _ = _anneal.anneal(terms, scrambled, anywhere, 200_000, 3.0, 0.15, 0)
    assert np.array_equal(found, again)
    assert energy == pytest.approx(_energy(terms, found) - _energy(terms, scrambled))
    assert len(set(found.tolist())) == problem.n
    assert _energy(terms, found) <= _energy(terms, start) + 1e-9


@pytest.mark.parametrize("seed", range(4))
def test_pieces_of_scattered_land_masses_are_counted_right(seed):
    # a random start leaves both land masses in many pieces, which moves then join and split
    problem = _problem(_grid(4, 3), HexagonTiling())
    terms = problem.terms()
    part = np.repeat(np.arange(2), 6)
    terms = terms._replace(part=part, members=np.arange(12), first=np.array([0, 6, 12]))
    start = np.random.default_rng(seed).choice(len(problem.lattice), problem.n, replace=False)
    anywhere = np.ones_like(terms.cost, dtype=bool)
    for moves in (200, 2_000, 50_000):
        found, energy = _anneal.anneal(terms, start, anywhere, moves, 30.0, 0.15, seed)
        assert energy == pytest.approx(_energy(terms, found) - _energy(terms, start))


@pytest.mark.parametrize(("angle", "part"), [(0, 0.0), (30, 0.0), (90, 0.63), (120, 1.0), (180, 1.0)])
def test_the_lost_part_of_a_border_grows_with_the_angle(angle, part):
    problem = _problem(_grid(2, 1), HexagonTiling())
    terms = problem.terms()
    # two touching tiles whose offset makes the given angle with the direction from region 0 to region 1
    a = len(problem.lattice) // 2
    b = problem.lattice.nbrs[a][0]
    offset = terms.centers[b] - terms.centers[a]
    turn = np.arctan2(offset[1], offset[0]) - np.radians(angle)
    terms = terms._replace(position=np.array([[0.0, 0.0, 0.0], [np.cos(turn), np.sin(turn), 0.0]]))
    assert _anneal._lost(terms, 0, 1, np.array([a, b])) == pytest.approx(part, abs=0.02)


def test_regions_stay_within_reach_of_their_start():
    problem = _problem(_grid(4, 3), HexagonTiling())
    terms = problem.terms()
    start = linear_sum_assignment(problem.cost)[1].astype(np.int64)
    reach = problem.reach(start)
    found, _ = _anneal.anneal(terms, start, reach, 50_000, 3.0, 0.15, 0)
    assert reach[np.arange(problem.n), found].all()


def test_straight_directions_of_a_hexagon_lattice():
    result = HexagonTiling().generate(bounds=(0, 0, 8, 8), tile_size=1.0)
    nbrs = neighbor_lists(result.adjacency)
    ahead = Lattice.planar(np.asarray(result.centers), nbrs).ahead
    assert ahead.shape == (len(nbrs), 6)
    assert [sorted(row[row >= 0].tolist()) for row in ahead] == [sorted(x) for x in nbrs]


def test_one_region():
    tile_of, _ = _tiles(_grid(1, 1))
    assert len(tile_of) == 1


def test_the_covered_share_of_tiles_equals_that_of_their_intersections():
    result = HexagonTiling().generate(bounds=(-3, -3, 9, 9), tile_size=1.0)
    tiles = np.asarray(result.polygons, dtype=object)
    land = box(0, 0, 5, 4).difference(box(1.3, 1.2, 2.1, 3.7))
    want = shapely.area(shapely.intersection(tiles, land)) / shapely.area(tiles)
    got = _single.covered_share(tiles, land)
    assert np.allclose(got, want, rtol=0, atol=1e-12)
    assert {0.0, 1.0} <= set(got.tolist()) and ((got > 0) & (got < 1)).any()


def test_only_unused_tiles_cut_off_from_the_edge_are_holes():
    result = HexagonTiling().generate(bounds=(0, 0, 8, 8), tile_size=1.0)
    nbrs = neighbor_lists(result.adjacency)
    middle = int(np.argmin(((np.asarray(result.centers) - 4.0) ** 2).sum(axis=1)))
    used = np.zeros(len(nbrs), dtype=bool)
    used[nbrs[middle]] = True
    assert enclosed_tiles(used, nbrs).tolist() == [middle]
    used[nbrs[middle][0]] = False  # an opening in the ring
    assert enclosed_tiles(used, nbrs).tolist() == []


def _layout(geoms, **options):
    gdf = gpd.GeoDataFrame(geometry=geoms)
    return create_symbol_cartogram(gdf, layout=TileLayout(**options), show_progress=False).layout_result


def test_a_tile_scale_of_one_changes_nothing():
    default = _layout(_grid(5, 4))
    given = _layout(_grid(5, 4), tile_scale=1.0)
    assert given.metrics.algorithm.tile_size == pytest.approx(default.metrics.algorithm.tile_size)
    assert np.allclose([t.position for t in given.transforms], [t.position for t in default.transforms])


@pytest.mark.parametrize("scale", [0.4, 2.5])
def test_the_tile_area_follows_tile_scale(scale):
    default = _layout(_grid(5, 4))
    result = _layout(_grid(5, 4), tile_scale=scale)
    metrics = result.metrics.algorithm
    area = result.tiles_gdf.geometry.area.mean() / default.tiles_gdf.geometry.area.mean()
    assert area == pytest.approx(scale)
    assert metrics.tile_size == pytest.approx(default.metrics.algorithm.tile_size * scale**0.5)
    assert metrics.regions_correct == 20
    assert 0 <= metrics.n_land_holes <= metrics.n_holes


@pytest.mark.parametrize("scale", [0.0, -1.0, float("nan"), float("inf")])
def test_a_tile_scale_must_be_a_positive_number(scale):
    with pytest.raises(ValueError, match="tile_scale must be a positive number"):
        TileLayout(tile_scale=scale)


def test_a_tile_scale_far_below_one_is_rejected():
    with pytest.raises(ValueError, match="Use a tile_scale of at least"):
        _layout(_grid(5, 4), tile_scale=1e-6)
