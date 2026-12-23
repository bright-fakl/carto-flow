"""The tile layout on the sphere (``projection="sphere"``): the hexagon grid and one tile per region."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import warnings

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pytest
import shapely
from matplotlib.colors import LogNorm, to_hex
from scipy.spatial import cKDTree
from shapely.geometry import Point, box

from carto_flow import create_symbol_cartogram, plot_globe
from carto_flow.data import load_world
from carto_flow.geo_utils import geodesic_area
from carto_flow.geo_utils.plane import RADIUS, to_plane
from carto_flow.geo_utils.projection import resolve_projection
from carto_flow.symbol_cartogram import CentroidLayout, PackingLayout, SymbolCartogram, TileLayout
from carto_flow.symbol_cartogram.layouts import Layout
from carto_flow.symbol_cartogram.layouts.tiles import _on_sphere, _sphere_grid
from carto_flow.symbol_cartogram.layouts.tiles._lattice import Lattice
from carto_flow.symbol_cartogram.layouts.tiles._on_sphere import grid_tiles
from carto_flow.symbol_cartogram.layouts.tiles._sphere_grid import SphereLattice, build_grid, grid_indices, tile_count

# ---------------------------------------------------------------------------
# The grid
# ---------------------------------------------------------------------------

GRIDS = [(1, 0), (1, 1), (2, 0), (3, 2), (6, 3)]


def _degrees(grid):
    return np.array([len(around) for around in grid.neighbors])


@pytest.mark.parametrize(("m", "n"), GRIDS)
def test_grid_has_the_count_of_a_goldberg_polyhedron_with_twelve_pentagons(m, n):
    grid = build_grid(m, n)
    assert len(grid.centers) == tile_count(m, n) == 10 * (m * m + m * n + n * n) + 2
    degree = _degrees(grid)
    assert (degree == 5).sum() == 12
    assert (degree == 6).sum() == len(grid.centers) - 12


@pytest.mark.parametrize(("m", "n"), GRIDS)
def test_grid_tiles_cover_the_sphere_once_and_neighbors_are_symmetric(m, n):
    grid = build_grid(m, n)
    np.testing.assert_allclose(np.linalg.norm(grid.centers, axis=1), 1.0)
    assert grid.areas.sum() == pytest.approx(4 * np.pi)
    for t, around in enumerate(grid.neighbors):
        assert t not in around
        assert all(t in grid.neighbors[u] for u in around)
        assert len(grid.corners[t]) == len(around)  # an edge for every neighbor


def test_lloyd_relaxation_makes_the_areas_nearly_equal():
    grid = build_grid(6, 3)
    relative = grid.areas / grid.areas.mean()
    assert relative.min() > 0.8 and relative.max() < 1.05
    unrelaxed = _sphere_grid._centers(6, 3)
    polygons, _, _ = _sphere_grid._cells(unrelaxed)
    before = np.array([_sphere_grid._fan_areas(c, p).sum() for c, p in zip(unrelaxed, polygons, strict=True)])
    assert np.ptp(before / before.mean()) > 2 * np.ptp(relative)


@pytest.mark.parametrize("rotation", [0.0, 25.0, 180.0])
def test_a_pentagon_is_centered_on_each_pole_and_rotation_keeps_it(rotation):
    grid = build_grid(6, 3, rotation)
    for pole in ((0.0, 0.0, 1.0), (0.0, 0.0, -1.0)):
        t = int(np.argmax(grid.centers @ np.array(pole)))
        np.testing.assert_allclose(grid.centers[t], pole, atol=1e-9)
        assert len(grid.neighbors[t]) == 5


def test_rotation_turns_the_grid_about_the_polar_axis():
    plain, turned = build_grid(3, 2), build_grid(3, 2, 30.0)
    assert turned.neighbors == plain.neighbors
    np.testing.assert_allclose(turned.centers[:, 2], plain.centers[:, 2], atol=1e-12)
    lon = np.degrees(
        np.arctan2(turned.centers[:, 1], turned.centers[:, 0]) - np.arctan2(plain.centers[:, 1], plain.centers[:, 0])
    )
    off_pole = np.abs(plain.centers[:, 2]) < 1 - 1e-9
    np.testing.assert_allclose(np.mod(lon[off_pole] + 180, 360) - 180, 30.0, atol=1e-6)


def test_tiles_are_neighbors_across_longitude_180():
    grid = build_grid(6, 3)
    lon = np.degrees(np.arctan2(grid.centers[:, 1], grid.centers[:, 0]))
    across = [(t, u) for t, around in enumerate(grid.neighbors) for u in around if lon[t] > 150 and lon[u] < -150]
    assert across


def test_grid_indices_are_the_smallest_grid_with_enough_tiles():
    for minimum in (1, 12, 13, 100, 632, 633, 2000):
        m, n = grid_indices(minimum)
        assert tile_count(m, n) >= minimum
        assert not any(minimum <= tile_count(a, b) < tile_count(m, n) for a in range(1, 40) for b in range(a + 1))
    assert grid_indices(12) == (1, 0)
    assert grid_indices(13) == (1, 1)
    # a mirror-symmetric grid is preferred where two grids have the same count (912: (9, 1) and (6, 5))
    assert tile_count(9, 1) == tile_count(6, 5)
    assert grid_indices(912) == (9, 1)


def test_the_lattice_measures_great_circle_angles():
    grid = build_grid(2, 0)
    lattice = grid.lattice()
    assert isinstance(lattice, SphereLattice)
    np.testing.assert_array_equal(lattice.normals, lattice.centers)
    angle = lattice.squared_distance(lattice.centers[:3]) ** 0.5
    expected = np.arccos(np.clip(lattice.centers[:3] @ lattice.centers.T, -1, 1))
    np.testing.assert_allclose(angle, expected, atol=1e-6)


def test_the_grid_is_kept_between_calls():
    assert build_grid(3, 2) is build_grid(3, 2)


# ---------------------------------------------------------------------------
# The layout
# ---------------------------------------------------------------------------


def _regions(boxes, values=None):
    geometry = gpd.GeoSeries([box(*b) for b in boxes], crs="EPSG:4326").segmentize(1)
    return gpd.GeoDataFrame({"value": values or [1.0] * len(boxes)}, geometry=geometry)


def _tiles(gdf, size="value", **kwargs):
    layout = kwargs.pop("layout", TileLayout())
    return create_symbol_cartogram(gdf, size, layout=layout, projection="sphere", show_progress=False, **kwargs)


@pytest.fixture(scope="module")
def belt():
    """Twelve regions side by side along the equator, the last two across longitude 180."""
    return _regions([(-180 + 30 * i, -10, -150 + 30 * i, 10) for i in range(12)])


@pytest.fixture(scope="module")
def belt_result(belt):
    return _tiles(belt)


@pytest.fixture(scope="module")
def world():
    return load_world()


@pytest.fixture(scope="module")
def world_result(world):
    return _tiles(world, "pop_est")


def _grid_of(result):
    return build_grid(*grid_indices(result.layout_result.metrics.algorithm.n_tiles))


def test_every_region_gets_one_tile_of_the_grid(belt_result):
    layout = belt_result.layout_result
    assert layout.projection == "sphere"
    assert len(layout.assignments) == 12 == len(set(layout.assignments.tolist()))
    assert len(belt_result.symbols) == 12
    assert layout.metrics.algorithm.n_tiles >= 12
    assert layout.metrics.converged


def test_tiles_and_regions_are_in_longitude_and_latitude(belt_result):
    layout = belt_result.layout_result
    for frame in (layout.tiles_gdf, layout.regions_gdf):
        assert frame.crs == "EPSG:4326"
        assert len(frame) == 12
        assert frame.geometry.is_valid.all()
        assert np.abs(shapely.bounds(np.asarray(frame.geometry.values, dtype=object))).max() <= 180.0 + 1e-9
    assert layout.tiles_gdf["geometry_id"].tolist() == list(range(12))
    assert layout.regions_gdf["tile_count"].tolist() == [1] * 12
    assert layout.regions_gdf["target_count"].tolist() == [1] * 12


def test_tiles_do_not_overlap_and_have_nearly_equal_areas(world_result):
    tiles = world_result.layout_result.tiles_gdf
    area = np.asarray(geodesic_area(tiles))
    assert area.max() / area.min() < 1.4
    union = shapely.union_all(np.asarray(tiles.geometry.values, dtype=object))
    assert float(geodesic_area(gpd.GeoSeries([union], crs=tiles.crs))[0]) == pytest.approx(area.sum(), rel=1e-6)


def test_symbols_fill_their_tiles_in_their_own_projection(belt):
    result = _tiles(belt, None)  # no size: every symbol fills its tile
    tiles = result.layout_result.tiles_gdf
    area = np.asarray(geodesic_area(result.symbols))
    np.testing.assert_allclose(area, np.asarray(geodesic_area(tiles)) / 1.05**2, rtol=2e-2)
    assert (result.symbols["_symbol_y"].abs() <= 90).all()
    assert (result.symbols["_symbol_x"].abs() <= 180).all()


def test_symbols_follow_the_sizes_as_on_the_plane(belt):
    sizes = belt.assign(value=np.arange(1.0, 13.0))
    result = _tiles(sizes)
    area = np.asarray(geodesic_area(result.symbols))
    tile = np.asarray(geodesic_area(result.layout_result.tiles_gdf))
    share = area / tile
    assert share.max() == pytest.approx(1 / 1.05**2, rel=3e-2)  # the largest symbol fills its tile
    np.testing.assert_allclose(share / share.max(), sizes["value"] / 12.0, rtol=3e-2)


def test_neighbors_across_longitude_180_get_neighboring_tiles(belt_result):
    layout = belt_result.layout_result
    grid = _grid_of(belt_result)
    tile = layout.assignments
    assert layout.adjacency[0, 11] > 0 or layout.adjacency[11, 0] > 0
    for a, b in ((0, 11), (3, 4), (7, 8)):
        assert tile[b] in grid.neighbors[tile[a]]


def test_the_tiles_of_the_world_keep_most_neighbors_and_the_land_under_them(world, world_result):
    layout = world_result.layout_result
    grid = _grid_of(world_result)
    tile = layout.assignments
    pairs = np.argwhere(np.triu(np.maximum(layout.adjacency, layout.adjacency.T) > 0, 1))
    kept = sum(int(tile[b] in grid.neighbors[tile[a]]) for a, b in pairs)
    assert kept / len(pairs) > 0.6
    # the mean distance of a tile from its region is a small multiple of the distance between tiles
    assert world_result.symbols["_displacement"].mean() < 2.0 * grid.step * RADIUS
    assert layout.metrics.algorithm.regions_correct == len(world)


def test_tile_scale_sets_the_grid(belt):
    fine = _tiles(belt, layout=TileLayout(tile_scale=0.5)).layout_result.metrics.algorithm.n_tiles
    coarse = _tiles(belt, layout=TileLayout(tile_scale=2.0)).layout_result.metrics.algorithm.n_tiles
    assert fine > coarse >= 12


def test_a_grid_of_too_many_tiles_raises():
    small = _regions([(0, 0, 0.5, 0.5), (1, 0, 1.5, 0.5), (2, 0, 2.5, 0.5)])
    with pytest.raises(ValueError, match=r"need \d+ tiles, and at most 6000"):
        _tiles(small)


def test_rotation_turns_the_grid_and_keeps_every_region_placed(belt):
    result = _tiles(belt, layout=TileLayout(rotation=15.0))
    assert len(set(result.layout_result.assignments.tolist())) == 12
    assert result.layout_result.tiles_gdf.geometry.is_valid.all()


def test_the_result_is_the_same_for_the_same_input(belt, belt_result):
    again = _tiles(belt)
    np.testing.assert_array_equal(again.layout_result.assignments, belt_result.layout_result.assignments)


def test_a_supplied_adjacency_is_used(belt, belt_result):
    adjacency = np.zeros((12, 12))
    adjacency[0, 2] = adjacency[2, 0] = 1.0
    grid = _grid_of(belt_result)
    tile = belt_result.layout_result.assignments
    assert tile[2] not in grid.neighbors[tile[0]]
    tile = _tiles(belt, adjacency=adjacency).layout_result.assignments
    assert tile[2] in grid.neighbors[tile[0]]


def test_islands_on_both_sides_of_longitude_180_are_placed():
    islands = _regions([
        (170, -5, 175, 0),
        (176, -5, 179.9, 0),
        (-179.9, -5, -176, 0),
        (-175, -5, -170, 0),
        (0, 0, 5, 5),
    ])
    result = _tiles(islands)
    layout = result.layout_result
    grid = _grid_of(result)
    tile = layout.assignments
    assert len(set(tile.tolist())) == 5
    # the islands on the two sides of 180 are 0.2 degrees apart: their tiles are near each other
    angle = np.arccos(np.clip(grid.centers[tile[1]] @ grid.centers[tile[2]], -1, 1))
    assert angle < 2.5 * grid.step
    assert result.layout_result.tiles_gdf.geometry.is_valid.all()


def test_regions_at_the_poles():
    regions = _regions([(-180, 70, 180, 90), (-180, -90, 180, -60), (0, -10, 10, 10), (40, 0, 60, 20)])
    result = _tiles(regions)
    layout = result.layout_result
    assert layout.tiles_gdf.geometry.is_valid.all()
    assert result.symbols.geometry.is_valid.all()
    tile = layout.assignments
    grid = _grid_of(result)
    # the polar regions take the tiles centered on the poles
    assert grid.centers[tile[0]][2] > 0.95
    assert grid.centers[tile[1]][2] < -0.95


def test_land_masses_join_regions_across_longitude_180():
    plane = np.asarray(
        to_plane(_regions([(170, -5, 180, 5), (-180, -5, -170, 5), (0, 0, 10, 10)])).geometry.values, dtype=object
    )
    part = _on_sphere.land_masses(plane)
    assert part[0] == part[1] != part[2]
    assert part[0] == 0  # the mass of two regions comes first


def test_near_regions_are_found_over_the_sphere():
    from carto_flow.symbol_cartogram.layouts.tiles._sphere_grid import build_grid

    # two squares on either side of longitude 180 with a gap, one far away
    regions = _regions([(170, -2, 179, 2), (-179, -2, -170, 2), (0, 0, 9, 4)])
    plane = list(to_plane(regions).geometry.values)
    grid = build_grid(6, 3)
    problem = _on_sphere._SphereProblem.__new__(_on_sphere._SphereProblem)
    problem.step = grid.step
    problem._near = np.zeros((3, 3), dtype=bool)
    i, j = problem._nearby(plane, 0.5 * grid.step)
    assert set(zip(i.tolist(), j.tolist(), strict=True)) == {(0, 1), (1, 0)}


# ---------------------------------------------------------------------------
# Options and results that the layout does not support on the sphere
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("layout", "name"),
    [
        (TileLayout(offset=(0.5, 0.0)), "offset"),
        (TileLayout(tiling="square"), "tiling"),
    ],
)
def test_options_without_a_sphere_method_raise(belt, layout, name):
    with pytest.raises(ValueError, match=f"does not support.*{name}"):
        _tiles(belt, layout=layout)


# ---------------------------------------------------------------------------
# pre_morph
# ---------------------------------------------------------------------------

_MORPH = {"n_iter": 100, "grid": 64, "show_progress": False}


def _morph_layout(**kwargs):
    from carto_flow.flow_cartogram import MorphOptions

    return TileLayout(pre_morph=True, morph_options=MorphOptions(**_MORPH), **kwargs)


def _sized_belt(belt):
    return belt.assign(n=[1, 4, 1, 1, 3, 1, 1, 2, 1, 1, 1, 4])


@pytest.mark.parametrize("counts", [False, True])
def test_pre_morph_places_the_tiles_of_a_belt_across_longitude_180(belt, counts):
    gdf = _sized_belt(belt) if counts else belt
    kwargs = {"tile_count": "n"} if counts else {}
    result = _tiles(gdf, layout=_morph_layout(), **kwargs).layout_result
    assert result.metrics.algorithm.pre_morphed
    assert result.metrics.algorithm.regions_correct == len(belt)
    assert not _tiles(gdf, **kwargs).layout_result.metrics.algorithm.pre_morphed


def test_the_targets_of_the_problem_are_the_centers_of_the_working_shapes(belt):
    """The position of a region stays its own; the cost of a tile follows the working shape."""
    grid = build_grid(6, 3)
    plane = list(to_plane(belt).geometry.values)
    part = _on_sphere.land_masses(np.asarray(plane, dtype=object))
    vectors = _on_sphere._centers_of(plane)
    shifted = [shapely.affinity.translate(g, xoff=3.0 * grid.step * RADIUS) for g in plane]

    same = _on_sphere._SphereProblem(plane, part, grid, None, vectors)
    moved = _on_sphere._SphereProblem(plane, part, grid, None, vectors, shifted)
    np.testing.assert_array_equal(moved.position, same.position)
    assert not np.allclose(moved.cost, same.cost)
    # the nearest tile of a region moves east with its working shape
    east = np.degrees(np.arctan2(grid.centers[:, 1], grid.centers[:, 0]))
    move = (east[np.argmin(moved.cost, axis=1)] - east[np.argmin(same.cost, axis=1)] + 180.0) % 360.0 - 180.0
    assert np.all(move > 0)


@pytest.mark.parametrize("sphere", [False, True])
def test_pre_morph_warns_when_it_stops_before_the_targets(sphere):
    """The same warning on the plane and the sphere; a morph that converges does not warn."""
    from carto_flow.flow_cartogram import MorphOptions
    from carto_flow.symbol_cartogram.layouts.tiles._premorph import morph_pieces

    capacity = np.array([1, 4, 1, 2, 1, 3])
    if sphere:
        boxes = gpd.GeoSeries([box(-180 + 30 * i, -10, -150 + 30 * i, 10) for i in range(6)], crs="EPSG:4326")
        pieces = list(to_plane(gpd.GeoDataFrame(geometry=boxes.segmentize(1))).geometry.values)
    else:
        pieces = [box(i, 0, i + 1, 1) for i in range(6)]

    def run(n_iter):
        options = MorphOptions(n_iter=n_iter, grid=64, show_progress=False)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _, morphed = morph_pieces(pieces, capacity, options, False, sphere=sphere)
        assert morphed
        return [w for w in caught if "pre_morph" in str(w.message)]

    with_few = run(2)
    assert len(with_few) == 1
    assert "stopped before the areas reached their targets" in str(with_few[0].message)
    assert "MorphOptions(n_iter=...)" in str(with_few[0].message)
    assert not run(100)


def test_a_failing_pre_morph_falls_back_to_the_input(belt, monkeypatch):
    import carto_flow.flow_cartogram as flow

    def fail(*args, **kwargs):
        raise RuntimeError("no morph")

    monkeypatch.setattr(flow, "create_flow_cartogram", fail)
    with pytest.warns(UserWarning, match="pre_morph failed"):
        result = _tiles(belt, layout=_morph_layout()).layout_result
    assert not result.metrics.algorithm.pre_morphed
    np.testing.assert_array_equal(result.assignments, _tiles(belt).layout_result.assignments)


@pytest.mark.parametrize("projection", ["sphere", None])
def test_pre_morph_rejects_point_input(projection):
    points = gpd.GeoDataFrame({"v": [1.0, 2.0]}, geometry=[Point(0, 0), Point(10, 10)], crs="EPSG:4326")
    with pytest.raises(ValueError, match=r"pre_morph.*point input"):
        create_symbol_cartogram(
            points,
            "v",
            layout=TileLayout(pre_morph=True),
            projection=projection,
            boundary=box(-20, -20, 20, 20),
            show_progress=False,
        )


def test_a_tile_count_of_one_everywhere_is_one_tile_per_region(belt):
    result = _tiles(belt.assign(n=1), tile_count="n")
    assert len(result.symbols) == 12


def test_point_input_gives_one_tile_per_point():
    points = gpd.GeoDataFrame({"v": [1.0, 2.0]}, geometry=[Point(0, 0), Point(10, 10)], crs="EPSG:4326")
    for shape in ("cell", "disk"):
        result = create_symbol_cartogram(
            points,
            "v",
            layout="tiles",
            projection="sphere",
            boundary=box(-20, -20, 20, 20),
            point_shapes=shape,
            show_progress=False,
        )
        assert len(result.symbols) == 2


def test_point_input_with_a_grouping_or_tile_counts_on_the_sphere():
    rng = np.random.default_rng(1)
    points = gpd.GeoDataFrame(
        {"v": rng.uniform(1, 5, 9), "g": list("aaabbbccc"), "n": [1, 2, 1, 1, 1, 2, 1, 1, 1]},
        geometry=[Point(x, y) for x, y in zip(rng.uniform(-30, 30, 9), rng.uniform(0, 40, 9), strict=True)],
        crs="EPSG:4326",
    )
    for kwargs, count in (({"group_by": "g"}, 9), ({"tile_count": "n"}, 11)):
        result = create_symbol_cartogram(
            points,
            "v",
            layout="tiles",
            projection="sphere",
            boundary=box(-40, -5, 40, 50),
            show_progress=False,
            **kwargs,
        )
        assert len(result.symbols) == count


def test_pre_scale_raises(belt):
    with pytest.raises(ValueError, match="pre_scale"):
        _tiles(belt, pre_scale=True)


def test_plot_tiling_draws_every_tile_of_the_grid(belt, tmp_path):
    result = _tiles(belt, layout=TileLayout(rotation=17.0))
    n_tiles = result.layout_result.metrics.algorithm.n_tiles
    # the rotation of the grid is recovered: the used tiles are those of the result
    drawn = grid_tiles(result.layout_result)
    used = [drawn[t] for t in result.layout_result.assignments]
    assert shapely.hausdorff_distance(used, result.layout_result.tiles_gdf.geometry.values).max() < 1e-6

    result.save(tmp_path / "tiles.json")
    for cartogram in (result, SymbolCartogram.load(tmp_path / "tiles.json")):
        plot = cartogram.plot_tiling()
        assert len(plot.assigned_tiles.get_paths()) == 12
        assert len(plot.unassigned_tiles.get_paths()) == n_tiles - 12
        assert plot.symbols is not None
        assert plot.ax.get_xlim()[1] > 1.6e7  # Equal Earth, as plot()
        degrees = cartogram.plot_tiling(projection=None, show_symbols=False)
        assert degrees.ax.get_xlim() == pytest.approx((-180.0, 180.0))
        front = cartogram.plot_tiling(projection="+proj=ortho", show_symbols=False)
        assert len(front.unassigned_tiles.get_paths()) < n_tiles - 12
        plt.close("all")


def test_the_tilegram_raises_for_a_result_on_the_sphere(belt_result):
    with pytest.raises(ValueError, match=r"tilegram.*plane.*sphere"):
        belt_result.to_tilegram()
    plt.close("all")


# ---------------------------------------------------------------------------
# More than one tile per region, groups and compactness
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def counted(belt):
    return belt.assign(n=[1, 2, 3, 1, 1, 2, 1, 1, 4, 1, 1, 2])


@pytest.fixture(scope="module")
def counted_result(counted):
    return _tiles(counted, tile_count="n")


def _one_block(regions):
    """Whether each region is one polygon, or two where longitude 180 cuts it."""
    for geometry in regions.geometry:
        if geometry.geom_type == "MultiPolygon":
            west, _, east, _ = geometry.bounds
            assert west == pytest.approx(-180.0) and east == pytest.approx(180.0) and len(geometry.geoms) == 2
        else:
            assert geometry.geom_type == "Polygon"


def test_tile_count_gives_every_region_its_number_of_tiles(counted, counted_result):
    layout = counted_result.layout_result
    assert len(layout.assignments) == counted["n"].sum() == len(set(layout.assignments.tolist()))
    assert layout.regions_gdf["tile_count"].tolist() == counted["n"].tolist()
    assert layout.tiles_gdf["geometry_id"].value_counts().sort_index().tolist() == counted["n"].tolist()
    assert layout.metrics.algorithm.regions_correct == 12
    assert layout.metrics.algorithm.n_split_groups == 0
    assert len(counted_result.symbols) == counted["n"].sum()


def test_the_tiles_of_a_region_touch_and_the_region_is_their_union(counted, counted_result):
    layout = counted_result.layout_result
    grid = _grid_of(counted_result)
    tile_of = layout.tiles_gdf["geometry_id"].to_numpy()
    for region, count in enumerate(counted["n"]):
        mine = layout.assignments[tile_of == region]
        reached = {int(mine[0])}
        while True:
            more = {u for t in reached for u in grid.neighbors[t] if u in mine} - reached
            if not more:
                break
            reached |= more
        assert len(reached) == count
    regions = layout.regions_gdf
    assert regions.geometry.is_valid.all()
    _one_block(regions)
    area = np.asarray(geodesic_area(regions))
    tiles = np.asarray(geodesic_area(layout.tiles_gdf))
    np.testing.assert_allclose(area, [tiles[tile_of == i].sum() for i in range(12)], rtol=1e-4)


def test_tile_count_keeps_regions_where_they_are(counted_result):
    layout = counted_result.layout_result
    grid = _grid_of(counted_result)
    tile_of = layout.tiles_gdf["geometry_id"].to_numpy()
    for i in range(12):
        middle = grid.centers[layout.assignments[tile_of == i]].mean(axis=0)
        lon = np.radians(-165 + 30 * i)
        angle = np.arccos(middle @ [np.cos(lon), np.sin(lon), 0.0] / np.linalg.norm(middle))
        assert angle < 1.0 * grid.step


def test_group_by_gives_every_group_one_connected_block(belt):
    grouped = belt.assign(g=list("aaabbbcccddd"))
    result = _tiles(grouped, group_by="g")
    layout = result.layout_result
    assert len(layout.regions_gdf) == 4
    assert layout.regions_gdf["tile_count"].tolist() == [3, 3, 3, 3]
    assert layout.regions_gdf["target_count"].tolist() == [3, 3, 3, 3]
    assert layout.regions_gdf["group_id"].tolist() == [0, 1, 2, 3]
    assert layout.regions_gdf.geometry.is_valid.all()
    _one_block(layout.regions_gdf)  # a block of touching tiles is one polygon, or two across longitude 180
    assert layout.metrics.algorithm.n_split_groups == 0
    assert layout.group_ids is not None and len(layout.group_ids) == 12
    assert len(result.symbols) == 12


def test_group_by_with_a_supplied_adjacency_arranges_the_members(belt):
    grouped = belt.assign(g=list("aaaaaabbbbbb"))
    adjacency = np.zeros((12, 12))
    adjacency[0, 5] = adjacency[5, 0] = 1.0
    result = _tiles(grouped, group_by="g", adjacency=adjacency)
    grid = _grid_of(result)
    tile = {
        int(r): int(t)
        for t, r in zip(result.layout_result.assignments, result.layout_result.source_indices, strict=True)
    }
    assert tile[5] in grid.neighbors[tile[0]]


def test_compactness_limits_the_tiles_a_region_may_use(belt):
    loose = _tiles(belt, layout=TileLayout(compactness=0.0)).layout_result.metrics.algorithm
    tight = _tiles(belt, layout=TileLayout(compactness=1.0)).layout_result.metrics.algorithm
    middle = _tiles(belt, layout=TileLayout(compactness=0.5)).layout_result.metrics.algorithm
    assert loose.n_allowed == loose.n_tiles
    assert tight.n_allowed == 12
    assert 12 < middle.n_allowed < loose.n_allowed
    assert tight.regions_correct == middle.regions_correct == 12


def test_tile_count_with_every_tile_usable(counted):
    result = _tiles(counted, tile_count="n", layout=TileLayout(compactness=0.0))
    algorithm = result.layout_result.metrics.algorithm
    assert algorithm.n_allowed == algorithm.n_tiles
    assert algorithm.regions_correct == 12


def test_the_allocation_of_tiles_keeps_to_the_land_masses():
    # two masses of regions far apart: a region never takes a tile among the regions of the other mass
    regions = _regions([(0, 0, 10, 10), (10, 0, 20, 10), (100, 0, 110, 10), (110, 0, 120, 10)])
    result = _tiles(regions.assign(n=[2, 2, 2, 2]), tile_count="n")
    layout = result.layout_result
    grid = _grid_of(result)
    tile_of = layout.tiles_gdf["geometry_id"].to_numpy()
    east = np.degrees(np.arctan2(grid.centers[layout.assignments][:, 1], grid.centers[layout.assignments][:, 0]))
    assert np.all(east[tile_of < 2] < 60) and np.all(east[tile_of >= 2] > 60)


def test_a_region_with_a_far_part_gets_tiles_near_both_parts():
    main = box(0, 0, 20, 20)
    far = box(100, 0, 110, 10)
    geometry = gpd.GeoSeries(
        [shapely.MultiPolygon([main, far]), box(20, 0, 40, 20), box(120, 0, 140, 20)], crs="EPSG:4326"
    ).segmentize(1)
    gdf = gpd.GeoDataFrame({"value": [3.0, 1.0, 1.0], "n": [4, 1, 1]}, geometry=geometry)
    result = _tiles(gdf, tile_count="n")
    layout = result.layout_result
    grid = _grid_of(result)
    mine = layout.assignments[layout.tiles_gdf["geometry_id"].to_numpy() == 0]
    lon = np.degrees(np.arctan2(grid.centers[mine][:, 1], grid.centers[mine][:, 0]))
    assert len(mine) == 4
    assert (lon < 60).any() and (lon > 60).any()  # tiles near the main part and a tile near the far part
    assert layout.metrics.algorithm.regions_correct == 3


def test_parts_on_both_sides_of_longitude_180_stay_one_piece():
    across = shapely.MultiPolygon([box(170, -5, 180, 5), box(-180, -5, -170, 5)])
    geometry = gpd.GeoSeries([across, box(150, -5, 169, 5)], crs="EPSG:4326").segmentize(1)
    result = _tiles(gpd.GeoDataFrame({"value": [4.0, 1.0], "n": [4, 1]}, geometry=geometry), tile_count="n")
    layout = result.layout_result
    assert layout.metrics.algorithm.n_split_groups == 0
    assert layout.metrics.algorithm.regions_correct == 2
    assert (layout.regions_gdf.geometry.geom_type == "MultiPolygon").iloc[0]  # one block, cut at longitude 180
    assert layout.regions_gdf.geometry.is_valid.all()


# ---------------------------------------------------------------------------
# components, the coast term and the orientation of the grid
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def mainland_and_islands():
    """Six regions in a row along the equator and two single-region islands, one east and one west of the row."""
    return _regions([(10 * i, 0, 10 * i + 10, 10) for i in range(6)] + [(100, 0, 110, 10), (-70, 0, -60, 10)])


def _island_tiles(result, island):
    """Angle in steps between the tile of region *island* and the nearest tile of the six regions of the row."""
    layout = result.layout_result
    grid = _grid_of(result)
    tile = layout.assignments[np.argsort(layout.tiles_gdf["geometry_id"].to_numpy(), kind="stable")]
    chord = np.linalg.norm(grid.centers[tile[:6]] - grid.centers[tile[island]], axis=1).min()
    return 2.0 * np.arcsin(chord / 2.0) / grid.step


def test_connected_and_spaced_set_islands_against_the_mainland_at_compactness_1(mainland_and_islands):
    near = {}
    for components in ("separate", "connected", "spaced"):
        result = _tiles(mainland_and_islands, layout=TileLayout(components=components, compactness=1.0))
        assert result.layout_result.metrics.algorithm.regions_correct == 8
        near[components] = [_island_tiles(result, i) for i in (6, 7)]
    assert min(near["separate"]) > 3.0
    assert max(near["connected"]) == pytest.approx(1.0, abs=0.1)  # a neighbor tile of the block
    assert min(near["spaced"]) > 1.5 and max(near["spaced"]) < 2.2  # one unused tile between


def test_connected_sets_an_island_on_the_side_of_its_position(mainland_and_islands):
    result = _tiles(mainland_and_islands, layout=TileLayout(components="connected", compactness=1.0))
    layout = result.layout_result
    grid = _grid_of(result)
    tile = layout.assignments[np.argsort(layout.tiles_gdf["geometry_id"].to_numpy(), kind="stable")]
    lon = np.degrees(np.arctan2(grid.centers[tile][:, 1], grid.centers[tile][:, 0]))
    assert lon[6] > lon[:6].max()  # the island that lies east of the row is east of its block
    assert lon[7] < lon[:6].min()


@pytest.mark.parametrize("components", ["connected", "spaced"])
def test_components_with_tile_counts_keep_the_counts_and_the_islands_near(mainland_and_islands, components):
    gdf = mainland_and_islands.assign(n=[2, 1, 2, 1, 2, 1, 3, 2])
    separate = _tiles(gdf, tile_count="n", layout=TileLayout(compactness=0.8))
    result = _tiles(gdf, tile_count="n", layout=TileLayout(components=components, compactness=0.8))
    algorithm = result.layout_result.metrics.algorithm
    assert algorithm.regions_correct == 8 and algorithm.n_split_groups == 0
    assert result.layout_result.tiles_gdf.geometry.is_valid.all()

    def gap(r):
        grid = _grid_of(r)
        layout = r.layout_result
        owner = layout.tiles_gdf["geometry_id"].to_numpy()
        main, island = layout.assignments[owner < 6], layout.assignments[owner == 6]
        chord = np.linalg.norm(grid.centers[island][:, None] - grid.centers[main][None], axis=2).min()
        return 2.0 * np.arcsin(chord / 2.0) / grid.step

    assert gap(result) < gap(separate)


def test_components_use_the_great_circle_over_longitude_180():
    # a mainland that continues over longitude 180 and an island to its west
    row = [
        (170 + 10 * i, 0, 180 + 10 * i, 10) if i < 1 else (-180 + 10 * (i - 1), 0, -170 + 10 * (i - 1), 10)
        for i in range(4)
    ]
    regions = _regions([*row, (120, 0, 130, 10)])
    result = _tiles(regions, layout=TileLayout(components="connected", compactness=1.0))
    layout = result.layout_result
    assert layout.metrics.algorithm.regions_correct == 5
    grid = _grid_of(result)
    tile = layout.assignments[np.argsort(layout.tiles_gdf["geometry_id"].to_numpy(), kind="stable")]
    chord = np.linalg.norm(grid.centers[tile[:4]] - grid.centers[tile[4]], axis=1).min()
    assert 2.0 * np.arcsin(chord / 2.0) / grid.step < 1.2  # next to the block, which lies across the seam


def test_a_land_mass_is_ranked_as_the_outline_carried_to_its_anchor():
    plane = to_plane(_regions([(0, 0, 20, 8), (20, 0, 40, 8)])).geometry
    outlines = [shapely.union_all(plane.values)]
    grid = build_grid(8, 0)
    rank = _on_sphere._tile_order(outlines, grid, grid.step)
    free = np.arange(len(grid.centers))
    middle = _on_sphere._centers_of(outlines)[0]
    own = free[rank(0, free, False, middle)]
    elsewhere = np.array([0.0, 1.0, 0.0])
    moved = free[rank(0, free, False, elsewhere)]
    # the first tiles of the order surround the point where the outline is placed
    assert (grid.centers[own[:3]] @ middle).min() > 0.95
    assert (grid.centers[moved[:3]] @ elsewhere).min() > 0.95

    # carried by the rotation along the great circle, so the outline keeps its orientation: wider than high
    def aspect(tiles, east):
        return np.ptp(tiles @ east) / np.ptp(tiles[:, 2])

    here = aspect(grid.centers[own[:40]], np.cross([0.0, 0.0, 1.0], middle))
    there = aspect(grid.centers[moved[:40]], np.array([-1.0, 0.0, 0.0]))
    assert here > 1.5 and abs(there - here) < 0.35 * here


def test_turn_takes_one_point_to_another_along_their_great_circle():
    for source, target in [
        ((1, 0, 0), (0, 1, 0)),
        ((0, 0, 1), (0, 0, -1)),
        ((1, 0, 0), (1, 0, 0)),
        ((0, 0, 1), (1, 0, 1)),
    ]:
        a, b = (np.array(v, dtype=float) / np.linalg.norm(v) for v in (source, target))
        turn = _on_sphere._turn(a, b)
        np.testing.assert_allclose(turn @ a, b, atol=1e-12)
        np.testing.assert_allclose(turn @ turn.T, np.eye(3), atol=1e-12)


def test_the_planar_lattice_returns_directions_as_they_are():
    lattice = Lattice.planar(np.array([[0.0, 0.0], [1.0, 0.0]]), [[1], [0]])
    vectors = np.array([[0.6, 0.8, 0.0], [0.0, 0.0, 0.0]])
    np.testing.assert_array_equal(lattice.tangent(vectors, 0), vectors)


def test_the_sphere_lattice_projects_directions_onto_the_tangent_plane_keeping_length():
    grid = build_grid(3, 0)
    lattice = grid.lattice()
    t = 5
    vectors = np.array([[1.0, 0.0, 0.0], [0.3, -0.4, 0.5], [0.0, 0.0, 0.0]])
    tangent = lattice.tangent(vectors, t)
    np.testing.assert_allclose(tangent @ lattice.normals[t], 0.0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(tangent, axis=1), np.linalg.norm(vectors, axis=1), atol=1e-12)
    np.testing.assert_allclose(
        lattice.tangent(lattice.normals[t][None], t), 0.0, atol=1e-12
    )  # no direction along the normal


@pytest.mark.parametrize("latitude", [0.0, 40.0, 75.0])
def test_the_coast_of_a_region_points_away_from_its_neighbor_in_the_tangent_plane(latitude):
    plane = to_plane(_regions([(0, latitude, 10, latitude + 10), (10, latitude, 20, latitude + 10)])).geometry
    shapes = list(plane.values)
    vectors = _on_sphere._centers_of(shapes)
    problem = _on_sphere._SphereProblem.__new__(_on_sphere._SphereProblem)
    problem._vectors = vectors
    share, direction = problem._coasts(shapes, 0.1)
    assert np.all((share > 0.5) & (share < 0.9))  # three of the four sides have no neighbor
    for r, sign in ((0, -1.0), (1, 1.0)):
        east = np.cross([0.0, 0.0, 1.0], vectors[r])
        east /= np.linalg.norm(east)
        assert np.linalg.norm(direction[r]) == pytest.approx(1.0)
        assert abs(direction[r] @ vectors[r]) < 1e-9
        assert sign * (direction[r] @ east) > 0.9


def test_the_coast_side_of_a_coastal_region_is_the_neighbor_tile_toward_its_coast(monkeypatch):
    seen = []
    original = _on_sphere.solve_problem

    def capture(problem, usable=None):
        seen.append(problem)
        return original(problem, usable)

    monkeypatch.setattr(_on_sphere, "solve_problem", capture)
    _tiles(_regions([(0, 0, 10, 10), (10, 0, 20, 10), (20, 0, 30, 10)]))
    problem = seen[0]
    terms = problem.terms()
    lattice = problem.lattice
    assert (terms.coast > 0).all()
    for r, west in ((0, True), (2, False)):
        near = np.argsort(-(lattice.centers @ problem.position[r]))[:5]  # the tiles around the region
        for t in near:
            u = terms.side[r, t]
            assert u >= 0
            east = np.cross([0.0, 0.0, 1.0], lattice.centers[t])
            toward = lattice.centers[u] - lattice.centers[t]
            assert (toward @ east < 0) == west


@pytest.mark.parametrize("turn", [72.0, -72.0, 360.0])
def test_the_grid_repeats_every_72_degrees_about_the_polar_axis(turn):
    plain, turned = build_grid(6, 3), build_grid(6, 3, turn)
    distance, _ = cKDTree(plain.centers).query(turned.centers)
    assert distance.max() < 1e-9
    distance, _ = cKDTree(plain.centers).query(build_grid(6, 3, 36.0).centers)
    assert distance.max() > 1e-3  # a half period gives a different grid


def test_the_pentagons_other_than_the_polar_ones_turn_with_the_grid():
    def pentagons(grid):
        return np.array([c for c, around in zip(grid.centers, grid.neighbors, strict=True) if len(around) == 5])

    plain, turned = pentagons(build_grid(6, 3)), pentagons(build_grid(6, 3, 30.0))
    assert len(plain) == len(turned) == 12
    assert (np.abs(plain[:, 2]) > 0.99).sum() == 2
    unmoved = [bool(np.min(np.linalg.norm(plain - c, axis=1)) < 1e-9) for c in turned]
    assert sum(unmoved) == 2  # only the two polar pentagons stay in place


def test_a_world_with_tile_counts_has_every_count(world):
    world = world[world["continent"] != "Antarctica"].assign()
    world["n"] = np.maximum(1, np.round(world["pop_est"] / 6e7)).astype(int)
    result = _tiles(world, "pop_est", tile_count="n")
    regions = result.layout_result.regions_gdf
    assert (regions["tile_count"] == regions["target_count"]).all()
    assert result.layout_result.metrics.algorithm.n_tiles <= 6000


def test_the_lattice_edge_distance_is_zero_at_the_edge_of_the_allowed_tiles():
    grid = build_grid(6, 3)
    lattice = grid.lattice()
    allowed = np.flatnonzero(grid.centers[:, 2] > 0)
    depth = lattice.edge_distance(allowed, grid.step)
    assert depth.min() == 0.0 and depth.max() > 3.0
    assert depth[np.argmax(grid.centers[allowed][:, 2])] == depth.max()
    np.testing.assert_array_equal(lattice.edge_distance(np.arange(len(grid.centers)), grid.step), 0.0)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def test_the_result_can_be_drawn_on_a_globe_and_restyled(belt_result):
    plot_globe(belt_result, "value", view=(180, 0))
    plt.close("all")
    restyled = belt_result.restyle(symbol="circle", scale=0.8)
    assert len(restyled.symbols) == 12 and restyled.symbols.geometry.is_valid.all()
    gdf = belt_result.to_geodataframe()
    assert gdf.crs == "EPSG:4326" and len(gdf) == 12


def test_save_and_load_keep_the_tiles_and_the_shapes_of_the_symbols(belt_result, tmp_path):
    belt_result.save(tmp_path / "tiles.json")
    loaded = SymbolCartogram.load(tmp_path / "tiles.json")
    before, after = belt_result.layout_result, loaded.layout_result
    assert after.projection == "sphere"
    np.testing.assert_array_equal(after.assignments, before.assignments)
    np.testing.assert_array_equal(after.counts, before.counts)
    assert after.metrics.algorithm.n_tiles == before.metrics.algorithm.n_tiles
    assert after.tiles_gdf.geometry.geom_equals_exact(before.tiles_gdf.geometry, 1e-9).all()
    assert after.regions_gdf.geometry.geom_equals_exact(before.regions_gdf.geometry, 1e-9).all()
    for old, new in zip(belt_result.symbols.geometry, loaded.restyle().symbols.geometry, strict=True):
        assert old.equals_exact(new, 1e-6)
    with pytest.raises(ValueError, match="sphere"):
        loaded.to_tilegram()


def test_landmarks_are_placed_in_the_tiles(belt):
    landmarks = {"points": gpd.GeoDataFrame(geometry=[Point(-175, 0), Point(5, 0)], crs="EPSG:4326")}
    result = create_symbol_cartogram(
        belt, "value", layout="tiles", projection="sphere", landmarks=landmarks, show_progress=False
    )
    placed = result.landmarks["points"]
    for point, region in zip(placed.geometry, (0, 6), strict=True):
        assert result.symbols.geometry[region].buffer(1e-6).contains(point)


# ---------------------------------------------------------------------------
# projection="auto"
# ---------------------------------------------------------------------------


def test_layouts_declare_whether_auto_chooses_the_sphere():
    assert Layout.sphere_on_auto is True
    assert PackingLayout.sphere_on_auto is True
    assert CentroidLayout.sphere_on_auto is True
    assert TileLayout.sphere_on_auto is False
    assert TileLayout.supports_sphere


def _wide():
    return _regions([(-180, -60, 0, 60), (0, -60, 180, 60)])


def test_auto_picks_the_sphere_only_if_the_layout_allows_it():
    assert resolve_projection(_wide(), auto_sphere=True).sphere
    with pytest.warns(UserWarning, match="projection='auto'.*Equal Earth.*only with projection='sphere'"):
        resolution = resolve_projection(_wide(), auto_sphere=False, method="TileLayout")
    assert not resolution.sphere and resolution.crs.to_epsg() == 8857
    # an explicit request needs only the sphere method
    assert resolve_projection(_wide(), "sphere", auto_sphere=False).sphere


def test_data_that_a_local_projection_covers_does_not_depend_on_it():
    local = _regions([(0, 0, 10, 10), (10, 0, 20, 10)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert not resolve_projection(local, auto_sphere=False).sphere


def test_auto_keeps_the_tiles_of_the_world_planar_and_the_other_layouts_on_the_sphere(world):
    with pytest.warns(UserWarning, match="only with projection='sphere'"):
        tiles = create_symbol_cartogram(world, "pop_est", layout="tiles", show_progress=False)
    assert tiles.projection.to_epsg() == 8857
    assert tiles.layout_result.projection is None
    centroid = create_symbol_cartogram(world, "pop_est", layout="centroid", show_progress=False)
    assert centroid.projection == "sphere"


def test_the_call_reads_the_attribute_and_not_the_name_of_a_layout(world):
    class QuietCentroid(CentroidLayout):
        sphere_on_auto = False

    with pytest.warns(UserWarning, match="QuietCentroid uses the sphere only with projection='sphere'"):
        planar = create_symbol_cartogram(world, "pop_est", layout=QuietCentroid(), show_progress=False)
    assert planar.projection != "sphere"
    on_request = create_symbol_cartogram(
        world, "pop_est", layout=QuietCentroid(), projection="sphere", show_progress=False
    )
    assert on_request.projection == "sphere"


# ---------------------------------------------------------------------------
# plot_tiling on a globe
# ---------------------------------------------------------------------------


def test_plot_tiling_on_a_globe(belt):
    result = _tiles(belt)
    n_tiles = result.layout_result.metrics.algorithm.n_tiles
    plot = result.plot_tiling(view=(20, 30), facecolor="value")
    assert plot.ax.get_xlim() == pytest.approx((-1.02, 1.02))
    assert plot.assigned_tiles is not None and plot.unassigned_tiles is not None
    assert plot.allowed_tiles is None
    assert len(plot.symbols.collections) == 1
    # the far side is cut off
    assert len(plot.unassigned_tiles.get_paths()) < n_tiles
    assert np.abs(np.concatenate([p.vertices for p in plot.unassigned_tiles.get_paths()])).max() <= 1.0
    plt.close("all")

    by_data = result.plot_tiling(view=belt.iloc[:1], show_symbols=False)
    assert by_data.symbols is None
    assert by_data.ax._carto_globe_view == pytest.approx(plot_globe(belt.iloc[:1]).view)
    plt.close("all")


def test_plot_tiling_on_a_globe_shows_what_is_asked_for(belt):
    result = _tiles(belt)
    nothing = result.plot_tiling(view=(20, 30), show_symbols=False, show_assigned=False, show_unassigned=False)
    assert nothing.assigned_tiles is None and nothing.unassigned_tiles is None
    assert nothing.ax.patches  # the ocean
    marked = result.plot_tiling(view=(20, 30), show_allowed=True)
    assert marked.assigned_tiles is None and marked.allowed_tiles is not None
    plt.close("all")


def test_plot_tiling_on_a_globe_draws_no_line_from_the_pole(belt):
    plot = _tiles(belt).plot_tiling(view=(20, 60), show_symbols=False, ax=None)
    # the graticule, below the tiles, has that meridian
    outlines = [c for c in plot.ax.collections if hasattr(c, "get_segments") and c.get_zorder() >= 1]
    segments = [s for c in outlines for s in c.get_segments()]
    lines = shapely.multilinestrings([shapely.linestrings(s) for s in segments if len(s) > 1])
    # the pentagon on the north pole is cut along longitude 180; points inside it on that meridian
    for lat in (89.0, 88.0):
        x = np.cos(np.radians(lat)) * np.sin(np.radians(180.0 - 20.0))
        y = np.cos(np.radians(60.0)) * np.sin(np.radians(lat))
        y -= np.sin(np.radians(60.0)) * np.cos(np.radians(lat)) * np.cos(np.radians(180.0 - 20.0))
        assert lines.distance(Point(x, y)) > 0.01
    plt.close("all")


def test_plot_tiling_on_a_globe_takes_the_color_scale_of_plot(belt):
    result = _tiles(belt.assign(wide=np.logspace(0, 5, len(belt))))
    flat = result.plot(facecolor="wide")
    globe = result.plot_tiling(view=(20, 30), facecolor="wide", legend=False)
    assert isinstance(flat.colorbar.norm, LogNorm)
    assert isinstance(globe.symbols.collections[0].norm, LogNorm)
    plt.close("all")


def test_plot_tiling_on_a_globe_takes_the_category_colors_of_plot(belt):
    result = _tiles(belt.assign(kind=list("cab" * 4)))

    def colors(legend):
        return {t.get_text(): h.get_markerfacecolor() for t, h in zip(legend.texts, legend.legend_handles, strict=True)}

    flat = result.plot(facecolor="kind")
    globe = result.plot_tiling(view=(20, 30), facecolor="kind")
    expected = {
        t.get_text(): to_hex(h.get_facecolor())
        for t, h in zip(flat.legend.texts, flat.legend.legend_handles, strict=True)
    }
    assert {k: to_hex(v) for k, v in colors(globe.symbols.legend).items()} == expected
    plt.close("all")


def test_plot_tiling_view_errors(belt, belt_result):
    with pytest.raises(ValueError, match="not both"):
        belt_result.plot_tiling(view=(0, 0), projection=None)
    with pytest.raises(TypeError, match="labels"):
        belt_result.plot_tiling(view=(0, 0), labels="value")
    flat = create_symbol_cartogram(belt, "value", layout=TileLayout(), show_progress=False)
    with pytest.raises(ValueError, match="sphere"):
        flat.plot_tiling(view=(0, 0))
    plt.close("all")
