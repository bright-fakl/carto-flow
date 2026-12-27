"""Longitudes from 0 to 360, and weights that no cells on the sphere can follow."""

import warnings
from itertools import pairwise

import geopandas as gpd
import numpy as np
import pytest
import shapely

from carto_flow.data import load_us_states, load_world
from carto_flow.geo_utils import geodesic_area
from carto_flow.geo_utils.sphere import wrap_longitudes
from carto_flow.voronoi_cartogram import create_voronoi_cartogram


def _to_360(geometries):
    """Longitudes from 0 to 360: a part west of 0 moves by 360, and a part that crosses 0 is cut there."""
    out = []
    for geometry in geometries:
        parts = []
        for part in shapely.get_parts(geometry):
            minx, _, maxx, _ = part.bounds
            if maxx <= 0:
                parts.append(shapely.transform(part, lambda c: c + np.array([360.0, 0.0])))
            elif minx >= 0:
                parts.append(part)
            else:
                for piece in shapely.get_parts(shapely.intersection(part, shapely.box(-180, -90, 0, 90))):
                    parts.append(shapely.transform(piece, lambda c: c + np.array([360.0, 0.0])))
                parts += list(shapely.get_parts(shapely.intersection(part, shapely.box(0, -90, 180, 90))))
        out.append(shapely.union_all(parts))
    return out


@pytest.fixture(scope="module")
def countries():
    world = load_world()
    return world.sort_values("pop_est", ascending=False).iloc[:10].reset_index(drop=True)


def test_longitudes_from_0_to_360_are_wrapped(countries):
    shifted = countries.copy()
    shifted["geometry"] = _to_360(countries.geometry.values)
    assert shifted.total_bounds[2] > 180
    wrapped = wrap_longitudes(shifted)
    assert wrapped.total_bounds[0] >= -180 and wrapped.total_bounds[2] <= 180
    assert geodesic_area(wrapped) == pytest.approx(geodesic_area(countries), rel=1e-4)


def test_longitudes_within_180_are_left_alone(countries):
    assert wrap_longitudes(countries) is countries


@pytest.mark.filterwarnings("ignore:About:RuntimeWarning")
def test_voronoi_from_0_to_360_follows_the_weights(countries):
    shifted = countries.copy()
    shifted["geometry"] = _to_360(countries.geometry.values)
    result = create_voronoi_cartogram(shifted, weights="pop_est", projection="sphere", boundary="union", validate=False)
    assert result.metrics["mean_area_error_pct"] < 1.0
    cells = result.to_geodataframe()
    assert cells.total_bounds[0] >= -180 and cells.total_bounds[2] <= 180
    share = geodesic_area(cells) / geodesic_area(cells).sum()
    assert share == pytest.approx(countries.pop_est / countries.pop_est.sum(), rel=0.02)


@pytest.fixture(scope="module")
def states():
    states = load_us_states()
    return states[~states["name"].isin(["Alaska", "Hawaii"])].reset_index(drop=True)


@pytest.mark.parametrize("boundary", ["union", "bbox"])
def test_neighboring_cells_share_the_points_of_their_borders(states, boundary):
    result = create_voronoi_cartogram(states, projection="sphere", boundary=boundary)
    cells = np.asarray(result.to_geodataframe().geometry.values, dtype=object)
    assert shapely.is_empty(shapely.coverage_invalid_edges(cells)).all()
    assert len(shapely.union_all(cells).interiors) == 0


def test_the_cells_of_a_cartogram_are_input_to_another_as_a_table(states):
    cells = create_voronoi_cartogram(states, projection="sphere").to_geodataframe()
    result = create_voronoi_cartogram(cells, projection="sphere")
    assert result.metrics["mean_area_error_pct"] < 1.0


@pytest.mark.filterwarnings("ignore:Polygon overlaps a neighbor")
def test_neighbors_that_differ_by_rounding_are_input(states):
    # each region moved by less than a nanometer of its own, which leaves gaps of that size in the union of the regions
    shifted = states.copy()
    steps = np.random.default_rng(0).uniform(-1e-10, 1e-10, (len(states), 2))
    shifted["geometry"] = [
        shapely.transform(g, lambda c, d=d: c + d) for g, d in zip(states.geometry.values, steps, strict=True)
    ]
    result = create_voronoi_cartogram(shifted, projection="sphere")
    assert result.metrics["mean_area_error_pct"] < 1.0


def _bands(weights):
    edges = np.linspace(-90, 90, len(weights) + 1)
    bands = [shapely.segmentize(shapely.box(-180, a, 180, b), 5.0) for a, b in pairwise(edges)]
    return gpd.GeoDataFrame({"w": weights}, geometry=bands, crs=4326)


@pytest.mark.parametrize("weights", [[6, 2, 1, 1], [52, 30, 18], [1, 1, 3]])
def test_a_cell_cannot_hold_half_of_the_whole_earth(weights):
    with pytest.raises(ValueError, match="no cell can hold more than 50%"):
        create_voronoi_cartogram(_bands(weights), weights="w", projection="sphere", boundary="bbox", validate=False)


def test_cells_of_less_than_half_each_follow_the_weights():
    result = create_voronoi_cartogram(
        _bands([4, 3, 2, 1]), weights="w", projection="sphere", boundary="bbox", validate=False
    )
    assert result.metrics["mean_area_error_pct"] < 1.0


def test_a_cell_of_more_than_half_of_a_small_land_is_possible():
    edges = np.linspace(10, 50, 4)
    patch = gpd.GeoDataFrame(
        {"w": [1, 6, 1]},
        geometry=[shapely.segmentize(shapely.box(0, a, 90, b), 5.0) for a, b in pairwise(edges)],
        crs=4326,
    )
    result = create_voronoi_cartogram(patch, weights="w", projection="sphere", boundary="union", validate=False)
    assert result.metrics["mean_area_error_pct"] < 1.0


def test_a_belt_has_no_hemisphere_with_most_of_its_area():
    halves = gpd.GeoDataFrame(
        {"w": [3, 1]},
        geometry=[
            shapely.segmentize(shapely.box(0, -30, 180, 30), 5.0),
            shapely.segmentize(shapely.box(-180, -30, 0, 30), 5.0),
        ],
        crs=4326,
    )
    with pytest.raises(ValueError, match="no cell can hold more than"):
        create_voronoi_cartogram(halves, weights="w", projection="sphere", boundary="union", validate=False)


def test_land_that_must_change_hands_between_landmasses_is_reported_before_the_run():
    """The twelve most populous countries form separate landmasses whose weights do not match their land."""
    world = load_world()
    twelve = world.sort_values("pop_est", ascending=False).iloc[:12].reset_index(drop=True)
    with pytest.warns(RuntimeWarning) as caught:
        result = create_voronoi_cartogram(
            twelve, weights="pop_est", projection="sphere", boundary="union", validate=False
        )
    messages = [str(c.message) for c in caught]
    assert messages[0].startswith("About ")
    assert "change hands between parts of it that do not touch" in messages[0]
    # the cells take land across the water and reach the weights
    assert result.metrics["converged"] and result.metrics["max_area_error_pct"] < 1


def test_the_warning_for_cells_in_separate_groups_refers_back_to_the_warning_before():
    from carto_flow.voronoi_cartogram.sphere import _after

    group, target = np.array([0, 0, 1]), np.array([0.3, 0.3, 0.4])
    share = np.array([0.25, 0.25, 0.5])  # the groups hold 0.5 and 0.5 of the land, but their weights are 0.6 and 0.4
    assert "As warned before" in _after(group, share, target, 0.01, warned=True)
    assert "As warned before" not in _after(group, share, target, 0.01, warned=False)
    assert _after(group, target, target, 0.01, warned=True) == ""


def test_no_warning_for_regions_that_touch_or_with_a_boundary_in_one_piece():
    world = load_world()
    south = world[(world.continent == "South America") & (world.pop_est > 0)].reset_index(drop=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        create_voronoi_cartogram(south, weights="pop_est", projection="sphere", boundary="union", validate=False)
        twelve = world.sort_values("pop_est", ascending=False).iloc[:12].reset_index(drop=True)
        create_voronoi_cartogram(twelve, weights="pop_est", projection="sphere", boundary="bbox", validate=False)


def test_a_boundary_in_several_pieces_is_checked_like_the_union():
    import geopandas as gpd
    from shapely.geometry import MultiPolygon, box

    squares = gpd.GeoDataFrame({"w": [3.0, 1.0]}, geometry=[box(0, 0, 10, 10), box(30, 0, 40, 10)], crs="EPSG:4326")
    pieces = MultiPolygon([box(0, 0, 10, 10), box(30, 0, 40, 10)])
    with pytest.warns(RuntimeWarning, match="25% of the land must change hands"):
        create_voronoi_cartogram(squares, weights="w", projection="sphere", boundary=pieces, validate=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        create_voronoi_cartogram(
            squares, weights="w", projection="sphere", boundary=box(-10, -10, 50, 20), validate=False
        )


@pytest.mark.filterwarnings("ignore:About:RuntimeWarning")
def test_cell_areas_follow_the_weights_on_the_ellipsoid():
    from carto_flow.geo_utils.sphere import geodesic_area

    world = load_world()
    ten = world.sort_values("pop_est", ascending=False).iloc[:10].reset_index(drop=True)
    result = create_voronoi_cartogram(ten, weights="pop_est", projection="sphere", boundary="union", validate=False)
    cells = shapely.segmentize(np.asarray(result.cells, dtype=object), 0.1)
    areas = np.array([geodesic_area(list(shapely.get_parts(cell))).sum() for cell in cells])
    errors = 100.0 * np.abs(areas / areas.sum() / (ten.pop_est / ten.pop_est.sum()).to_numpy() - 1.0)
    assert errors.mean() < 0.15
    # the reported errors are those on the ellipsoid
    assert np.abs(result.area_errors).mean() == pytest.approx(errors.mean(), abs=0.03)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("stall", [None, 3])
def test_stall_iterations_is_passed_to_the_solve(monkeypatch, stall):
    from carto_flow.voronoi_cartogram import SphereBackend
    from carto_flow.voronoi_cartogram import sphere as module

    seen = []
    solve = module._solve_exact

    def record(*args):
        seen.append(args[-1])
        return solve(*args)

    monkeypatch.setattr(module, "_solve_exact", record)
    world = load_world()
    ten = world.sort_values("pop_est", ascending=False).iloc[:10].reset_index(drop=True)
    create_voronoi_cartogram(ten, weights="pop_est", backend=SphereBackend(stall_iterations=stall), validate=False)
    assert seen
    assert set(seen) == {stall}


@pytest.mark.parametrize("stall", [0, -1, 2.5])
def test_stall_iterations_must_be_a_positive_whole_number(stall):
    from carto_flow.voronoi_cartogram import SphereBackend

    with pytest.raises(ValueError, match="stall_iterations"):
        SphereBackend(stall_iterations=stall)


def _top(geometry, lon):
    """The northernmost latitude of *geometry* at the longitude *lon*."""
    return shapely.intersection(geometry, shapely.box(lon - 1e-6, -90, lon + 1e-6, 90)).bounds[3]


def _two_boxes():
    boxes = [shapely.box(-130, 30, -100, 49), shapely.box(-100, 30, -70, 49)]
    return gpd.GeoDataFrame({"v": [1.0, 1.0]}, geometry=boxes, crs=4326)


def test_a_long_edge_is_the_shortest_path_in_the_land_and_the_areas():
    result = create_voronoi_cartogram(_two_boxes(), weights="v", projection="sphere")
    land = shapely.union_all(np.asarray(result.cells, dtype=object))
    # the middle of the 30 degrees of the top edge at 49 degrees north passes north of the parallel
    assert _top(land, -115) == pytest.approx(49.98, abs=0.01)
    assert _top(result._source_gdf.geometry.iloc[0], -115) == pytest.approx(49.98, abs=0.01)
    share = geodesic_area(result.to_geodataframe())
    assert share[0] == pytest.approx(share[1], rel=1e-3)


def test_a_boundary_is_read_as_the_regions_are():
    regions = shapely.segmentize(_two_boxes().geometry.values, 1.0)
    result = create_voronoi_cartogram(
        _two_boxes().set_geometry(regions),
        projection="sphere",
        boundary=shapely.box(-130, 30, -70, 49),
    )
    assert _top(shapely.union_all(np.asarray(result.cells, dtype=object)), -100) == pytest.approx(53.0, abs=0.1)


def test_rows_without_long_edges_stay_as_given():
    from carto_flow.voronoi_cartogram.sphere import _as_read

    boxes = [shapely.box(-130, 30, -100, 49), shapely.box(0.1, 0.1, 0.7, 0.7)]
    gdf = gpd.GeoDataFrame(geometry=boxes, crs=4326)
    read = _as_read(gdf)
    assert shapely.get_num_coordinates(read.geometry.iloc[0]) > 5
    assert read.geometry.iloc[1].equals_exact(boxes[1], 0)
    assert _as_read(gdf.iloc[[1]]).geometry.iloc[0] is gdf.geometry.iloc[1]


def test_a_boundary_edge_without_a_shortest_path_is_an_error():
    with pytest.raises(ValueError, match=r"invalid boundary: .*more than 180 degrees"):
        create_voronoi_cartogram(_two_boxes(), projection="sphere", boundary=shapely.box(-180, -60, 180, 80))


def test_long_edges_of_input_from_0_to_360_are_the_shortest_paths():
    boxes = [shapely.box(330, 30, 360, 49), shapely.box(0, 30, 30, 49)]
    both = gpd.GeoDataFrame({"v": [1.0]}, geometry=[shapely.multipolygons(boxes)], crs=4326)
    result = create_voronoi_cartogram(both, projection="sphere", validate=False)
    cell = result.cells[0]
    assert cell.is_valid
    assert cell.bounds[0] >= -180 and cell.bounds[2] <= 180
    assert _top(cell, 15) == pytest.approx(49.98, abs=0.01)
