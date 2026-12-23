"""The rule for regions without area, for every combination of geometry and value.

A region of value zero ends as small as the method makes it (a point where possible). A polygon collapsed to a point is
valid input with the value zero; with another value, position-based methods use its position and area-based methods
raise. An empty geometry has no position and raises.
"""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from shapely.geometry import Point, Polygon, box

from carto_flow import compact_coverage
from carto_flow.compaction import points
from carto_flow.flow_cartogram import MorphOptions, create_flow_cartogram
from carto_flow.noncontiguous_cartogram import create_noncontiguous_cartogram
from carto_flow.proportional_cartogram import generate_dot_density, partition_geometries, shrink, split
from carto_flow.symbol_cartogram import create_symbol_cartogram
from carto_flow.voronoi_cartogram import ExactBackend, VoronoiOptions, create_voronoi_cartogram

POINT = Polygon([(1.5, 1.5)] * 4)


def grid(geometry=None, zero=False):
    """A 3 x 3 grid of squares of value 4; ``geometry`` and ``zero`` change the center region."""
    cells = [shapely.segmentize(box(i, j, i + 1, j + 1), 0.25) for j in range(3) for i in range(3)]
    gdf = gpd.GeoDataFrame({"v": np.full(9, 4.0), "f": np.full(9, 0.5)}, geometry=cells)
    if geometry is not None:
        gdf.loc[4, "geometry"] = geometry
    if zero:
        gdf.loc[4, ["v", "f"]] = 0.0
    return gdf


def flow(gdf):
    return (
        create_flow_cartogram(gdf, "v", options=MorphOptions(grid=64, show_progress=False)).to_geodataframe().geometry
    )


def noncontiguous(gdf):
    return create_noncontiguous_cartogram(gdf, "v").to_geodataframe().geometry


def partition(method):
    return lambda gdf: partition_geometries(gdf, "f", method=method)["geometry_f"]


def dots(gdf):
    return generate_dot_density(gdf, "f", n_dots=100)


def symbol(layout):
    return lambda gdf: (
        create_symbol_cartogram(gdf, layout=layout, size="v", show_progress=False).to_geodataframe().geometry
    )


AREA_BASED = {
    "flow": flow,
    "noncontiguous": noncontiguous,
    "split": partition("split"),
    "shrink": partition("shrink"),
    "dots": dots,
}
SYMBOLS = {name: symbol(name) for name in ("centroid", "packing", "tiles")}


def is_point(geometry):
    xmin, ymin, xmax, ymax = geometry.bounds
    return not geometry.is_empty and xmin == xmax and ymin == ymax


@pytest.mark.parametrize("name", [*AREA_BASED, *SYMBOLS])
@pytest.mark.parametrize("zero", [True, False])
def test_empty_geometry_raises(name, zero):
    with pytest.raises(ValueError, match="empty geometry"):
        {**AREA_BASED, **SYMBOLS}[name](grid(Polygon(), zero))


@pytest.mark.parametrize("name", ["noncontiguous", "split", "shrink", *SYMBOLS])
def test_zero_value_gives_a_point(name):
    for geometry in (None, POINT):
        out = {**AREA_BASED, **SYMBOLS}[name](grid(geometry, zero=True))
        assert is_point(out.iloc[4])


def test_flow_zero_value():
    assert flow(grid(zero=True)).iloc[4].area < 0.01  # as small as the flow makes it
    assert is_point(flow(grid(POINT, zero=True)).iloc[4])


def test_dots_zero_value():
    for geometry in (None, POINT):
        assert not (dots(grid(geometry, zero=True))["original_index"] == 4).any()


@pytest.mark.parametrize("name", AREA_BASED)
def test_point_with_a_value_raises_for_area_based_methods(name):
    with pytest.raises(ValueError, match="collapsed to a point"):
        AREA_BASED[name](grid(POINT))


@pytest.mark.parametrize("name", SYMBOLS)
def test_point_with_a_value_is_a_position_for_symbols(name):
    assert SYMBOLS[name](grid(POINT)).iloc[4].area > 0


@pytest.mark.parametrize("function", [split, shrink])
def test_split_and_shrink_functions(function):
    square = box(0, 0, 1, 1)
    parts = function(square, [0.5, 0, 0.5])
    assert is_point(parts[1]) and square.contains(Point(parts[1].exterior.coords[0]))
    assert all(is_point(part) for part in function(POINT, [0.5, 0.5]))
    with pytest.raises(ValueError, match="empty"):
        function(Polygon(), 0.5)


def voronoi(gdf, **kwargs):
    return create_voronoi_cartogram(gdf, weights="v", **kwargs)


@pytest.mark.filterwarnings("error:divide by zero", "error:invalid value")
@pytest.mark.parametrize("premorph", [False, True])
@pytest.mark.parametrize("geometry", [None, POINT])
def test_voronoi_zero_weight_gives_a_point(geometry, premorph):
    result = voronoi(grid(geometry, zero=True), premorph=premorph)
    assert is_point(result.cells[4])
    assert result.area_errors[4] == 0 and np.abs(result.area_errors).max() < 2
    assert result.degenerate_cells == [] and result.metrics["mean_area_error_pct"] < 1
    assert is_point(result.to_geodataframe().geometry.iloc[4])


def test_voronoi_zero_weight_keeps_its_place_in_topology_repair():
    options = VoronoiOptions(n_iter=30, record_history=True, record_cells=True)
    result = voronoi(grid(zero=True), options=options)
    report = result.repair_topology()
    assert is_point(report.cartogram.cells[4])
    assert all(4 not in pair for pair in report.before.violated_adjacency)
    result.plot()


def test_voronoi_point_with_a_weight_gets_a_cell():
    assert voronoi(grid(POINT)).cells[4].area > 0


@pytest.mark.filterwarnings("ignore")
def test_voronoi_backend_without_weights_takes_a_point():
    result = voronoi(grid(POINT, zero=True), backend=ExactBackend())
    assert len(result.cells) == 9


def test_voronoi_all_weights_zero_raises():
    gdf = grid()
    gdf["v"] = 0.0
    with pytest.raises(ValueError, match="at least one"):
        voronoi(gdf)


def squares(n=3):
    cells = [shapely.segmentize(box(i, j, i + 1, j + 1), 0.1) for j in range(n) for i in range(n)]
    return gpd.GeoDataFrame({"v": np.ones(n * n)}, geometry=cells)


@pytest.mark.parametrize("target_areas", [None, "v"])
def test_compaction_point_follows_the_deformation(target_areas):
    gdf = squares()
    # a point row on the corner of the map and one inside a square
    gdf = pd.concat(
        [gdf, gpd.GeoDataFrame({"v": [0.0, 0.0]}, geometry=[Polygon([(0, 0)] * 4), Polygon([(1.5, 1.5)] * 4)])],
        ignore_index=True,
    )
    out = compact_coverage(gdf, strength=0.8, coast_weight=0, target_areas=target_areas).geometries
    assert all(is_point(g) for g in out.geometry.iloc[9:])
    corner = np.array(out.geometry.iloc[9].exterior.coords[0])
    assert 0.05 < np.linalg.norm(corner) < 0.7  # the corner rounds inward
    assert shapely.distance(out.geometry.iloc[9].exterior.interpolate(0), out.geometry.iloc[0]) < 0.05
    assert out.geometry.iloc[4].contains(shapely.Point(out.geometry.iloc[10].exterior.coords[0]))


@pytest.mark.parametrize("z", [0, 4])
def test_compaction_zero_target_leaves_a_small_remainder(z):
    gdf = squares()
    gdf.loc[z, "v"] = 0.0
    out = compact_coverage(gdf, target_areas="v").geometries  # no warning: neither for the factor nor for the miss
    area = out.geometry.area.to_numpy()
    assert 0 < area[z] < 0.05
    np.testing.assert_allclose(np.delete(area, z), np.delete(area, z).mean(), rtol=0.01)
    assert out.geometry.is_valid.all()


def test_compaction_zero_target_drops_islands():
    gdf = squares(2)
    gdf.loc[0, "geometry"] = shapely.MultiPolygon([gdf.geometry[0], box(-1, 0, -0.95, 0.05)])
    gdf.loc[0, "v"] = 0.0
    out = compact_coverage(gdf, target_areas="v").geometries
    assert out.geometry[0].geom_type == "Polygon" and out.geometry[0].area < 0.05


def test_compaction_point_with_a_value_raises():
    gdf = squares()
    gdf.loc[0, "geometry"] = Polygon([(0, 0)] * 4)
    with pytest.raises(ValueError, match="cannot grow"):
        compact_coverage(gdf, target_areas="v")


def test_compaction_all_targets_zero_raises():
    gdf = squares()
    gdf["v"] = 0.0
    with pytest.raises(ValueError, match="at least one positive"):
        compact_coverage(gdf, target_areas="v")


def points_in(gdf, n=400, seed=0):
    x0, y0, x1, y1 = gdf.total_bounds
    xy = np.random.default_rng(seed).uniform((x0, y0), (x1, y1), (n, 2))
    pts = shapely.points(xy)
    i, region = shapely.STRtree(gdf.geometry.values).query(pts, predicate="within")
    return gpd.GeoDataFrame({"region": region}, geometry=pts[i]), region


def enclaves():
    """Two squares; the first surrounds two others (holes), as South Africa surrounds Lesotho."""
    inner = [box(2, 2, 4, 4), box(6, 5, 8, 8)]
    outer = box(0, 0, 10, 10).difference(shapely.union_all(inner))
    cells = [outer, *inner, box(10, 0, 20, 10)]
    return gpd.GeoDataFrame({"v": [4.0, 1.0, 1.0, 4.0]}, geometry=[shapely.segmentize(g, 0.5) for g in cells])


def island_map():
    gdf = squares()
    gdf.loc[0, "geometry"] = shapely.MultiPolygon([gdf.geometry[0], box(-1, 0, -0.9, 0.1)])
    return gdf


@pytest.mark.parametrize("options", [{}, {"strength": 0.8, "coast_weight": 0.0}])
@pytest.mark.parametrize("make", [squares, enclaves, island_map])
def test_compaction_landmarks_stay_in_their_region(make, options):
    gdf = make()
    marks, region = points_in(gdf, 600)
    result = compact_coverage(gdf, landmarks={"marks": marks}, **options)
    new = result.landmarks["marks"].geometry.values
    assert shapely.contains(result.geometries.geometry.values[region], new).all()
    assert list(result.landmarks["marks"].region) == list(region) and result.landmarks["marks"].index.equals(
        marks.index
    )
    assert marks.geometry.iloc[0] != new[0] or make is squares


def test_compaction_landmarks_in_an_unchanged_map_do_not_move():
    gdf = squares()
    marks, _ = points_in(gdf)
    result = compact_coverage(gdf, strength=0.001, landmarks={"marks": marks})
    assert shapely.distance(result.landmarks["marks"].geometry.values, marks.geometry.values).max() < 0.05


def test_compaction_island_landmark_moves_with_its_island():
    gdf = island_map()
    marks = gpd.GeoDataFrame(geometry=[shapely.Point(-0.975, 0.05)])
    result = compact_coverage(gdf, strength=0.8, coast_weight=0.0, landmarks={"marks": marks})
    island = min(result.geometries.geometry[0].geoms, key=lambda g: g.area)
    offset = np.array(result.landmarks["marks"].geometry[0].coords[0]) - np.array(island.bounds[:2])
    np.testing.assert_allclose(offset, (0.025, 0.05), atol=1e-6)


def test_compaction_landmarks_must_be_points():
    with pytest.raises(ValueError, match="must be points"):
        compact_coverage(squares(), landmarks={"marks": gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1)])})


def test_compaction_result():
    result = compact_coverage(squares())
    assert result.landmarks is None and np.abs(result.area_error_pct).max() < 1
    assert result.to_geodataframe().equals(result.geometries) and "FeatureCollection" in result.to_geojson()
    result.plot()


@pytest.mark.parametrize("make", [squares, enclaves, island_map])
def test_compaction_landmarks_go_through_the_disk_maps(make, monkeypatch):
    moved = []
    real = points.through_disk
    monkeypatch.setattr(points, "through_disk", lambda *args: moved.append(real(*args)) or moved[-1])
    gdf = make()
    compact_coverage(gdf, strength=0.8, coast_weight=0.0, landmarks={"marks": points_in(gdf)[0]})
    assert moved and all(m is not None for m in moved)


def on_sphere(value=0.0, *points):
    """Two boxes of values 1 and 2 and, per point of *points*, a region collapsed to it with *value*."""
    points = points or [(5, 20)]
    geometry = [box(0, 0, 10, 10), box(10, 0, 20, 10), *(Polygon([p] * 4) for p in points)]
    return gpd.GeoDataFrame({"v": [1.0, 2.0] + [value] * len(points)}, geometry=geometry, crs="EPSG:4326")


SPHERE = {"projection": "sphere"}
QUIET = MorphOptions(show_progress=False)


# a point outside the other regions, inside one, on a shared corner, at a pole and at longitude 180
@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("scaling", [None, "prescale", "flow"])
def test_sphere_flow_moves_a_point(scaling):
    gdf = on_sphere(0.0, (5, 20), (5, 5), (10, 0), (5, 90), (-180, -5))
    marks = gpd.GeoDataFrame(geometry=[Point(5, 20)], crs=gdf.crs)
    options = QUIET.copy_with(component_scaling=scaling)
    result = create_flow_cartogram(gdf, "v", options=options, landmarks={"marks": marks}, **SPHERE)
    out = result.to_geodataframe().geometry
    assert result.status == "converged" and all(is_point(g) and g.geom_type == "Polygon" for g in out[2:])
    assert all(-180 <= g.bounds[0] <= 180 for g in out[2:])
    assert shapely.distance(out[2], Point(5, 20)) < 1  # moved by the flow, not far


def test_sphere_flow_point_of_several_parts():
    gdf = on_sphere()
    gdf.loc[2, "geometry"] = shapely.MultiPolygon([gdf.geometry[2]] * 2)
    assert is_point(create_flow_cartogram(gdf, "v", options=QUIET, **SPHERE).to_geodataframe().geometry[2])


def test_sphere_flow_point_with_a_value_raises():
    with pytest.raises(ValueError, match="collapsed to a point has a value other than zero"):
        create_flow_cartogram(on_sphere(1.0), "v", **SPHERE)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("premorph", [False, True])
def test_sphere_voronoi_zero_weight_gives_a_point(premorph):
    gdf = on_sphere(0.0, (5, 20), (5, 5))
    marks = gpd.GeoDataFrame(geometry=[Point(5, 20), Point(5, 4)], crs=gdf.crs)
    result = voronoi(gdf, premorph=premorph, landmarks={"marks": marks}, **SPHERE)
    assert all(is_point(cell) for cell in result.cells[2:]) and result.degenerate_cells == []
    assert result.metrics["converged"] and np.abs(result.area_errors).max() < 1
    # the landmark at the collapsed region goes to its cell
    assert shapely.distance(result.landmarks["marks"].geometry.iloc[0], result.cells[2]) < 1e-6
    result.plot()


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("premorph", [False, True])
def test_sphere_voronoi_point_with_a_weight_gets_a_cell(premorph):
    marks = gpd.GeoDataFrame(geometry=[Point(5, 5), Point(3, 30)], crs="EPSG:4326")
    result = voronoi(on_sphere(1.0), premorph=premorph, landmarks={"marks": marks}, **SPHERE)
    assert result.cells[2].area > 0 and np.abs(result.area_errors).max() < 1
