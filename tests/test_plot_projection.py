"""The ``projection=`` argument of the plot functions and animations."""

import matplotlib

matplotlib.use("Agg")

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pyproj
import pytest
import shapely
from shapely.geometry import LineString, Point, Polygon, box

from carto_flow import compact_coverage, create_symbol_cartogram
from carto_flow.data import load_world
from carto_flow.flow_cartogram import MorphOptions, create_flow_cartogram
from carto_flow.flow_cartogram.animation import animate_geometry_keyframes, animate_morph_history, morph_timeline
from carto_flow.flow_cartogram.visualization import plot_comparison
from carto_flow.geo_utils import equal_area_crs
from carto_flow.geo_utils.view import view_geometries
from carto_flow.noncontiguous_cartogram import create_noncontiguous_cartogram
from carto_flow.proportional_cartogram import (
    partition_geometries,
    plot_dot_density,
    plot_partitions,
)
from carto_flow.voronoi_cartogram import VoronoiOptions, create_voronoi_cartogram
from carto_flow.voronoi_cartogram.animation import animate_voronoi_history

pytestmark = pytest.mark.filterwarnings("ignore")

OPTIONS = MorphOptions(grid=64, show_progress=False)


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def _blocks():
    geometries = [box(x, y, x + 5, y + 5) for y in (40, 45) for x in (0, 5, 10)]
    return gpd.GeoDataFrame({"v": [1.0, 2.0, 3.0, 1.0, 2.0, 1.0]}, geometry=geometries, crs="EPSG:4326")


def _plots(gdf, **kwargs):
    """Every plot function, with its result."""
    flow = create_flow_cartogram(gdf, "v", options=OPTIONS)
    noncontiguous = create_noncontiguous_cartogram(gdf, "v")
    voronoi = create_voronoi_cartogram(gdf, weights="v")
    parts = partition_geometries(gdf.assign(s=0.5), "s")
    return {
        "flow": (flow.projection, flow.plot(**kwargs)),
        "flow comparison": (flow.projection, plot_comparison(gdf, flow, **kwargs)),
        "noncontiguous": (noncontiguous.projection, noncontiguous.plot(**kwargs)),
        "voronoi": (voronoi.projection, voronoi.plot(labels=True, label_location="generator", **kwargs)),
        "partitions": (parts.attrs["projection"], plot_partitions(parts, **kwargs)),
        "dots": (parts.attrs["projection"], plot_dot_density(gdf, columns="v", n_dots=20, **kwargs)),
    }


def _axes(plot):
    return getattr(plot, "ax_right", getattr(plot, "ax", None))


def test_default_is_the_projection_of_the_computation():
    gdf = _blocks()
    for name, (used, plot) in _plots(gdf).items():
        assert plot.projection == used, name
        assert np.abs(_axes(plot).get_xlim()).max() > 10_000, name  # meters, not degrees


@pytest.mark.parametrize("projection", [None, "EPSG:4326"])
def test_other_coordinates(projection):
    for name, (_, plot) in _plots(_blocks(), projection=projection).items():
        assert plot.projection.to_epsg() == 4326, name
        assert np.abs(_axes(plot).get_xlim()).max() < 30, name


def test_compaction():
    gdf = _blocks()
    result = compact_coverage(gdf, 0.3)
    assert np.abs(result.plot().get_xlim()).max() > 10_000
    plt.close("all")
    assert np.abs(result.plot(projection=None).get_xlim()).max() < 30


def test_sphere_results_are_drawn_in_equal_earth():
    world = load_world()
    flow = create_flow_cartogram(world, "pop_est", options=OPTIONS)
    plot = flow.plot()
    assert plot.projection.to_epsg() == 8857
    x0, x1 = plot.ax.get_xlim()
    assert -2.0e7 < x0 < -1.5e7
    assert 1.5e7 < x1 < 2.0e7
    assert world.pipe(lambda w: create_noncontiguous_cartogram(w, "pop_est").plot()).projection.to_epsg() == 8857
    view = flow._view_geometries(flow._computed_geometry(), "auto")
    exact = gpd.GeoSeries(flow.get_geometry(), crs=world.crs).to_crs(8857)
    np.testing.assert_allclose(sum(g.area for g in view), exact.to_crs(equal_area_crs()).area.sum(), rtol=0.02)


def test_data_without_a_crs_is_drawn_as_it_is():
    gdf = _blocks().set_crs(None, allow_override=True)
    flow = create_flow_cartogram(gdf, "v", options=OPTIONS)
    assert flow.plot().projection is None


def _draw(animation):
    animation._func(0)
    animation._func(5)
    return animation._fig.axes[0].get_xlim()


def test_animations():
    gdf = _blocks()
    options = MorphOptions(grid=64, show_progress=False, snapshot_every=5)
    flow = create_flow_cartogram(gdf, "v", options=options)
    voronoi = create_voronoi_cartogram(gdf, weights="v", options=VoronoiOptions(n_iter=10, record_history=True))
    for animate in (
        lambda **k: animate_morph_history(flow, **k),
        lambda **k: animate_geometry_keyframes([gdf, flow], **k),
        lambda **k: animate_voronoi_history(voronoi, **k),
    ):
        assert np.abs(_draw(animate())).max() > 10_000
        assert np.abs(_draw(animate(projection=None))).max() < 30


def test_animation_of_the_sphere_keeps_the_structure():
    flow = create_flow_cartogram(
        load_world(), "pop_est", options=MorphOptions(grid=64, show_progress=False, snapshot_every=20)
    )
    keyframes, times = morph_timeline(flow)
    animation = animate_geometry_keyframes(keyframes[:3], keyframe_times=times[:3], duration=1.0)
    assert np.abs(_draw(animation)).max() > 1.5e7
    computed = flow._computed_geometry()
    assert [
        len(g.__geo_interface__["coordinates"]) for g in flow._view_geometries(computed, "auto", keep_vertices=True)
    ] == [len(g.__geo_interface__["coordinates"]) for g in computed]


@pytest.fixture(scope="module")
def pole_result():
    """A sphere flow of the world in which regions have moved across the poles, with landmarks."""
    marks = gpd.GeoDataFrame(geometry=[Point(0, -89), Point(20, 89), Point(179.5, 5)], crs="EPSG:4326")
    options = MorphOptions(grid=64, show_progress=False, snapshot_every=20)
    return create_flow_cartogram(load_world(), "pop_est", landmarks={"marks": marks}, options=options)


@pytest.mark.parametrize("projection", ["auto", None, "+proj=ortho +lat_0=-60", "+proj=laea +lat_0=90"])
def test_plot_of_regions_across_the_poles(pole_result, projection):
    plot = pole_result.plot(projection=projection)
    assert np.isfinite(plot.ax.get_xlim()).all()
    if projection == "auto":
        # split at longitude 180: nothing is drawn outside the outline of Equal Earth
        drawn = pole_result._view_geometries(pole_result._computed_geometry(), projection)
        minx, miny, maxx, maxy = shapely.total_bounds(drawn)
        assert -1.73e7 < minx < maxx < 1.73e7
        assert -8.5e6 < miny < maxy < 8.5e6
    assert len(pole_result.get_landmarks()["marks"].geometry.values) == 3


@pytest.mark.parametrize("projection", ["auto", None, "+proj=laea +lat_0=90"])
def test_animations_of_regions_across_the_poles(pole_result, projection):
    keyframes, times = morph_timeline(pole_result)
    for animation in (
        animate_morph_history(pole_result, projection=projection),
        animate_geometry_keyframes(keyframes[:3], keyframe_times=times[:3], duration=1.0, projection=projection),
    ):
        assert np.isfinite(_draw(animation)).all()


def test_animations_of_reprojected_results_keep_the_vertices():
    gdf = _blocks()
    flow = create_flow_cartogram(gdf, "v", options=MorphOptions(grid=64, show_progress=False, snapshot_every=5))
    computed = flow._computed_geometry()
    drawn = flow._view_geometries(computed, None, keep_vertices=True)
    assert [shapely.get_num_coordinates(g) for g in drawn] == [shapely.get_num_coordinates(g) for g in computed]
    assert np.isfinite(_draw(animate_morph_history(flow, projection=None, interpolation="linear"))).all()


def _longest_edge(geometry):
    """The longest step between two vertices, in the units of the geometry."""
    lines = shapely.get_parts(shapely.boundary(geometry) if shapely.get_dimensions(geometry) == 2 else geometry)
    return max(np.hypot(*np.diff(shapely.get_coordinates(line), axis=0).T).max() for line in lines)


@pytest.mark.parametrize("source", ["EPSG:4326", "EPSG:8857"])
@pytest.mark.parametrize("name", ["eqearth", "robin", "merc", "lcc +lat_1=20 +lat_2=60"])
def test_a_polygon_across_the_edge_of_the_view_is_cut(source, name):
    view = pyproj.CRS(f"+proj={name} +lon_0=150")
    # the edge of the view is at 30 degrees west; a hole lies across it too
    polygon = Polygon(box(-40, 30, -20, 50).exterior, [box(-35, 35, -25, 45).exterior])
    geometry = gpd.GeoSeries([polygon], crs="EPSG:4326").to_crs(source).iloc[0]
    (drawn,) = view_geometries([geometry], pyproj.CRS(source), view)
    assert len(drawn.geoms) == 2
    assert drawn.is_valid
    assert _longest_edge(drawn) < 2e5  # half a degree, not the width of the map
    whole = view_geometries([geometry], pyproj.CRS(source), pyproj.CRS(f"+proj={name} +lon_0=-30"))[0]
    assert drawn.area == pytest.approx(whole.area, rel=1e-3)


def test_lines_and_collapsed_polygons_at_the_edge_of_the_view():
    view = pyproj.CRS("+proj=eqearth +lon_0=150")
    line = LineString([(-40, 30), (-20, 50)])
    point = Polygon([(-30, 40)] * 4)
    drawn = view_geometries([line, point, None], pyproj.CRS(4326), view)
    assert len(drawn[0].geoms) == 2
    assert _longest_edge(drawn[0]) < 2e5
    assert drawn[1].geom_type == "Polygon"
    assert drawn[1].area == 0
    assert drawn[2] is None


@pytest.mark.parametrize(
    "view", ["+proj=eqearth", "+proj=ortho +lat_0=30 +lon_0=-30", "+proj=laea +lat_0=30 +lon_0=150"]
)
def test_views_without_a_cut(view):
    (drawn,) = view_geometries([box(-40, 30, -20, 50)], pyproj.CRS(4326), pyproj.CRS(view))
    assert drawn.geom_type == "Polygon"


def test_no_cut_without_added_vertices():
    geometry = box(-40, 30, -20, 50)
    view = pyproj.CRS("+proj=eqearth +lon_0=150")
    (drawn,) = view_geometries([geometry], pyproj.CRS(4326), view, densify=False)
    assert shapely.get_num_coordinates(drawn) == shapely.get_num_coordinates(geometry)


@pytest.mark.parametrize("lon_0", [150, -90])
def test_symbols_of_a_sphere_result_are_cut_at_the_edge_of_the_view(lon_0):
    edge = lon_0 - 180 if lon_0 > 0 else lon_0 + 180
    geometries = [box(edge + x, y, edge + x + 4, y + 4) for y in (0, 5) for x in (-7, -2, 3)]
    gdf = gpd.GeoDataFrame({"v": np.ones(6)}, geometry=geometries, crs="EPSG:4326")
    result = create_symbol_cartogram(gdf, "v", layout="centroid", projection="sphere")
    ax = result.plot(projection=f"+proj=eqearth +lon_0={lon_0}").ax
    vertices = [path for collection in ax.collections for path in collection.get_paths()]
    assert vertices
    for path in vertices:
        for ring in path.to_polygons():
            assert np.ptp(ring[:, 0]) < 2e6  # a symbol is a few degrees wide, the map 34e6 m
