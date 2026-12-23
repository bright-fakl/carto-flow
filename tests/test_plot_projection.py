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

from carto_flow import compact_coverage, create_symbol_cartogram, orthographic
from carto_flow.data import load_world
from carto_flow.flow_cartogram import MorphOptions, create_flow_cartogram
from carto_flow.flow_cartogram.animation import animate_geometry_keyframes, animate_morph_history, morph_timeline
from carto_flow.flow_cartogram.visualization import plot_comparison
from carto_flow.geo_utils import equal_area_crs
from carto_flow.geo_utils.plane import RADIUS
from carto_flow.geo_utils.view import PLANE, frame_geometries, view_geometries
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
    computed = np.asarray(flow._computed_geometry(), dtype=object)
    source, view = flow._view_coordinates("auto")
    drawn = frame_geometries(computed, source, view)
    # only the regions across longitude 180 are changed
    same = shapely.get_num_coordinates(drawn) == shapely.get_num_coordinates(computed)
    assert same.sum() > 170
    minx, _, maxx, _ = shapely.total_bounds(drawn)
    assert -1.73e7 < minx < maxx < 1.73e7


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


def test_animations_of_reprojected_results():
    gdf = _blocks()
    flow = create_flow_cartogram(gdf, "v", options=MorphOptions(grid=64, show_progress=False, snapshot_every=5))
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


def _geographic(geometries):
    return gpd.GeoDataFrame(geometry=list(geometries), crs="EPSG:4326")


def _area_on_the_earth(geometry):
    oriented = shapely.geometry.polygon.orient if geometry.geom_type == "Polygon" else (lambda g: g)
    return abs(pyproj.Geod(ellps="WGS84").geometry_area_perimeter(shapely.segmentize(oriented(geometry), 0.1))[0])


#: A view whose center is opposite the point (-60, -10).
_FAR = "+lat_0=10 +lon_0=120"


@pytest.mark.parametrize("name", ["laea", "aeqd"])
@pytest.mark.parametrize(
    "geometry",
    [
        box(-70, -20, -50, 0),
        Polygon(box(-70, -20, -50, 0).exterior, [box(-55, -8, -52, -5).exterior]),  # a hole beside the point
        Polygon(box(-80, -30, -40, 10).exterior, [box(-65, -15, -55, -5).exterior]),  # a hole around it
    ],
    ids=["region", "hole beside", "hole around"],
)
def test_a_region_around_the_antipode_is_the_edge_of_the_disk(name, geometry):
    view = pyproj.CRS(f"+proj={name} {_FAR} +ellps=WGS84")
    (drawn,) = view_geometries([geometry], pyproj.CRS(4326), view)
    assert drawn.is_valid
    center = Point(0, 0)
    assert not drawn.contains(center)
    # the disk, up to the region
    radius = np.hypot(*shapely.get_coordinates(drawn).T).max()
    assert radius > 1.2e7
    assert drawn.area < 0.2 * np.pi * radius**2
    if name == "laea":  # equal area
        assert drawn.area == pytest.approx(_area_on_the_earth(geometry), rel=0.01)


def test_the_antipode_on_the_split_at_longitude_180():
    geometry = shapely.MultiPolygon([box(170, -10, 180, 10), box(-180, -10, -170, 10)])
    (drawn,) = view_geometries([geometry], pyproj.CRS(4326), pyproj.CRS("+proj=laea +ellps=WGS84"))
    assert drawn.is_valid
    assert drawn.area == pytest.approx(_area_on_the_earth(geometry), rel=0.01)


def test_a_polar_region_around_the_antipode():
    geometry = box(-180, -90, 180, -70)
    (drawn,) = view_geometries([geometry], pyproj.CRS(4326), pyproj.CRS("+proj=laea +lat_0=80 +ellps=WGS84"))
    assert drawn.is_valid
    assert drawn.area == pytest.approx(_area_on_the_earth(geometry), rel=0.01)


def test_frames_of_projected_results_are_unchanged():
    geometries = np.array([box(0, 0, 1e5, 1e5)], dtype=object)
    crs = pyproj.CRS(3857)
    assert frame_geometries(geometries, crs, crs)[0] is geometries[0]


def _plane_box(west, east):
    """A rectangle in the plane of the sphere between two longitudes, which may be beyond 180."""
    meters = np.radians(1.0) * RADIUS
    return box(west * meters, 0, east * meters, 1e6)


def test_frames_from_the_plane_are_cut_at_the_edge_of_the_view():
    geometries = np.array([_plane_box(0, 10), _plane_box(175, 185), _plane_box(400, 410)], dtype=object)
    inside, across, wound = frame_geometries(geometries, PLANE, pyproj.CRS(8857))
    assert shapely.get_num_coordinates(inside) == 5  # vertex by vertex
    assert len(across.geoms) == 2
    assert across.bounds[0] < -1.6e7 < 1.6e7 < across.bounds[2] < 1.73e7
    assert 0 < wound.bounds[0] < wound.bounds[2] < 6e6  # 40 to 50 degrees east
    (rotated,) = frame_geometries(geometries[1:2], PLANE, pyproj.CRS("+proj=eqearth +lon_0=150"))
    assert rotated.geom_type == "Polygon"
    assert _longest_edge(rotated) < 2e5


def test_a_frame_behind_the_horizon_is_empty():
    geometries = np.array([_plane_box(170, 190)], dtype=object)
    (drawn,) = frame_geometries(geometries, PLANE, orthographic((0, 0)))
    assert drawn.is_empty


def _paths(animation, frame):
    animation._func(frame)
    return [path for collection in animation._fig.axes[0].collections for path in collection.get_paths()]


def _widest_step(paths):
    """The longest step along a ring in x."""
    return max(np.abs(np.diff(ring[:, 0])).max() for path in paths for ring in path.to_polygons(closed_only=False))


@pytest.mark.parametrize("precompute", [True, False])
@pytest.mark.parametrize("color", [None, "v"])
def test_keyframes_are_interpolated_before_they_are_cut(precompute, color):
    first = _geographic([box(-60, 0, -50, 10)]).assign(v=1.0)
    second = _geographic([box(-20, 0, -10, 10)]).assign(v=2.0)
    animation = animate_geometry_keyframes(
        [first, second],
        duration=1.0,
        fps=5,
        facecolor=color,
        precompute=precompute,
        projection="+proj=eqearth +lon_0=150",
    )
    animation._init_draw()
    for frame in range(5):  # the edge of the view is at 30 degrees west
        assert _widest_step(_paths(animation, frame)) < 2e5


def test_keyframes_across_longitude_180_take_the_short_way():
    keyframes = [_geographic([box(171, 0, 177, 10)]), _geographic([box(-177, 0, -171, 10)])]
    animation = animate_geometry_keyframes(keyframes, duration=1.0, fps=5, projection="EPSG:4326")
    animation._init_draw()
    paths = _paths(animation, 2)  # halfway: 177 east to 177 west
    xs = np.concatenate([path.vertices[:, 0] for path in paths])
    assert np.abs(xs).min() > 176
    assert _widest_step(paths) < 4


@pytest.mark.parametrize("precompute", [True, False])
def test_vertices_behind_the_horizon_are_cut_from_each_frame(precompute):
    # the second square is always behind the horizon, the first moves over it
    first = _geographic([box(60, -5, 70, 5), box(170, -5, 175, 5)])
    second = _geographic([box(100, -5, 110, 5), box(175, -5, 180, 5)])
    view = orthographic((0, 0))
    animation = animate_geometry_keyframes(
        [first, second],
        duration=1.0,
        fps=5,
        facecolor=[np.array([1.0, 3.0])] * 2,
        precompute=precompute,
        projection=view,
    )
    animation._init_draw()
    (path,) = [p for p in _paths(animation, 2) if len(p.vertices)]
    (expected,) = view_geometries([box(80, -5, 90, 5)], pyproj.CRS(4326), view)
    assert shapely.Polygon(path.vertices).area == pytest.approx(expected.area, rel=1e-6)
    (collection,) = animation._fig.axes[0].collections
    np.testing.assert_allclose(np.unique(collection.get_array()).min(), 1.0)
    assert _paths(animation, 4) is not None  # wholly behind the horizon


def test_voronoi_animation_with_an_orthographic_projection():
    gdf = _blocks()
    result = create_voronoi_cartogram(gdf, weights="v", options=VoronoiOptions(n_iter=5, record_history=True))
    animation = animate_voronoi_history(result, projection=orthographic((95, 45)))  # part of the blocks is hidden
    animation._init_draw()
    assert np.isfinite(_paths(animation, 0)[0].vertices).all()
    assert np.isfinite(animation._fig.axes[0].get_xlim()).all()
