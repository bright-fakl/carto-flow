"""The ``projection=`` argument of the cartogram functions."""

import warnings

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pytest
import shapely
from shapely.geometry import Point, Polygon, box

from carto_flow import compact_coverage
from carto_flow.data import load_world
from carto_flow.flow_cartogram import Cartogram, CartogramWorkflow, MorphOptions, create_flow_cartogram
from carto_flow.flow_cartogram.comparison import compare_results
from carto_flow.geo_utils import equal_area_crs, geodesic_area, to_lonlat
from carto_flow.geo_utils.plane import RADIUS
from carto_flow.geo_utils.projection import resolve_projection
from carto_flow.geo_utils.validity import check_input
from carto_flow.noncontiguous_cartogram import create_noncontiguous_cartogram
from carto_flow.proportional_cartogram import generate_dot_density, partition_geometries
from carto_flow.symbol_cartogram import SymbolCartogram, create_symbol_cartogram
from carto_flow.voronoi_cartogram import SphereBackend, VoronoiOptions, create_voronoi_cartogram

pytestmark = pytest.mark.filterwarnings("ignore:Polygon overlaps a neighbor")

FAST = {"grid": 64, "show_progress": False}


def _blocks(crs="EPSG:4326"):
    """Two rows of squares near 45 degrees north."""
    geometries = [box(x, y, x + 5, y + 5) for y in (40, 45) for x in (0, 5, 10)]
    frame = gpd.GeoDataFrame({"v": [1.0, 2.0, 3.0, 1.0, 2.0, 1.0]}, geometry=geometries, crs="EPSG:4326")
    return frame.to_crs(crs)


def _wide():
    """Regions that no cap of radius 80 degrees holds."""
    geometries = [box(x, -20, x + 40, 20) for x in (-170, -50, 70)]
    return gpd.GeoDataFrame({"v": [1.0, 2.0, 1.0]}, geometry=geometries, crs="EPSG:4326")


def test_auto_keeps_equal_area_data_and_data_without_a_crs():
    equal_area = _blocks(equal_area_crs())
    assert resolve_projection(equal_area).crs == equal_area.crs
    assert not resolve_projection(equal_area).reprojected
    plain = _blocks().set_crs(None, allow_override=True)
    assert resolve_projection(plain).used is None


@pytest.mark.parametrize("crs", ["EPSG:4326", "EPSG:3857"])
def test_auto_projects_around_the_data(crs):
    resolution = resolve_projection(_blocks(crs))
    assert not resolution.sphere
    assert resolution.reprojected
    assert "laea" in resolution.crs.to_proj4()


def test_auto_uses_the_sphere_for_wide_data():
    assert resolve_projection(_wide()).sphere


@pytest.mark.parametrize("projection", ["auto", "sphere"])
def test_an_unsupported_argument_raises_for_wide_data(projection):
    with pytest.raises(ValueError, match="does not support landmarks"):
        resolve_projection(_wide(), projection, unsupported=["landmarks"], method="the flow cartogram")


def test_auto_falls_back_for_a_method_without_a_sphere():
    with pytest.warns(UserWarning, match="no method for the sphere"):
        resolution = resolve_projection(_wide(), has_sphere=False)
    assert resolution.crs.to_epsg() == 8857


def test_auto_warns_about_a_choice_that_changes_the_coordinates():
    with pytest.warns(UserWarning, match="computing in a Lambert azimuthal"):
        resolve_projection(_blocks())
    with pytest.warns(UserWarning, match="computing on the sphere"):
        resolve_projection(_wide())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        resolve_projection(_blocks().to_crs("ESRI:54034"))
        resolve_projection(_blocks(), None)
        resolve_projection(_blocks(), "ESRI:54034")


def test_a_crs_has_to_be_equal_area():
    with pytest.raises(ValueError, match="not equal-area"):
        resolve_projection(_blocks(), "EPSG:3857")
    assert resolve_projection(_blocks(), equal_area_crs()).reprojected
    assert not resolve_projection(_blocks(), None).reprojected


def _results(gdf, **kwargs):
    """The exported geometry of every cartogram type."""
    options = MorphOptions(**FAST)
    return {
        "flow": create_flow_cartogram(gdf, "v", options=options, **kwargs).to_geodataframe(),
        "noncontiguous": create_noncontiguous_cartogram(gdf, "v", **kwargs).to_geodataframe(),
        "partition": partition_geometries(gdf.assign(s=0.5), "s", **kwargs),
        "dots": generate_dot_density(gdf, "v", n_dots=20, seed=0, **kwargs),
        "voronoi": create_voronoi_cartogram(gdf, weights="v", **kwargs).to_geodataframe(),
        "compaction": compact_coverage(gdf, 0.3, **kwargs).to_geodataframe(),
    }


@pytest.mark.parametrize("crs", ["EPSG:4326", "EPSG:3857"])
def test_results_are_in_the_coordinate_system_of_the_input(crs):
    gdf = _blocks(crs)
    gdf = gdf.set_geometry(gdf.segmentize(0.5 if gdf.crs.is_geographic else 50_000))
    for name, out in _results(gdf).items():
        assert out.crs == gdf.crs, name
        span = np.ptp(gdf.total_bounds.reshape(2, 2), axis=0).max()
        np.testing.assert_allclose(out.total_bounds, gdf.total_bounds, atol=0.3 * span, err_msg=name)


def test_areas_are_those_on_the_earth():
    gdf = _blocks()
    out = create_noncontiguous_cartogram(gdf, "v")
    np.testing.assert_allclose(out.area_error_pct, 0, atol=0.5)
    compacted = compact_coverage(gdf, 0.3)
    np.testing.assert_allclose(compacted.area_error_pct, 0, atol=1.5)
    np.testing.assert_allclose(geodesic_area(compacted.geometries), geodesic_area(gdf), rtol=2e-2)


def test_voronoi_arguments():
    gdf = _blocks()
    with pytest.raises(ValueError, match="sets up the method for the sphere"):
        create_voronoi_cartogram(gdf, backend=SphereBackend())
    marks = gpd.GeoDataFrame(geometry=[Point(7, 44)], crs=gdf.crs)
    result = create_voronoi_cartogram(gdf, landmarks={"marks": marks})
    assert result.landmarks["marks"].crs == gdf.crs
    assert shapely.distance(result.landmarks["marks"].geometry.iloc[0], marks.geometry.iloc[0]) < 5
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with pytest.raises(ValueError, match="does not support group_by"):
            create_voronoi_cartogram(_wide().assign(g=["a", "a", "b"]), group_by="g", options=VoronoiOptions(n_iter=3))


def test_flow_landmarks_and_coords_stay_in_the_input_system(tmp_path):
    gdf = _blocks()
    gdf = gdf.set_geometry(gdf.segmentize(0.5))
    marks = gpd.GeoDataFrame(geometry=[Point(7, 44)], crs=gdf.crs)
    coords = np.array([[2.0, 42.0], [12.0, 48.0]])
    result = create_flow_cartogram(
        gdf, "v", landmarks={"marks": marks}, displacement_coords=coords, options=MorphOptions(**FAST)
    )
    assert shapely.distance(result.get_landmarks()["marks"].geometry.values[0], marks.geometry.iloc[0]) < 5
    assert np.abs(result.get_coords() - coords).max() < 5
    assert shapely.bounds(result.get_geometry()).max() < 60
    result.save(tmp_path / "c.json")
    loaded = Cartogram.load(tmp_path / "c.json")
    assert loaded.projection == result.projection
    np.testing.assert_allclose(loaded.to_geodataframe().total_bounds, result.to_geodataframe().total_bounds, atol=1e-6)


def test_world_flow_uses_the_sphere():
    world = load_world()
    result = create_flow_cartogram(world, "pop_est", options=MorphOptions(grid=64, show_progress=False))
    assert result.projection == "sphere"
    assert result.to_geodataframe().crs == world.crs


@pytest.mark.parametrize("continent", ["Africa", "South America", "Europe"])
def test_projected_neighbors_still_share_their_borders(continent):
    gdf = load_world().query("continent == @continent")
    resolution = resolve_projection(gdf)
    with warnings.catch_warnings(record=True) as before:
        warnings.simplefilter("always")
        check_input(gdf, "pop_est", coverage=True, zero="ok")
    with warnings.catch_warnings(record=True) as after:
        warnings.simplefilter("always")
        check_input(resolution.forward(gdf), "pop_est", coverage=True, zero="ok")
    mismatches = [[str(w.message) for w in caught if "does not match" in str(w.message)] for caught in (before, after)]
    assert mismatches[1] == mismatches[0]


@pytest.mark.parametrize("densify", [None, 25_000])
def test_holes_of_converted_polygons_wind_against_the_outer_ring(densify):
    ring = Polygon(box(0, 0, 1e6, 1e6).exterior, [box(2e5, 2e5, 8e5, 8e5).exterior])
    converted = to_lonlat(gpd.GeoSeries([ring], crs=equal_area_crs()), densify=densify).iloc[0]
    polygon = shapely.get_parts(converted)[0]
    assert polygon.exterior.is_ccw
    assert not polygon.interiors[0].is_ccw


def _wide_marks():
    """Landmarks and displacement coordinates for the regions of :func:`_wide`."""
    marks = gpd.GeoDataFrame(geometry=[Point(-150, 5)], crs="EPSG:4326")
    return marks, np.array([[-150.0, 5.0], [90.0, -5.0]])


@pytest.mark.parametrize("crs", ["EPSG:4326", "EPSG:8857"])
def test_auto_uses_the_sphere_with_landmarks_coords_and_prescale(crs):
    gdf = _wide()
    gdf = gdf.set_geometry(gdf.segmentize(2.0))
    marks, coords = _wide_marks()
    if crs != "EPSG:4326":
        # a world map that is equal-area is computed as given, so the sphere is asked for
        gdf, marks = gdf.to_crs(crs), marks.to_crs(crs)
        coords = shapely.get_coordinates(gpd.points_from_xy(*coords.T, crs="EPSG:4326").to_crs(crs))
    options = MorphOptions(component_scaling="prescale", prescale_coords=True, **FAST)
    projection = "auto" if crs == "EPSG:4326" else "sphere"
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.filterwarnings("ignore", message=".*(segment|stalled|cells|projection=).*")
        result = create_flow_cartogram(
            gdf, "v", landmarks={"marks": marks}, displacement_coords=coords, options=options, projection=projection
        )
    assert result.projection == "sphere"
    assert result.to_geodataframe().crs == gdf.crs
    # landmarks and coordinates are in the system of the input, near where they started
    span = np.ptp(gdf.total_bounds.reshape(2, 2), axis=0).max()
    out = result.get_landmarks()["marks"].geometry.values
    assert shapely.distance(out[0], marks.geometry.iloc[0]) < 0.2 * span
    assert np.abs(result.get_coords() - coords).max() < 0.2 * span
    assert shapely.distance(shapely.points(result.get_coords()[0]), out[0]) < 1e-3 * span


@pytest.mark.parametrize(
    ("options", "cause"),
    [
        ({"grid": 65}, "odd number of cells"),
        ({"grid": 64, "grid_square": True}, "grid margin or squareness"),
        ({"grid": 64, "landmark_probes": 10}, "landmark_probes"),
    ],
)
def test_flow_options_that_the_sphere_lacks(options, cause):
    options = MorphOptions(show_progress=False, **options)
    for projection in ("auto", "sphere"):
        with pytest.raises(ValueError, match=cause):
            create_flow_cartogram(_wide(), "v", options=options, projection=projection)


def test_a_workflow_on_the_sphere_rejects_later_options_that_it_lacks():
    workflow = CartogramWorkflow(_wide(), "v", options=MorphOptions(**FAST))
    with pytest.raises(ValueError, match="computes on the sphere, which does not support: Dx/Dy"):
        workflow.morph(Dx=2.0)
    with pytest.raises(ValueError, match="computes on the sphere, which does not support a ladder"):
        workflow.morph_multiresolution()


@pytest.mark.parametrize("make", [_blocks, _wide])
def test_compare_results_measures_in_the_coordinates_of_the_computation(make):
    gdf = make()
    gdf = gdf.set_geometry(gdf.segmentize(2.0))
    result = create_flow_cartogram(gdf, "v", options=MorphOptions(**FAST))
    from_frame = compare_results(gdf, result)
    from_cartogram = compare_results(
        CartogramWorkflow(gdf, "v", options=MorphOptions(**FAST)).original,
        result,
    )
    np.testing.assert_allclose(from_frame.area_changes, from_cartogram.area_changes, rtol=1e-2)
    np.testing.assert_allclose(from_frame.centroid_shifts, from_cartogram.centroid_shifts, atol=1e-3 * RADIUS)


def test_world_data_can_be_computed_in_an_equal_area_projection():
    # regions split at longitude 180, and tiny parts
    world = load_world()
    result = create_flow_cartogram(world, "pop_est", options=MorphOptions(Dx=1.5, **FAST), projection="EPSG:8857")
    assert result.projection.to_epsg() == 8857


@pytest.mark.parametrize("layout", ["packing", "centroid", "tiles"])
def test_symbols_are_returned_in_the_coordinate_system_of_the_input(layout, tmp_path):
    gdf = _blocks()
    result = create_symbol_cartogram(gdf, "v", layout=layout, show_progress=False)
    assert "laea" in result.projection.to_proj4()
    out = result.to_geodataframe()
    assert out.crs == gdf.crs
    assert np.abs(out.total_bounds).max() < 90
    result.save(tmp_path / "s.json")
    loaded = SymbolCartogram.load(tmp_path / "s.json")
    assert loaded.to_geodataframe().crs == gdf.crs
    assert np.abs(result.plot().ax.get_xlim()).max() > 10_000
    assert np.abs(result.plot(projection=None).ax.get_xlim()).max() < 90
    plt.close("all")


def test_symbols_of_the_world_use_the_sphere_or_the_fallback():
    world = load_world()
    result = create_symbol_cartogram(world, "pop_est", show_progress=False)
    assert result.projection == "sphere"
    assert np.abs(result.plot().ax.get_xlim()).max() > 1.5e7
    plt.close("all")
    with pytest.warns(UserWarning, match="only with projection='sphere'"):
        tiles = create_symbol_cartogram(world, "pop_est", layout="tiles", show_progress=False)
    with pytest.warns(UserWarning, match="has no method for the sphere"):
        create_symbol_cartogram(world, "pop_est", layout="flow_density", show_progress=False)
    assert tiles.projection.to_epsg() == 8857
    assert tiles.to_geodataframe().crs == world.crs  # every tile has a longitude and latitude


def test_every_region_of_the_world_keeps_an_area():
    world = load_world()
    converted = resolve_projection(world, "EPSG:8857").forward(world)
    assert converted.geometry.notna().all()
    assert (converted.area > 0).all()


@pytest.mark.parametrize("split_at_180", [False, True])
def test_a_region_with_a_very_thin_hole_keeps_its_area(split_at_180):
    hole = [(10.0, 0.0), (10.1, 0.02), (10.0 + 1e-10, 0.0)]
    geometries = [Polygon(box(0, -10, 20, 10).exterior, [hole])]
    if split_at_180:
        geometries.append(shapely.MultiPolygon([box(170, -10, 180, 10), box(-180, -10, -170, 10)]))
    gdf = gpd.GeoDataFrame(geometry=geometries, crs="EPSG:4326")
    assert gdf.geometry.is_valid.all()
    resolution = resolve_projection(gdf, "EPSG:8857")
    out = resolution.forward(gdf).geometry
    assert out.is_valid.all()
    assert out.area.iloc[0] == pytest.approx(gdf.geometry.to_crs(resolution.crs).area.iloc[0], rel=1e-3)


@pytest.mark.parametrize("west", [[-10, 10], [-10, -3, 4, 10]])
def test_halves_that_the_map_joins_become_one_polygon(west):
    # the second case has vertices on the western side of the cut that the eastern side lacks
    ring = [(-180, west[0]), (-170, -10), (-170, 10), *[(-180, y) for y in reversed(west[1:])]]
    halves = shapely.MultiPolygon([box(170, -10, 180, 10), Polygon(ring)])
    gdf = gpd.GeoDataFrame(geometry=[halves, box(150, -10, 170, 10)], crs="EPSG:4326")
    resolution = resolve_projection(gdf, "+proj=laea +lon_0=180 +lat_0=0")
    out = resolution.forward(gdf).geometry
    assert out.geom_type.tolist() == ["Polygon", "Polygon"]
    assert not out.iloc[0].interiors
    assert out.is_valid.all()


def test_regions_stay_as_they_are_where_the_map_does_not_join_the_sides():
    halves = shapely.MultiPolygon([box(170, -10, 180, 10), box(-180, -10, -170, 10)])
    gdf = gpd.GeoDataFrame(geometry=[halves, box(0.0000001, 0, 10, 10)], crs="EPSG:4326")
    alone = resolve_projection(gdf, "EPSG:8857").forward(gdf.iloc[[1]]).geometry.iloc[0]
    out = resolve_projection(gdf, "EPSG:8857").forward(gdf).geometry
    assert out.iloc[1].equals_exact(alone, 0)
    assert len(shapely.get_parts(out.iloc[0])) == 2


def test_neighbors_get_the_same_vertices_on_a_long_shared_edge():
    # longitude and latitude that give the added vertices rounding errors
    shared = [(3.1, 1.7), (9.7, 8.3)]
    left = Polygon([(0, 0), *shared, (0, 9)])
    right = Polygon([(12, 0), (12, 9), *shared[::-1]])
    gdf = gpd.GeoDataFrame(geometry=[left, right], crs="EPSG:4326")
    out = resolve_projection(gdf, "EPSG:8857").forward(gdf).geometry
    first, second = (set(map(tuple, shapely.get_coordinates(g))) for g in out)
    assert len(first & second) > 40
    assert shapely.coverage_is_valid(out.values)


def test_voronoi_of_the_continents_in_an_equal_area_projection():
    world = load_world()
    world = world[~world.continent.isin(["Antarctica", "Seven seas (open ocean)"])]
    continents = world[["continent", "pop_est", "geometry"]].dissolve("continent", aggfunc="sum")
    result = create_voronoi_cartogram(
        continents, weights="pop_est", options=VoronoiOptions(n_iter=2), projection="EPSG:8857"
    )
    assert not result.to_geodataframe().geometry.is_empty.any()


def test_a_symbol_argument_that_the_sphere_lacks_raises_for_wide_data():
    from carto_flow.symbol_cartogram import CentroidLayout, PackingLayout

    world = load_world()
    cases = [
        ({"layout": CentroidLayout(), "save_history": True}, "save_history"),
        ({"layout": PackingLayout(shape="square")}, "square"),
        ({"pre_scale": True}, "pre_scale"),
    ]
    for kwargs, cause in cases:
        for projection in ("auto", "sphere"):
            with pytest.raises(ValueError, match=cause):
                create_symbol_cartogram(world, "pop_est", projection=projection, show_progress=False, **kwargs)


def test_expansion_is_used_on_the_sphere():
    from carto_flow.symbol_cartogram import PackingLayout

    # regions within a hemisphere but in a cap of more than 80 degrees, so that "auto" uses the sphere
    geometries = [box(x, -5, x + 10, 5) for x in (-88, -5, 78)]
    gdf = gpd.GeoDataFrame({"v": [1.0, 2.0, 1.0]}, geometry=geometries, crs="EPSG:4326")
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.filterwarnings("ignore", message="projection='auto'")
        result = create_symbol_cartogram(gdf, "v", layout=PackingLayout(expansion=0.5), show_progress=False)
    assert result.projection == "sphere"
