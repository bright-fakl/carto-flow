"""Symbol layouts on the sphere (``projection="sphere"``)."""

import matplotlib

matplotlib.use("Agg")

import warnings

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pytest
from shapely.geometry import Polygon, box

from carto_flow import create_symbol_cartogram, plot_globe
from carto_flow.data import load_world
from carto_flow.geo_utils import geodesic_area
from carto_flow.symbol_cartogram import CentroidLayout, PackingLayout, SymbolCartogram, create_layout
from carto_flow.symbol_cartogram.layouts._sphere import expand_about_mean
from carto_flow.symbol_cartogram.visualization import plot_adjacency, plot_displacement

RADIUS = 6371007.18
LAYOUTS = ["packing", "centroid"]


def _sphere(gdf, size="value", **kwargs):
    return create_symbol_cartogram(gdf, size, projection="sphere", show_progress=False, **kwargs)


def _angles(result):
    """Angle between every pair of symbol centers, and the angular radius of every symbol."""
    lon, lat = np.radians(result.symbols[["_symbol_x", "_symbol_y"]].to_numpy().T)
    unit = np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    return np.arccos(np.clip(unit @ unit.T, -1, 1)), 2 * np.arcsin(result.layout_result.sizes / (2 * RADIUS))


def _overlap(result):
    """The largest overlap of two symbols, as a share of the smaller radius."""
    distance, radius = _angles(result)
    gap = distance - (radius[:, None] + radius[None, :])
    np.fill_diagonal(gap, np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        share = gap / np.minimum(radius[:, None], radius[None, :])
    return max(0.0, -float(share[np.isfinite(share)].min()))


def _regions(boxes, values=None):
    geometry = gpd.GeoSeries([box(*b) for b in boxes], crs="EPSG:4326").segmentize(1)
    return gpd.GeoDataFrame({"value": values or [1.0] * len(boxes)}, geometry=geometry)


@pytest.fixture(scope="module")
def world():
    return load_world()


@pytest.fixture(scope="module")
def results(world):
    return {name: _sphere(world, "pop_est", layout=name) for name in LAYOUTS}


@pytest.mark.parametrize("layout", LAYOUTS)
def test_world(world, results, layout):
    result = results[layout]
    frame = result.to_geodataframe()
    assert result.layout_result.projection == "sphere"
    assert result.layout_result.layout_type == layout
    assert frame.crs.to_epsg() == 4326
    assert len(frame) == len(world)
    assert frame.geometry.is_valid.all()
    assert _overlap(result) < 0.01
    area = np.asarray(geodesic_area(frame))
    np.testing.assert_allclose(area / area.sum(), frame["pop_est"] / frame["pop_est"].sum(), rtol=2e-3)
    np.testing.assert_allclose(area.sum(), np.asarray(geodesic_area(world)).sum(), rtol=1e-2)
    assert result.placement_metrics["displacement_max"] < np.pi * RADIUS
    assert np.abs(result.get_displacement_vectors()[:, 0]).max() <= 180


@pytest.mark.parametrize("layout", LAYOUTS)
def test_neighbors_across_longitude_180(layout):
    regions = _regions([(170, -10, 180, 10), (-180, -10, -170, 10), (0, -10, 10, 10)])
    result = _sphere(regions, layout=layout)
    assert result.layout_result.adjacency[0, 1] > 0
    assert result.layout_result.adjacency[0, 2] == 0
    distance, radius = _angles(result)
    assert distance[0, 1] < 1.2 * (radius[0] + radius[1])
    assert np.abs(result.symbols["_symbol_x"].to_numpy()[:2]).min() > 150
    # the link between them is drawn the short way
    for link in plot_adjacency(result, projection=None).edges.get_paths():
        assert np.nanmax(np.abs(np.diff(link.vertices[:, 0]))) < 1
    plt.close("all")


def test_plot_draws_every_part_of_a_split_symbol():
    result = _sphere(_regions([(175, -5, 185, 5)]))
    assert result.symbols.geometry.iloc[0].geom_type == "MultiPolygon"
    (collection,) = result.plot().collections
    x = collection.get_paths()[0].vertices[:, 0]
    assert x.min() < -170
    assert x.max() > 170
    plt.close("all")


def test_longitudes_beyond_180():
    result = _sphere(_regions([(170, -10, 190, 10), (-170, -10, -150, 10)]))
    assert result.layout_result.adjacency[0, 1] > 0
    assert np.abs(result.symbols["_symbol_x"]).max() <= 180


@pytest.mark.parametrize("layout", LAYOUTS)
def test_regions_on_the_poles(layout):
    regions = _regions([(-180, 70, 180, 90), (-180, -90, 180, -60), (0, -10, 10, 10)])
    result = _sphere(regions, layout=layout)
    assert result.symbols.geometry.is_valid.all()
    area = np.asarray(geodesic_area(result.symbols))
    np.testing.assert_allclose(area, area.mean(), rtol=1e-3)
    np.testing.assert_allclose(area.sum(), np.asarray(geodesic_area(regions)).sum(), rtol=1e-2)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_tile_count(world, layout):
    counts = world.assign(tiles=np.maximum((world["pop_est"] / 1e8).round().astype(int), 1))
    result = _sphere(counts, None, tile_count="tiles", layout=layout)
    assert len(result.symbols) == counts["tiles"].sum()
    assert result.symbols.geometry.is_valid.all()
    assert _overlap(result) < 0.01


@pytest.mark.parametrize(
    "layout", [PackingLayout(group_weight=0.5), CentroidLayout(group_attraction=0.15)], ids=LAYOUTS
)
def test_group_by(world, layout):
    result = _sphere(world, "pop_est", group_by="continent", layout=layout)
    assert result.to_geodataframe(level="group").shape[0] == world["continent"].nunique()
    assert _overlap(result) < 0.01


def test_collapse_group_is_the_mean_direction():
    regions = _regions([(170, -5, 180, 5), (-180, -5, -170, 5)]).assign(group="a")
    result = _sphere(regions, group_by="group", collapse_group=1.0, layout=CentroidLayout(remove_overlap=False))
    assert (np.abs(result.symbols["_symbol_x"]) > 179.9).all()


@pytest.mark.parametrize("layout", LAYOUTS)
def test_zero_and_missing_values(world, layout):
    values = world["pop_est"].astype(float).copy()
    values.iloc[0], values.iloc[1] = 0.0, np.nan
    with pytest.warns(UserWarning, match="null"):
        result = _sphere(world.assign(v=values), "v", layout=layout)
    assert len(result.symbols) == len(world) - 1
    assert (result.symbols.geometry.area == 0).sum() == 1
    assert not result.symbols.geometry.is_empty.any()
    plot_globe(result, "v")
    result.plot("v")
    plt.close("all")


def test_point_polygon():
    regions = _regions([(0, 0, 10, 10), (20, 0, 30, 10)], [0.0, 1.0])
    regions.geometry = [Polygon([(5, 5)] * 4), regions.geometry.iloc[1]]
    result = _sphere(regions)
    assert result.symbols.geometry.iloc[0].area == 0
    np.testing.assert_allclose(result.symbols[["_symbol_x", "_symbol_y"]].iloc[0], [5, 5], atol=3)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_history(world, layout):
    if layout != "packing":
        return  # the centroid layout records no history: test_save_history_with_the_centroid_layout_raises
    result = create_layout(
        world,
        "pop_est",
        projection="sphere",
        layout=PackingLayout(max_iterations=5),
        save_history=True,
        show_progress=False,
    )
    first = result.history.positions[0]
    assert first.shape == (len(world), 2)
    assert np.abs(first[:, 0]).max() <= 180
    assert np.abs(first[:, 1]).max() <= 90


def test_restyle_save_export_and_plot(world, results, tmp_path):
    result = results["packing"]
    hexagons = result.restyle(symbol="hexagon", scale=0.9)
    assert hexagons.symbols.geometry.is_valid.all()
    assert hexagons.symbols.total_bounds[0] >= -180
    result.save(tmp_path / "symbols.json")
    loaded = SymbolCartogram.load(tmp_path / "symbols.json")
    assert loaded.symbols.crs.to_epsg() == 4326
    assert loaded.layout_result.projection == "sphere"
    again = loaded.restyle(symbol="hexagon", scale=0.9).symbols
    assert again.geom_equals_exact(hexagons.symbols, tolerance=1e-6).all()
    assert '"crs"' not in result.to_geojson(to_wgs84=True)[:200]
    assert plot_globe(result, "pop_est").collections
    result.plot("pop_est", labels="name")
    plot_displacement(result)
    plot_adjacency(result, original_gdf=world, show_original=True, use_original_positions=True)
    plt.close("all")


def test_projected_input(world):
    projected = world.to_crs("ESRI:54035")
    result = _sphere(projected, "pop_est", layout="centroid")
    frame = result.to_geodataframe()
    assert frame.crs == projected.crs  # the coordinate system of the input
    assert result.projection == "sphere"


def test_symbol_larger_than_a_hemisphere(results):
    with pytest.raises(ValueError, match="hemisphere"):
        results["packing"].restyle(scale=30)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_symbols_that_cannot_be_separated_warn(layout):
    # eight regions that cover the sphere: their symbols have its whole area
    full = _regions([(a, b, a + 90, b + 90) for a in (-180, -90, 0, 90) for b in (-90, 0)])
    with pytest.warns(UserWarning, match="overlap"):
        result = _sphere(full, layout=layout)
    assert result.status.name == "COMPLETED"


def test_arguments(world):
    with pytest.raises(ValueError, match="coordinate system"):
        _sphere(world.set_crs(None, allow_override=True), "pop_est")
    with pytest.raises(ValueError, match="not equal-area"):
        create_symbol_cartogram(world, "pop_est", projection="EPSG:3857", show_progress=False)
    with pytest.raises(ValueError, match="has no method for the sphere"):
        _sphere(world, "pop_est", layout="flow_density")
    for layout in (PackingLayout(shape="square"), CentroidLayout(shape="square")):
        with pytest.raises(ValueError, match="square"):
            _sphere(world, "pop_est", layout=layout)
    with pytest.raises(ValueError, match="pre_scale"):
        _sphere(world, "pop_est", pre_scale=True)


def _cloud(result):
    """Largest angle between a symbol and the area-weighted mean direction of the symbols."""
    lon, lat = np.radians(result.symbols[["_symbol_x", "_symbol_y"]].to_numpy().T)
    unit = np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    mean = (unit * (result.layout_result.sizes**2)[:, None]).sum(axis=0)
    return np.degrees(np.arccos(np.clip(unit @ (mean / np.linalg.norm(mean)), -1, 1))).max()


def test_compactness_pulls_toward_the_mean_direction(world):
    africa = world[world["continent"] == "Africa"]
    clouds = [_cloud(_sphere(africa, "pop_est", layout=PackingLayout(compactness=c))) for c in (0.0, 0.1, 0.8)]
    assert clouds[0] > clouds[1] > clouds[2]


def test_compactness_without_a_mean_direction_warns():
    # six regions of equal size around the sphere: their mean direction is zero
    around = _regions([(-45, -5, 45, 5), (45, -5, 135, 5), (135, -5, 180, 5), (-180, -5, -135, 5), (-135, -5, -45, 5)])
    with pytest.warns(UserWarning, match="compactness has no effect"):
        _sphere(around.assign(value=[1.0, 1.0, 0.5, 0.5, 1.0]), layout=PackingLayout(compactness=0.5))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _sphere(around, layout=PackingLayout(compactness=0))


def test_presets_run():
    regions = _regions([(0, 0, 10, 10), (10, 0, 20, 10), (0, 10, 10, 20), (10, 10, 20, 20)], [1.0, 2.0, 3.0, 4.0])
    for layout in (
        PackingLayout.centroid(),
        PackingLayout.dorling(),
        PackingLayout.geographic(),
        PackingLayout.dorling_grouped(),
        PackingLayout.geographic_grouped(),
    ):
        assert len(_sphere(regions, layout=layout).symbols) == 4


def _centers(result, crs):
    """Symbol centers in the plane *crs*."""
    centroids = result.to_geodataframe().to_crs(crs).geometry.centroid
    return np.column_stack([centroids.x, centroids.y])


@pytest.mark.parametrize("layout", LAYOUTS)
def test_a_small_area_is_placed_as_in_the_plane(layout):
    # over a few degrees an equal-area projection distorts little, so both computations solve the same problem
    boxes = [(0, 0, 2, 2), (2, 0, 3, 3), (3, 0, 5, 1), (0, 2, 2, 4), (3, 1, 6, 4)]
    regions = _regions(boxes, [40.0, 90.0, 10.0, 30.0, 60.0])
    plane = "+proj=laea +lat_0=2 +lon_0=3 +R=6371007.18 +units=m"
    flat = create_symbol_cartogram(regions.to_crs(plane), "value", layout=layout, show_progress=False)
    sphere = _sphere(regions, layout=layout)
    size = np.median(np.sqrt(flat.to_geodataframe().area / np.pi))
    assert np.linalg.norm(_centers(flat, plane) - _centers(sphere, plane), axis=1).max() < 0.1 * size


def test_symbols_start_at_the_centroid_of_their_region():
    # an L shape: its centroid is far from the point on its surface
    shape = Polygon([(0, 0), (20, 0), (20, 4), (4, 4), (4, 20), (0, 20)])
    regions = gpd.GeoDataFrame({"value": [1.0]}, geometry=gpd.GeoSeries([shape], crs="EPSG:4326").segmentize(1))
    result = _sphere(regions)
    plane = "+proj=laea +lat_0=7 +lon_0=7 +R=6371007.18 +units=m"
    expected = regions.to_crs(plane).geometry.centroid.iloc[0]
    assert np.hypot(*(_centers(result, plane)[0] - [expected.x, expected.y])) < 5000


def test_expansion_multiplies_the_arcs_from_the_mean_direction():
    angles = np.radians([-4.0, 1.0, 3.0])
    points = np.column_stack([np.cos(angles), np.sin(angles), np.zeros(3)])
    scaled = expand_about_mean(points, np.array([1.0, 0.0, 0.0]), 2.0)
    np.testing.assert_allclose(np.arctan2(scaled[:, 1], scaled[:, 0]), 2 * angles)
    # no center: the points surround the sphere, or they do not lie within a hemisphere around their mean
    assert expand_about_mean(points, np.zeros(3), 2.0) is None
    assert expand_about_mean(points, np.array([-1.0, 0.0, 0.0]), 2.0) is None


def test_expansion_changes_the_result():
    regions = _regions([(0, 0, 2, 2), (2, 0, 3, 3), (3, 0, 5, 1), (0, 2, 2, 4), (3, 1, 6, 4)], [40.0, 90.0, 10, 30, 60])
    none, full = (
        _sphere(regions, layout=PackingLayout(expansion=e, max_iterations=0)).symbols[["_symbol_x", "_symbol_y"]]
        for e in (0.0, 1.0)
    )
    assert not np.allclose(none, full)


def test_expansion_without_a_hemisphere_warns_only_for_a_number(world):
    with pytest.warns(UserWarning, match="expansion"):
        _sphere(world, "pop_est", layout=PackingLayout(expansion=1.0, max_iterations=5))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _sphere(world, "pop_est", layout=PackingLayout(max_iterations=5))
        _sphere(world, "pop_est", layout=PackingLayout(expansion=0, max_iterations=5))


def test_save_history_with_the_centroid_layout_raises(world):
    with pytest.raises(ValueError, match="save_history"):
        _sphere(world, "pop_est", layout="centroid", save_history=True)


def test_adjacency_across_longitude_180_follows_adjacency_mode():
    regions = _regions([(170, -10, 180, 10), (-180, -10, -170, 10), (0, -10, 10, 10)], [1.0, 1.0, 1.0])
    binary = _sphere(regions).layout_result.adjacency
    weighted = _sphere(regions, adjacency_mode="weighted").layout_result.adjacency
    area = _sphere(regions, adjacency_mode="area_weighted").layout_result.adjacency
    assert binary[0, 1] == binary[1, 0] == 1
    assert 0 < weighted[0, 1] < 1
    np.testing.assert_allclose(area[0], [0, 1, 0])
    np.testing.assert_allclose(area[:2].sum(axis=1), 1)


def test_distance_tolerance_applies_across_longitude_180():
    regions = _regions([(170, -10, 179, 10), (-179, -10, -170, 10)])
    assert _sphere(regions, distance_tolerance=1.0).layout_result.adjacency[0, 1] == 0
    assert _sphere(regions, distance_tolerance=300_000.0).layout_result.adjacency[0, 1] == 1
