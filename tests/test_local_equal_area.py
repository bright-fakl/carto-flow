"""Tests of local_equal_area: areas on the earth for the methods that work on each region alone."""

import geopandas as gpd
import numpy as np
import pytest
import shapely
from scipy.stats import chisquare
from shapely.geometry import MultiPolygon, Point, Polygon, box

from carto_flow.data import load_world
from carto_flow.geo_utils import equal_area_crs, geodesic_area
from carto_flow.noncontiguous_cartogram import create_noncontiguous_cartogram
from carto_flow.proportional_cartogram import generate_dot_density, partition_geometries

pytestmark = pytest.mark.filterwarnings("error::UserWarning")


@pytest.fixture(scope="module")
def world():
    return load_world()


@pytest.fixture(scope="module")
def selected(world):
    """Regions at the antimeridian, around a pole, at high latitude and at the equator."""
    names = ["Russia", "Fiji", "Antarctica", "Greenland", "Brazil", "Norway"]
    return world.set_index("name").loc[names]


def parts_width(geometry):
    return max(p.bounds[2] - p.bounds[0] for p in getattr(geometry, "geoms", [geometry]))


def test_noncontiguous_areas(world):
    result = create_noncontiguous_cartogram(world, "pop_est", reference=2e-4, max_scale=None, projection="sphere")
    scaled = result.geometries
    assert scaled.crs == world.crs
    assert scaled.is_valid.all()
    target = world["pop_est"].to_numpy(float) / result.reference_density
    np.testing.assert_allclose(geodesic_area(scaled), target, rtol=1e-3)
    assert np.nanmax(np.abs(result.area_error_pct)) < 0.1
    assert scaled.total_bounds[0] >= -180 and scaled.total_bounds[2] <= 180


@pytest.mark.parametrize("name", ["Russia", "Fiji"])
def test_region_at_the_antimeridian_has_one_center(selected, name):
    row = selected.loc[[name]].assign(value=1.0)
    area = geodesic_area(row)[0]
    result = create_noncontiguous_cartogram(row, "value", reference=4 / area, projection="sphere")
    scaled = result.geometries.geometry.iloc[0]
    assert geodesic_area(scaled)[0] == pytest.approx(area / 4, rel=1e-3)
    assert result.scale[0] == pytest.approx(0.5, rel=1e-3)
    assert parts_width(scaled) < 180
    # shrunk about one center, the region stays around that center
    center = to_vector(row.geometry.iloc[0])
    assert np.dot(to_vector(scaled), center) > np.cos(np.radians(10))


def to_vector(geometry):
    from carto_flow.geo_utils.local import LocalProjections

    local = LocalProjections(gpd.GeoDataFrame(geometry=[geometry], crs=4326))
    lon, lat = np.radians(local._projections[0](0, 0, inverse=True))
    return np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def test_noncontiguous_parts_and_projected_input():
    crs = equal_area_crs()
    regions = gpd.GeoDataFrame(
        {"value": [1.0, 4.0]},
        geometry=[MultiPolygon([box(0, 4e6, 1e6, 5e6), box(3e6, 4e6, 4e6, 5e6)]), box(6e6, 0, 8e6, 1e6)],
        crs=crs,
    )
    for multipart in ("group", "parts"):
        result = create_noncontiguous_cartogram(regions, "value", multipart=multipart, projection="sphere")
        # results are in the coordinate system of the input
        assert result.geometries.crs == regions.crs
        assert result.source.crs == regions.crs
        np.testing.assert_allclose(geodesic_area(result.geometries), [5e11, 2e12], rtol=1e-3)


def test_zero_value(selected):
    regions = selected.assign(value=[0, 1, 1, 1, 1, 1])
    result = create_noncontiguous_cartogram(regions, "value", projection="sphere")
    assert result.geometries.geometry.iloc[0].area == 0
    assert geodesic_area(result.geometries)[0] == 0


@pytest.mark.parametrize("method", ["split", "shrink"])
def test_partition_fractions(selected, method):
    regions = selected.assign(share=0.3)
    result = partition_geometries(
        regions, "share", method=method, projection="sphere", tol=0.001 if method == "shrink" else 100.0
    )
    assert result.geometry.crs == selected.crs
    whole = geodesic_area(regions)
    part = geodesic_area(result["geometry_share"])
    rest = geodesic_area(result["geometry_complement"])
    np.testing.assert_allclose(part / whole, 0.3, rtol=5e-3)
    np.testing.assert_allclose((part + rest) / whole, 1.0, rtol=5e-3)


def test_dots_are_uniform_per_area():
    region = gpd.GeoDataFrame({"value": [1.0]}, geometry=[box(0, 0, 40, 80).segmentize(1)], crs=4326)
    dots = generate_dot_density(region, "value", n_dots=4000, seed=1, projection="sphere")
    assert dots.crs == region.crs
    edges = np.array([0, 20, 40, 60, 80])
    counts = np.histogram(dots.geometry.y, edges)[0]
    expected = np.diff(np.sin(np.radians(edges)))
    assert counts.sum() == 4000
    assert chisquare(counts, expected / expected.sum() * counts.sum()).pvalue > 0.01
    # in the plane of longitude and latitude the same dots are not uniform per area
    flat = generate_dot_density(region, "value", n_dots=4000, seed=1, projection=None)
    planar = np.histogram(flat.geometry.y, edges)[0]
    assert chisquare(planar, expected / expected.sum() * planar.sum()).pvalue < 1e-6


def test_requires_coordinate_system():
    regions = gpd.GeoDataFrame({"value": [1.0]}, geometry=[Polygon([(0, 0), (1, 0), (0, 1)])])
    with pytest.raises(ValueError, match="coordinate system"):
        create_noncontiguous_cartogram(regions, "value", projection="sphere")


@pytest.mark.parametrize("longitude", [30.0, 180.0])
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_point_polygons_are_regions_without_area(longitude):
    """A polygon collapsed to a point stays one, at its position, also on longitude 180."""
    from carto_flow.geo_utils.validity import point_polygon

    regions = gpd.GeoDataFrame(
        {"value": [0.0, 2.0, 3.0], "share": [0.0, 0.4, 0.5]},
        geometry=[point_polygon(Point(longitude, -10)), box(0, 0, 10, 10), box(10, 0, 20, 10)],
        crs="EPSG:4326",
    )
    scaled = create_noncontiguous_cartogram(regions, "value", projection="sphere").to_geodataframe()
    parts = partition_geometries(regions, "share", projection="sphere")
    for geometry in [scaled.geometry.iloc[0], parts.geometry.iloc[0]]:
        assert geometry.area == 0 and not geometry.is_empty
        np.testing.assert_allclose(shapely.get_coordinates(geometry)[0], [longitude, -10], atol=1e-9)
    assert len(generate_dot_density(regions, "value", n_dots=50, seed=0, projection="sphere"))


def test_a_hole_that_the_local_projection_collapses_is_removed():
    """A thin hole of the dissolved Africa, in a box whose local projection closes it."""
    hole = [(33.96339279539857, 9.464285200657349), (33.8249635, 9.4840608), (33.96339279539857, 9.464285200657347)]
    x, y = hole[0]
    shell = shapely.segmentize(box(x - 5, y - 5, x + 25, y + 25), 1.0).exterior
    region = Polygon(shell, [hole])
    assert region.is_valid
    frame = gpd.GeoDataFrame({"v": [1.0]}, geometry=[region], crs="EPSG:4326")

    result = create_noncontiguous_cartogram(frame, "v", projection="sphere").to_geodataframe().geometry.iloc[0]
    assert result.is_valid and result.geom_type == "Polygon" and not result.interiors
