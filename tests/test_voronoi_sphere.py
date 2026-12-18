"""Voronoi cartograms on the sphere (``projection="sphere", backend=SphereBackend()``)."""

import matplotlib

matplotlib.use("Agg")

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pytest
import shapely
from shapely.geometry import box

from carto_flow import plot_globe, to_globe_html
from carto_flow.data import load_world
from carto_flow.geo_utils import equal_area_crs, geodesic_area
from carto_flow.voronoi_cartogram import SphereBackend, VoronoiOptions, create_voronoi_cartogram

pytestmark = pytest.mark.filterwarnings("ignore:Polygon overlaps a neighbor")

SPHERE = 4 * np.pi * 6371007.18**2


def _regions(boxes, values):
    return gpd.GeoDataFrame({"value": values}, geometry=[box(*b) for b in boxes], crs="EPSG:4326")


def _sphere_areas(frame):
    """Areas on the sphere of geometries in longitude and latitude, in steradians."""
    return np.array([
        shapely.transform(
            shapely.segmentize(g, 0.5),
            lambda c: np.column_stack([np.radians(c[:, 0]), np.sin(np.radians(c[:, 1]))]),
        ).area
        for g in frame.geometry
    ])


@pytest.fixture(scope="module")
def world():
    return load_world()


@pytest.fixture(scope="module")
def result(world):
    return create_voronoi_cartogram(
        world, projection="sphere", backend=SphereBackend(resolution=200), options=VoronoiOptions(n_iter=10)
    )


def test_world(world, result):
    frame = result.to_geodataframe()
    assert result.metrics["converged"]
    assert frame.crs.to_epsg() == 4326
    assert len(frame) == len(world)
    assert frame.geometry.is_valid.all()
    land = shapely.union_all(world.geometry.values)
    cells = shapely.union_all(frame.geometry.values)
    # the cells cover the land and do not overlap
    assert shapely.symmetric_difference(cells, land).area < 1e-6 * land.area
    np.testing.assert_allclose(sum(g.area for g in frame.geometry), cells.area, rtol=1e-8)
    areas = _sphere_areas(frame)
    np.testing.assert_allclose(areas, areas.mean(), rtol=0.011)
    assert np.abs(frame.total_bounds[[0, 2]]).max() <= 180


def test_whole_earth_across_the_poles_and_longitude_180():
    regions = _regions(
        [(170, -10, 180, 10), (-180, -10, -170, 10), (0, -10, 10, 10), (40, 60, 50, 70)], [1.0, 1.0, 2.0, 4.0]
    )
    result = create_voronoi_cartogram(
        regions, weights="value", projection="sphere", backend=SphereBackend(resolution=200), boundary="bbox"
    )
    frame = result.to_geodataframe()
    assert result.metrics["converged"]
    assert frame.geometry.is_valid.all()
    np.testing.assert_allclose(geodesic_area(frame), SPHERE * np.array([1, 1, 2, 4]) / 8, rtol=0.02)
    np.testing.assert_allclose(sum(g.area for g in frame.geometry), 360 * 180, rtol=1e-6)


def test_projected_input_zero_weight_and_drawing(world):
    africa = world[world["continent"] == "Africa"].reset_index(drop=True)
    africa = africa.assign(v=africa["pop_est"].astype(float))
    africa.loc[0, "v"] = 0.0
    projected = africa.to_crs(equal_area_crs("laea", data=africa))
    result = create_voronoi_cartogram(
        projected,
        weights="v",
        projection="sphere",
        backend=SphereBackend(resolution=200),
        options=VoronoiOptions(n_iter=10),
    )
    frame = result.to_geodataframe()
    assert frame.crs == projected.crs  # the coordinate system of the input
    point = frame.geometry.iloc[0]
    assert point.geom_type == "Polygon" and point.area == 0 and len(set(point.exterior.coords)) == 1
    assert result.degenerate_cells == []
    assert result.metrics["mean_area_error_pct"] < 1.0
    assert plot_globe(result, "v").collections
    assert result.plot() is not None
    assert str(to_globe_html(result)).startswith("<!")
    plt.close("all")


def test_arguments(world):
    backend = SphereBackend()
    with pytest.raises(ValueError, match="coordinate system"):
        create_voronoi_cartogram(world.set_crs(None, allow_override=True), projection="sphere", backend=backend)
    with pytest.raises(ValueError, match="group_by"):
        create_voronoi_cartogram(world, projection="sphere", backend=backend, group_by="continent")
    with pytest.raises(ValueError, match="premorph"):
        create_voronoi_cartogram(world, projection="sphere", backend=backend, premorph=True)
    marks = gpd.GeoDataFrame(geometry=[shapely.Point(0, 0)], crs=world.crs)
    with pytest.raises(ValueError, match="landmarks"):
        create_voronoi_cartogram(world, projection="sphere", backend=backend, landmarks={"marks": marks})
    with pytest.raises(ValueError, match="record_history"):
        create_voronoi_cartogram(
            world, projection="sphere", backend=backend, options=VoronoiOptions(record_history=True)
        )
    with pytest.raises(ValueError, match="boundary"):
        create_voronoi_cartogram(world, projection="sphere", backend=backend, boundary="convex_hull")
    with pytest.raises(ValueError, match="resolution"):
        SphereBackend(resolution=1)


def test_globe_views_of_a_region_without_area():
    regions = gpd.GeoDataFrame(geometry=[box(0, 0, 10, 10), shapely.Polygon([(20, 5)] * 4)], crs="EPSG:4326")
    assert plot_globe(regions).collections
    assert str(to_globe_html(regions)).startswith("<!")
    plt.close("all")
