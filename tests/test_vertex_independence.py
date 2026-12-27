"""The same shapes with more points along the same edges give the same points and the same results."""

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import MultiPolygon, Polygon, box

from carto_flow._map import SPHERE, read
from carto_flow.colors import position_colors
from carto_flow.geo_utils import sphere
from carto_flow.geo_utils.interior import central_points, interior_point
from carto_flow.voronoi_cartogram import VoronoiOptions, create_voronoi_cartogram

# the centroid of the C lies in its opening
C_SHAPE = Polygon([(0, 0), (6, 0), (6, 1), (1, 1), (1, 5), (6, 5), (6, 6), (0, 6)])
SHAPES = [
    C_SHAPE,
    box(0, 0, 4, 3),
    Polygon([(0, 0), (8, 0), (8, 8), (0, 8)], [[(1, 1), (7, 1), (7, 7), (1, 7)]]),
    Polygon([(0, 0), (7, 1), (3, 2), (5, 9), (1, 4)]),
    MultiPolygon([box(0, 0, 2, 2), box(20, 10, 23, 14)]),
]


@pytest.mark.parametrize("shape", SHAPES)
def test_interior_point_does_not_depend_on_vertices(shape):
    point = interior_point(shape)

    assert shape.contains(point)
    assert interior_point(shapely.segmentize(shape, 0.13)).distance(point) < 1e-9


def test_central_points_are_centroids_or_inside():
    shapes = np.array(SHAPES, dtype=object)
    points = central_points(shapes)

    np.testing.assert_allclose(central_points(shapely.segmentize(shapes, 0.13)), points, atol=1e-9)
    assert shapely.contains(shapes, shapely.points(points)).all()
    np.testing.assert_allclose(points[1], (2.0, 1.5))


def _on_the_sphere():
    """Regions with edges of at most 1 degree, which are straight in longitude and latitude."""
    across = MultiPolygon([box(177, 50, 180, 55), box(-180, 50, -176, 55)])
    cap = box(-180, 70, 180, 90)
    shapes = [shapely.affinity.translate(C_SHAPE, 10, 45), box(30, 10, 34, 13), across, cap]
    return np.array([shapely.segmentize(s, 0.7) if s is not cap else s for s in shapes], dtype=object)


def test_points_on_the_sphere_do_not_depend_on_vertices():
    regions = _on_the_sphere()
    finer = shapely.segmentize(regions, 0.11)
    points = sphere._central_points_inside(regions)

    moved = sphere._unit_vectors(*sphere._central_points_inside(finer).T) - sphere._unit_vectors(*points.T)
    assert np.linalg.norm(moved, axis=1).max() * 6_371_000 < 5.0  # meters
    assert shapely.contains(regions, shapely.points(points)).all()
    assert points[3, 1] == pytest.approx(90.0)


def test_central_point_is_the_centroid_on_the_sphere():
    # a wide band at high latitude, whose centroid on the sphere lies north of its middle latitude
    band = shapely.segmentize(box(-30, 60, 30, 70), 0.5)
    lon, lat = sphere._central_point(np.array([band], dtype=object))
    finer = sphere._central_point(np.array([shapely.segmentize(band, 0.05)], dtype=object))

    assert lon == pytest.approx(0.0, abs=1e-6)
    assert 65.0 < lat < 68.0
    np.testing.assert_allclose(finer, (lon, lat), atol=1e-5)


def _frame(finer):
    shapes = [
        shapely.affinity.translate(C_SHAPE, 0, 40),
        box(6, 40, 9, 46),
        box(0, 46, 4, 50),
        box(4, 46, 9, 50),
    ]
    geometries = shapely.segmentize(np.array(shapes, dtype=object), 0.5)
    if finer:
        geometries = shapely.segmentize(geometries, 0.1)
    return gpd.GeoDataFrame(geometry=list(geometries), crs="EPSG:4326")


@pytest.mark.parametrize("projection", ["sphere", None])
def test_voronoi_cells_do_not_depend_on_vertices(projection):
    options = VoronoiOptions(n_iter=10)
    first, second = (
        create_voronoi_cartogram(_frame(finer), projection=projection, options=options) for finer in (False, True)
    )

    for a, b in zip(first.cells, second.cells, strict=True):
        assert shapely.symmetric_difference(a, b).area < 0.01 * a.area


def test_colors_do_not_depend_on_vertices():
    assert list(position_colors(_frame(False))) == list(position_colors(_frame(True)))


@pytest.mark.parametrize("degrees", [0.5, 0.999, 1.0, 1.001, 1.004, 1.01, 3.0])
@pytest.mark.parametrize("latitude", [0.0, 45.0, 85.0])
def test_centroids_follow_the_edges_as_they_are_read(degrees, latitude):
    # only the edges along the meridians can be longer than 1 degree
    frame = gpd.GeoDataFrame(geometry=[box(10, latitude, 10.5, latitude + degrees)], crs="EPSG:4326")
    edge = np.array([(10.0, latitude), (10.0, latitude + degrees)])

    straight = len(sphere._along_edges(edge)[0]) > 2

    assert straight != read(frame, SPHERE).added.any()
