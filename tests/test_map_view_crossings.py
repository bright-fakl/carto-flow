"""Polygons in longitude and latitude from the sphere: valid, and arranged as the shortest paths are."""

import geopandas as gpd
import numpy as np
import shapely

from carto_flow._map import Map, sphere, view
from carto_flow.data import load_world
from carto_flow.flow_cartogram import create_flow_cartogram
from carto_flow.geo_utils.projection import resolve_projection


def _map(rings, polygon_region):
    """A map of the sphere with the rings, given in longitude and latitude, one polygon each."""
    lonlat = np.array([point for ring in rings for point in ring], dtype=float)
    n, count = len(lonlat), len(rings)
    return Map(
        surface=sphere,
        points=sphere.from_lonlat(lonlat),
        ring_vertices=np.arange(n),
        ring_offsets=np.concatenate([[0], np.cumsum([len(ring) for ring in rings])]),
        ring_polygon=np.arange(count),
        polygon_region=np.array(polygon_region),
        n_regions=max(polygon_region) + 1,
        added_from=np.full(n, -1),
        added_to=np.full(n, -1),
        added_at=np.zeros(n),
        everywhere=np.zeros(max(polygon_region) + 1, dtype=bool),
    )


# The shortest path from (0, -80) to (90, -80) reaches latitude -83 at longitude 45. The first ring is between that path
# and the pole. The second is on the other side of the path, and across the straight line at latitude -80.
_CAP = [(0, -80), (45, -88), (90, -80)]
_BESIDE = [(44, -80.8), (46, -80.8), (45, -79)]


def test_straight_lines_that_cross_where_paths_do_not_get_points():
    polygons = view(_map([_CAP, _BESIDE], [0, 1]))
    assert shapely.is_valid(polygons).all()
    assert shapely.intersection(*polygons).area == 0
    assert shapely.get_num_coordinates(polygons[0]) > len(_CAP) + 1


def test_parts_of_one_region_get_points_instead_of_being_joined():
    polygon = view(_map([_CAP, _BESIDE], [0, 0]))[0]
    assert polygon.is_valid
    assert len(shapely.get_parts(polygon)) == 2


def test_parts_that_overlap_on_the_sphere_cover_their_union():
    squares = [[(0, 0), (10, 0), (10, 10), (0, 10)], [(5, 5), (15, 5), (15, 15), (5, 15)]]
    map_ = _map(squares, [0, 0])
    apart = view(map_, merge=False)[0]
    joined = view(map_)[0]
    assert not apart.is_valid
    assert joined.is_valid
    assert joined.area < sum(part.area for part in shapely.get_parts(apart))


def test_conversion_to_a_projection_adds_no_crossing():
    # The shortest path from (0, 70) to (60, 70) reaches latitude 73; in Equal Earth the chord is the parallel at 70.
    large = shapely.Polygon([(0, 70), (60, 70), (30, 85)])
    beside = shapely.Polygon([(29, 69), (31, 69), (30, 72)])
    lonlat = gpd.GeoDataFrame(geometry=[large, beside], crs="EPSG:4326")
    resolution = resolve_projection(lonlat.to_crs("EPSG:8857"), "sphere")
    out = resolution.backward(lonlat.geometry)
    assert out.is_valid.all()
    assert out.iloc[0].intersection(out.iloc[1]).area == 0


def test_world_flow_cartogram_is_valid():
    world = load_world()
    result = create_flow_cartogram(world[world.pop_est > 0], "pop_est", projection="sphere")
    assert result.to_geodataframe().is_valid.all()


def test_an_outline_that_covers_a_place_twice_covers_it():
    ring = [(0, 0), (10, 0), (10, 10), (0, 10), (0, 1), (5, 5), (15, 5), (15, 15), (5, 15), (5, 4)]
    polygon = view(_map([ring], [0]))[0]
    assert polygon.is_valid
    assert polygon.contains(shapely.Point(7.5, 7.5))
