"""Tests for the polygon components of carto_flow.geo_utils.components."""

import geopandas as gpd
import numpy as np
import shapely
from shapely.geometry import MultiPolygon, box

from carto_flow.flow_cartogram.sphere import RADIUS, to_plane
from carto_flow.geo_utils.components import compute_polygon_components


def _groups(geometries, **kwargs):
    """The components as a set of sets of (region, polygon of the region)."""
    _, region = shapely.get_parts(np.asarray(geometries, dtype=object), return_index=True)
    names = [(int(r), int(i - np.flatnonzero(region == r)[0])) for i, r in enumerate(region)]
    labels, groups = compute_polygon_components(geometries, **kwargs)
    assert [labels[i] for group in groups for i in group] == [k for k, group in enumerate(groups) for _ in group]
    return {frozenset(names[i] for i in group) for group in groups}


def _sets(*groups):
    return {frozenset(group) for group in groups}


# The mainland is 1000 x 1000, so a polygon is linked below a gap of about 40, and a set of polygons of less than
# about 240 area units (15.5 squared) stays with the largest polygon.
MAINLAND = box(0, 0, 1000, 1000)


def test_polygons_that_share_a_border_are_one_component():
    # the second polygon of region 1 borders region 0, far from the largest polygon of region 1
    regions = [MAINLAND, MultiPolygon([box(3000, 0, 3500, 500), box(1000, 0, 1100, 100)])]
    assert _groups(regions) == _sets([(0, 0), (1, 1)], [(1, 0)])


def test_islands_are_linked_below_the_cutoff_also_in_a_chain():
    near, chained, far = box(1030, 0, 1050, 20), box(1080, 0, 1100, 20), box(1200, 0, 1220, 20)
    regions = [MultiPolygon([MAINLAND, near, chained, far])]
    assert _groups(regions) == _sets([(0, 0), (0, 1), (0, 2)], [(0, 3)])


def test_islands_link_among_themselves_away_from_the_largest_polygon():
    regions = [MultiPolygon([MAINLAND, box(2000, 0, 2020, 20), box(2040, 0, 2060, 20)])]
    assert _groups(regions) == _sets([(0, 0)], [(0, 1), (0, 2)])


def test_linking_never_merges_two_landmasses():
    # Both regions have polygons on two landmasses, 30 apart, and region 0 has an island between them.
    west = MultiPolygon([box(0, 0, 500, 1000), box(1030, 0, 1530, 1000), box(1008, 1001, 1022, 1021)])
    east = MultiPolygon([box(500, 0, 1000, 1000), box(1530, 0, 2030, 1000)])
    groups = _groups([west, east])
    assert groups == _sets([(0, 0), (1, 0)], [(0, 1), (1, 1), (0, 2)])  # the island joins the nearer one


def test_a_small_leftover_set_stays_with_the_largest_polygon():
    small = box(3000, 0, 3010, 10)  # area 100
    large = box(5000, 0, 5020, 20)  # area 400
    regions = [MultiPolygon([MAINLAND, small, large])]
    assert _groups(regions) == _sets([(0, 0), (0, 1)], [(0, 2)])


def test_the_area_of_a_linked_leftover_set_counts_as_a_whole():
    pair = [box(3000, 0, 3012, 12), box(3020, 0, 3032, 12)]  # 144 each, 288 together
    regions = [MultiPolygon([MAINLAND, *pair])]
    assert _groups(regions) == _sets([(0, 0)], [(0, 1), (0, 2)])


def test_a_small_region_of_its_own_is_a_component():
    assert _groups([MAINLAND, box(3000, 0, 3001, 1)]) == _sets([(0, 0)], [(1, 0)])


def _plane(*regions):
    gdf = gpd.GeoDataFrame(geometry=shapely.segmentize(np.array(regions, dtype=object), 1.0), crs="EPSG:4326")
    return list(to_plane(gdf).geometry)


def test_sphere_regions_that_share_a_border_across_longitude_180_are_one_component():
    regions = _plane(box(150, 0, 180, 30), box(-180, 0, -150, 30), box(0, 0, 30, 30))
    assert _groups(regions, sphere_radius=RADIUS) == _sets([(0, 0), (1, 0)], [(2, 0)])


def test_sphere_islands_are_linked_across_longitude_180():
    # the island is 1 degree east of the mainland across the antimeridian; the cutoff is about 1.2 degrees of arc
    island = box(-179, 10, -178, 11)
    regions = _plane(MultiPolygon([box(150, 0, 180, 30), island]))
    assert _groups(regions, sphere_radius=RADIUS) == _sets([(0, 0), (0, 1)])
    assert _groups(regions) == _sets([(0, 0)], [(0, 1)])  # in the plane it is the whole map away


def test_sphere_gaps_are_great_circle_distances_near_a_pole():
    # 90 degrees of longitude apart at latitude 89: 1.4 degrees of arc (the cutoff is 1.7), a quarter of the plane's width
    regions = _plane(MultiPolygon([box(0, 10, 40, 89), box(130, 87, 140, 89)]))
    assert _groups(regions, sphere_radius=RADIUS) == _sets([(0, 0), (0, 1)])
    assert _groups(regions) == _sets([(0, 0)], [(0, 1)])


def test_sphere_islands_on_two_sides_of_the_world_stay_apart():
    regions = _plane(MultiPolygon([box(0, 0, 30, 30), box(100, 0, 104, 4)]))
    assert _groups(regions, sphere_radius=RADIUS) == _sets([(0, 0)], [(0, 1)])
