"""Tests for compact_coverage(..., merge_parts=True)."""

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import MultiPolygon, Point, Polygon, box

from carto_flow import compact_coverage
from carto_flow._map import read_polygons
from carto_flow.compaction.engine import compact


def frame(*geometries, crs="EPSG:3857"):
    return gpd.GeoDataFrame(geometry=list(geometries), crs=crs)


def run(*geometries, merge=True, **kwargs):
    return compact_coverage(frame(*geometries), merge_parts=merge, **kwargs).to_geodataframe().geometry.values


def check(result, inputs):
    """Valid polygons without overlaps that keep their areas."""
    g = np.asarray(result, dtype=object)
    assert shapely.is_valid(g).all()
    np.testing.assert_allclose(shapely.area(g), [a.area for a in inputs], rtol=1e-4)
    assert shapely.area(g).sum() - shapely.union_all(g).area <= 1e-6 * shapely.area(g).sum()


def squares(gap, count=2):
    return MultiPolygon([box(i * (100 + gap), 0, i * (100 + gap) + 100, 100) for i in range(count)])


@pytest.mark.parametrize(("gap", "count"), [(2, 2), (6, 2), (2, 3)])
def test_parts_that_touch_merge(gap, count):
    # 6 is wider than the contact width, but the squares touch when rounding brings their sides together
    result = run(squares(gap, count))
    check(result, [squares(gap, count)])
    assert len(shapely.get_parts(result[0])) == 1
    assert len(shapely.get_parts(run(squares(gap, count), merge=False)[0])) == count


def test_parts_that_share_a_point_merge():
    two = MultiPolygon([box(0, 0, 100, 100), box(100, 100, 200, 200)])
    result = run(two)
    check(result, [two])
    assert len(shapely.get_parts(result[0])) == 1


def test_a_part_merges_with_the_shore_of_its_lake():
    lake = Polygon(box(0, 0, 200, 200).exterior.coords, [box(50, 50, 150, 150).exterior.coords])
    geometry = MultiPolygon([lake, box(52, 60, 100, 140)])
    result = run(geometry)
    check(result, [geometry])
    assert result[0].geom_type == "Polygon"
    assert len(result[0].interiors) == 1


@pytest.mark.parametrize(
    "geometries",
    [
        [squares(25)],
        [squares(2), box(100.5, -20, 101.5, 120)],  # another region lies between the parts
        [box(0, 0, 100, 100), box(102, 0, 202, 100)],  # two regions
        [Point(0, 0).buffer(50)],
        [Polygon([(0, 0), (100, 0), (100, 45), (10, 45), (10, 47), (100, 47), (100, 100), (0, 100)])],  # own inlet
    ],
)
def test_without_a_merge_the_result_is_the_same(geometries):
    for on, off in zip(run(*geometries), run(*geometries, merge=False), strict=True):
        assert shapely.equals_exact(on, off, 0)


def test_an_island_that_touches_gives_its_area_to_the_land():
    geometry = MultiPolygon([box(0, 0, 100, 100), box(101, 40, 108, 48), box(160, 40, 167, 48)])
    result = run(geometry)
    check(result, [geometry])
    parts = shapely.get_parts(result[0])
    assert len(parts) == 2  # the near island is gone, the far one stays
    assert sorted(p.area for p in parts)[0] == pytest.approx(56)


def test_merged_parts_are_one_landmass_and_keep_their_anchors():
    geometry = squares(2)
    result = compact(read_polygons([geometry]), np.array([geometry.area]), 0.3, 30.0, 1.0, 0.05, False, 0.0,
                     merge_parts=True)  # fmt: skip
    assert result.merges == 1
    assert len({part for _, part, _ in result.rings}) == 1
    # every anchor still lies on the input outline, or on one of the two edges across the gap
    used = np.unique(np.concatenate([ids for *_, ids in result.rings]))
    assert shapely.distance(geometry, shapely.points(result.anchor[used])).max() <= 1.0 + 1e-9


def test_points_are_carried_into_the_merged_region():
    geometry = MultiPolygon([box(0, 0, 100, 100), box(102, 0, 160, 100), box(161, 40, 168, 48)])
    points = gpd.GeoDataFrame(geometry=[Point(50, 50), Point(130, 50), Point(164, 44)], crs="EPSG:3857")
    result = compact_coverage(frame(geometry), merge_parts=True, landmarks={"points": points})
    moved = result.landmarks["points"].geometry
    assert moved.intersects(result.to_geodataframe().geometry.iloc[0]).all()
    assert moved.iloc[0].distance(points.geometry.iloc[0]) < 10
    assert moved.iloc[1].distance(points.geometry.iloc[1]) < 10


def test_sphere_compacts_landmasses_that_touch_together():
    def lonlat(gap):
        regions = frame(MultiPolygon([box(0, 0, 4, 4), box(4 + gap, 0, 8 + gap, 4)]), crs="EPSG:4326")
        return regions.set_geometry(regions.segmentize(0.5))

    near = compact_coverage(lonlat(0.05), projection="sphere", merge_parts=True)
    assert len(shapely.get_parts(near.to_geodataframe().geometry.iloc[0])) == 1
    assert np.nanmax(np.abs(near.area_error_pct)) < 0.5
    far = compact_coverage(lonlat(2), projection="sphere", merge_parts=True).to_geodataframe().geometry.iloc[0]
    off = compact_coverage(lonlat(2), projection="sphere").to_geodataframe().geometry.iloc[0]
    assert shapely.equals_exact(far, off, 0)


def test_sphere_keeps_every_part_when_landmasses_are_joined():
    # the two near squares are joined into one landmass, which comes before the far ones
    regions = frame(
        MultiPolygon([box(0, 0, 4, 4), box(4.05, 0, 8, 4), box(20, 0, 23, 3)]), box(30, 0, 34, 4), crs="EPSG:4326"
    )
    regions = regions.set_geometry(regions.segmentize(0.5))
    result = compact_coverage(regions, projection="sphere", merge_parts=True)
    assert np.nanmax(np.abs(result.area_error_pct)) < 0.5
    assert [len(shapely.get_parts(g)) for g in result.to_geodataframe().geometry] == [2, 1]
