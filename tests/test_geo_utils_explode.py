"""Tests for carto_flow.geo_utils.explode."""

import geopandas as gpd
import pytest
from shapely.geometry import box

from carto_flow.geo_utils.explode import explode_geodataframe


def test_touching_squares_are_separated():
    # Two unit squares sharing an edge at x=1.
    gdf = gpd.GeoDataFrame(
        {"name": ["a", "b"]},
        geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)],
        crs="EPSG:3857",
    )
    distance = 0.5
    areas_before = gdf.area.to_numpy()

    result = explode_geodataframe(gdf, distance=distance, max_iter=500)

    gap = result.geometry.iloc[0].distance(result.geometry.iloc[1])
    assert gap >= distance - 1e-2

    areas_after = result.area.to_numpy()
    assert areas_after == pytest.approx(areas_before, rel=1e-9)


def test_far_apart_geometries_essentially_unchanged():
    gdf = gpd.GeoDataFrame(
        {"name": ["a", "b"]},
        geometry=[box(0, 0, 1, 1), box(1000, 1000, 1001, 1001)],
        crs="EPSG:3857",
    )
    result = explode_geodataframe(gdf, distance=1.0, max_iter=200)

    for orig, moved in zip(gdf.geometry, result.geometry, strict=False):
        cx0, cy0 = orig.centroid.x, orig.centroid.y
        cx1, cy1 = moved.centroid.x, moved.centroid.y
        assert abs(cx1 - cx0) < 1e-6
        assert abs(cy1 - cy0) < 1e-6


def test_preserves_index_crs_and_columns():
    gdf = gpd.GeoDataFrame(
        {"name": ["a", "b"], "value": [1, 2]},
        geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)],
        crs="EPSG:3857",
        index=[10, 20],
    )
    result = explode_geodataframe(gdf, distance=0.5, max_iter=100)

    assert list(result.index) == [10, 20]
    assert result.crs == gdf.crs
    assert list(result["name"]) == ["a", "b"]
    assert list(result["value"]) == [1, 2]


def test_invalid_group_by_column_raises():
    gdf = gpd.GeoDataFrame(
        {"name": ["a", "b"]},
        geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)],
        crs="EPSG:3857",
    )
    with pytest.raises(KeyError):
        explode_geodataframe(gdf, distance=0.5, group_by="does_not_exist")


def _two(a, b):
    return gpd.GeoDataFrame({"name": ["a", "b"]}, geometry=[a, b], crs="EPSG:3857")


@pytest.mark.parametrize(
    "geometries",
    [(box(0, 0, 4, 4), box(3, 0, 7, 4)), (box(0, 0, 4, 4), box(0, 0, 4, 4))],
    ids=["overlapping", "identical"],
)
def test_zero_distance_removes_overlap(geometries):
    result = explode_geodataframe(_two(*geometries), distance=0)
    a, b = result.geometry
    assert a.intersection(b).area < 1e-4


def test_zero_distance_leaves_touching_bodies():
    gdf = _two(box(0, 0, 4, 4), box(4, 0, 8, 4))
    result = explode_geodataframe(gdf, distance=0)
    assert result.geometry.geom_equals_exact(gdf.geometry, tolerance=1e-9).all()


def test_coincident_centroids_are_separated():
    result = explode_geodataframe(_two(box(0, 0, 4, 4), box(0, 0, 4, 4)), distance=0.5, max_iter=500)
    assert result.geometry.iloc[0].distance(result.geometry.iloc[1]) >= 0.45


def test_body_in_a_hole_moves_out():
    ring = box(0, 0, 10, 10).difference(box(3, 3, 7, 7))
    result = explode_geodataframe(_two(ring, box(3.2, 3.2, 6.8, 6.8)), distance=0.5, max_iter=1000)
    assert result.geometry.iloc[0].distance(result.geometry.iloc[1]) >= 0.45


@pytest.mark.parametrize(("distance", "message"), [(0, "still overlap"), (0.5, "still overlap")])
def test_warns_when_bodies_are_not_separated(distance, message):
    with pytest.warns(UserWarning, match=message):
        explode_geodataframe(_two(box(0, 0, 4, 4), box(1, 0, 5, 4)), distance=distance, max_iter=1)


def test_warns_when_gap_is_not_reached():
    with pytest.warns(UserWarning, match="closer than distance"):
        explode_geodataframe(_two(box(0, 0, 4, 4), box(4.1, 0, 8.1, 4)), distance=2.0, max_iter=1)


def test_negative_distance_raises():
    with pytest.raises(ValueError, match="distance must be 0 or more"):
        explode_geodataframe(_two(box(0, 0, 1, 1), box(1, 0, 2, 1)), distance=-1.0)


def test_bodies_with_the_same_centroid_reach_the_full_gap():
    result = explode_geodataframe(_two(box(0, 2, 10, 6), box(3, 0, 7, 8)), distance=0.5, max_iter=1500)
    assert result.geometry.iloc[0].distance(result.geometry.iloc[1]) >= 0.49
