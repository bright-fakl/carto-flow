"""Tests for compact_coverage(..., merge_parts=...)."""

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import MultiPolygon, Point, Polygon, box

from carto_flow import compact_coverage
from carto_flow._map import read_polygons
from carto_flow.compaction.engine import compact
from carto_flow.compaction.merge import Contact, parse_contact, start_islands
from carto_flow.compaction.mesh import build_mesh, resample_arcs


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
    # specks below the floor, which is the square of the width 25
    geometry = MultiPolygon([box(0, 0, 1000, 1000), box(1001, 40, 1008, 48), box(1100, 40, 1107, 48)])
    result = run(geometry)
    check(result, [geometry])
    parts = shapely.get_parts(result[0])
    assert len(parts) == 2  # the near island is gone, the far one stays
    assert sorted(p.area for p in parts)[0] == pytest.approx(56)


def test_merged_parts_are_one_landmass_and_keep_their_anchors():
    geometry = squares(2)
    result = compact(read_polygons([geometry]), np.array([geometry.area]), 0.3, 30.0, 1.0, 0.05, False, 0.0,
                     merge=parse_contact(True))  # fmt: skip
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


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (False, None),
        (np.False_, None),
        (True, Contact(fraction=0.025)),
        (np.True_, Contact(fraction=0.025)),
        (0.05, Contact(fraction=0.05)),
        (np.float32(0.5), Contact(fraction=0.5)),
        ("10 km", Contact(distance=10_000)),
        (" 1.5km", Contact(distance=1_500)),
        ("500 m", Contact(distance=500)),
    ],
)
def test_contact_distance(value, expected):
    assert parse_contact(value) == expected


@pytest.mark.parametrize("value", [1, 1.0, 10_000, 0, -0.1, float("nan"), float("inf")])
def test_contact_distance_out_of_range(value):
    with pytest.raises(ValueError, match='such as "10 km"'):
        parse_contact(value)


@pytest.mark.parametrize("value", ["10", "10 miles", "km", "0 km", "-1 km", "1e999 km", "10 KM"])
def test_contact_distance_unreadable(value):
    with pytest.raises(ValueError, match="merge_parts"):
        parse_contact(value)


def test_a_distance_and_a_fraction_of_the_same_size_give_the_same_result():
    # squares 6 apart in meters; the region has an area of 20,000
    geometry = squares(6)
    fraction = run(geometry, merge=0.05)
    distance = run(geometry, merge=f"{0.05 * np.sqrt(20_000)} m")
    assert shapely.equals_exact(fraction[0], distance[0], 0)


@pytest.mark.parametrize("merge", ["0.5 m", 0.001])
def test_parts_farther_apart_than_the_contact_distance_stay(merge):
    assert len(shapely.get_parts(run(squares(6), merge=merge)[0])) == 2
    assert len(shapely.get_parts(run(squares(6), merge=0.05)[0])) == 1


def test_the_distance_is_converted_to_the_units_of_the_coordinates(monkeypatch):
    seen = []

    def spy(*args, **kwargs):
        seen.append(kwargs["merge"])
        return compact(*args, **kwargs)

    monkeypatch.setattr("carto_flow.compaction.api.compact", spy)
    # US survey feet
    compact_coverage(frame(squares(6), crs="EPSG:2227"), merge_parts="3 m", projection=None)
    assert seen[0].distance == pytest.approx(3 * 3937 / 1200)


@pytest.mark.parametrize(("crs", "projection"), [(None, "auto"), ("EPSG:4326", None)])
def test_a_distance_needs_a_unit_of_length(crs, projection):
    regions = frame(box(0, 0, 1, 1), crs=crs)
    with pytest.raises(ValueError, match="unit of length"):
        compact_coverage(regions, merge_parts="10 km", projection=projection)


def test_a_distance_on_the_sphere():
    regions = frame(MultiPolygon([box(0, 0, 4, 4), box(4.05, 0, 8, 4)]), crs="EPSG:4326")
    regions = regions.set_geometry(regions.segmentize(0.5))
    for merge, count in (("10 km", 1), ("1 km", 2)):
        result = compact_coverage(regions, projection="sphere", merge_parts=merge).to_geodataframe()
        assert len(shapely.get_parts(result.geometry.iloc[0])) == count


@pytest.mark.parametrize("value", [None, [1]])
def test_contact_distance_of_another_type(value):
    with pytest.raises(TypeError, match="merge_parts"):
        parse_contact(value)


def mainland_and_islands(*corners, size=20, other=()):
    """A square of 1000 and small square islands at the given lower left corners."""
    islands = [box(x, y, x + size, y + size) for x, y in corners]
    return [MultiPolygon([box(0, 0, 1000, 1000), *islands]), *other]


def test_islands_within_the_contact_distance_join():
    # a chain of three, far from the mainland: each gap is within the distance, the ends are not
    geometries = mainland_and_islands((1500, 0), (1550, 0), (1600, 0))
    result = run(*geometries, merge="40 m")
    check(result, geometries)
    assert len(shapely.get_parts(result[0])) == 2
    assert len(shapely.get_parts(run(*geometries, merge="10 m")[0])) == 4


def test_joined_islands_of_one_percent_become_a_part():
    geometries = mainland_and_islands(*[(1500 + 90 * k, 0) for k in range(6)], size=60)
    result = run(*geometries, merge="40 m")
    check(result, geometries)
    assert len(shapely.get_parts(result[0])) == 2


def test_islands_are_not_joined_across_other_land():
    wall = box(1530, -200, 1540, 200)
    geometries = mainland_and_islands((1500, 0), (1550, 0), other=[wall])
    result = run(*geometries, merge="40 m")
    check(result, geometries)
    assert len(shapely.get_parts(result[0])) == 3


def test_an_absorbed_island_does_not_lead_to_farther_ones():
    # the first island is within the distance of the mainland, the second within the distance of the first only
    geometries = mainland_and_islands((1030, 0), (1080, 0))
    result = run(*geometries, merge="40 m")
    check(result, geometries)
    assert len(shapely.get_parts(result[0])) == 2


def test_an_island_behind_other_land_is_not_absorbed():
    wall = box(1010, -200, 1020, 200)
    geometries = mainland_and_islands((1030, 0), other=[wall])
    result = run(*geometries, merge="40 m")
    check(result, geometries)
    assert len(shapely.get_parts(result[0])) == 2


def test_a_bridge_is_as_wide_as_a_collapsed_arm():
    # specks of 2 by 2, a gap of 30: the collapsed width is 25
    geometries = mainland_and_islands((1500, 0), (1532, 0), size=2)
    result = run(*geometries, merge="40 m")
    check(result, geometries)
    island = min(shapely.get_parts(result[0]), key=lambda p: p.area)
    assert island.area > 25 * 30


def test_a_curved_string_of_islands_is_joined_along_itself():
    angles = np.linspace(0, np.pi, 9)
    geometries = mainland_and_islands(*[(1800 + 200 * np.cos(a), 200 * np.sin(a)) for a in angles])
    area = geometries[0].area
    collapsed = 0.025 * np.sqrt(area)
    widths, lengths = np.array([70.0]), np.array([3 * collapsed])
    bridged, absorbed = start_islands(
        geometries, widths, np.array([collapsed]), lengths, np.array([False]), None, collapsed**2
    )
    assert not absorbed
    chain = min(shapely.get_parts(bridged[0]), key=lambda p: p.area)
    assert len(shapely.get_parts(bridged[0])) == 2
    assert chain.area < 0.3 * chain.convex_hull.area
    check(run(*geometries, merge="70 m"), geometries)


def test_islands_on_the_sphere():
    # islands 6 km apart from each other, the first 6 km from the mainland
    islands = [box(4.05, 0, 4.15, 0.1), box(4.2, 0, 4.3, 0.1), box(4.35, 0, 4.45, 0.1)]
    regions = frame(MultiPolygon([box(0, 0, 4, 4), *islands]), crs="EPSG:4326")
    regions = regions.set_geometry(regions.segmentize(0.02))
    result = compact_coverage(regions, projection="sphere", merge_parts="10 km").to_geodataframe()
    assert result.geometry.is_valid.all()
    # the first island is absorbed; the two others, 22 km and more from the mainland, join each other
    assert len(shapely.get_parts(result.geometry.iloc[0])) == 2


def test_small_parts_are_removed_after_they_have_merged_and_joined():
    # three specks of 400 join to a shape above the limit, which stays; the lone speck is removed
    geometries = mainland_and_islands((1500, 0), (1530, 0), (1560, 0), (1500, 500))
    merged = run(*geometries, merge="40 m", min_part_area="1000 m2")
    check(merged, geometries)
    assert len(shapely.get_parts(merged[0])) == 2
    removed = run(*geometries, merge=False, min_part_area="1000 m2")
    check(removed, geometries)
    assert len(shapely.get_parts(removed[0])) == 1


def test_parts_that_have_merged_count_with_their_joint_area():
    geometry = MultiPolygon([box(0, 0, 1000, 1000), box(1500, 0, 1100 + 500, 100), box(1602, 0, 1702, 100)])
    two = run(geometry, merge=True, min_part_area="15000 m2")
    check(two, [geometry])
    assert len(shapely.get_parts(two[0])) == 2
    assert len(shapely.get_parts(run(geometry, merge=False, min_part_area="15000 m2")[0])) == 1


def test_small_parts_are_removed_on_the_sphere():
    islands = [box(5, 0, 5.02, 0.02), box(6, 0, 6.5, 0.5)]
    regions = frame(MultiPolygon([box(0, 0, 4, 4), *islands]), box(0, 4, 4, 8), crs="EPSG:4326")
    regions = regions.set_geometry(regions.segmentize(0.1))
    result = compact_coverage(regions, projection="sphere", min_part_area="100 km2")
    assert np.nanmax(np.abs(result.area_error_pct)) < 0.5
    assert [len(shapely.get_parts(g)) for g in result.to_geodataframe().geometry] == [2, 1]


def test_a_small_part_keeps_its_vertices_after_a_topology_change():
    # the two squares merge, after which every arc is divided again; the small far square is meshed
    geometry = MultiPolygon([box(0, 0, 1000, 1000), box(1002, 0, 2002, 1000), box(3000, 0, 3040, 40)])
    result = run(geometry)
    small = min(shapely.get_parts(result[0]), key=lambda p: p.area)
    assert len(small.exterior.coords) - 1 >= 24
    assert small.area == pytest.approx(1600, rel=0.02)


def test_a_region_that_shrinks_away_does_not_refine_its_arcs():
    mesh = build_mesh(read_polygons([box(0, 0, 1000, 1000), box(1000, 0, 1040, 40)]))
    kept, *_ = resample_arcs(mesh, mesh.X, mesh.outline)
    shrinking, *_ = resample_arcs(mesh, mesh.X, mesh.outline, vanishing=np.array([False, True]))
    size = lambda m: next(len(ids) for region, _, ids in m.rings if region == 1)
    assert size(kept) >= 24 > size(shrinking)
