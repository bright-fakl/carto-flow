"""``split`` with parts arranged like given points, and in slices around the centroid."""

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import GeometryCollection, LinearRing, box

from carto_flow.proportional_cartogram import partition_geometries, shrink, split
from carto_flow.proportional_cartogram._wedge import _Wedge
from carto_flow.proportional_cartogram.splitting import _polygons_of, _sector

SQUARE = shapely.box(0, 0, 10, 10)
# Points of a 3 x 3 grid, row by row from the bottom left
GRID = np.array([(x, y) for y in (1, 5, 9) for x in (1, 5, 9)], dtype=float)


def _centers(parts):
    return np.array([part.centroid.coords[0] for part in parts])


def _check_cover(parts, geom, fractions):
    np.testing.assert_allclose([p.area for p in parts], np.array(fractions) * geom.area, rtol=1e-3, atol=1e-9)
    assert shapely.union_all(parts).symmetric_difference(geom).area < 1e-6 * geom.area


def test_treemap_keeps_the_arrangement():
    fractions = [1 / 9] * 9
    parts = split(SQUARE, fractions, strategy="treemap", positions=GRID)
    _check_cover(parts, SQUARE, fractions)
    centers = _centers(parts)
    for i in range(9):
        for j in range(9):
            if GRID[j, 0] - GRID[i, 0] > 4:  # two columns apart
                assert centers[j, 0] > centers[i, 0]
    assert centers[6:, 1].mean() > centers[:3, 1].mean()


@pytest.mark.parametrize("strategy", ["treemap", "radial"])
def test_order_of_the_rows_does_not_matter(strategy):
    fractions = np.arange(1, 10) / 45
    order = np.random.default_rng(0).permutation(9)
    parts = split(SQUARE, list(fractions), strategy=strategy, positions=GRID)
    shuffled = split(SQUARE, list(fractions[order]), strategy=strategy, positions=GRID[order])
    np.testing.assert_allclose(_centers(shuffled), _centers(parts)[order], atol=0.05)


@pytest.mark.parametrize(
    "geom",
    [
        SQUARE,
        shapely.Polygon([(0, 0), (10, 0), (10, 10), (8, 10), (8, 2), (2, 2), (2, 10), (0, 10)]),
        shapely.MultiPolygon([shapely.box(0, 0, 3, 3), shapely.box(7, 0, 10, 8)]),
        shapely.Polygon(SQUARE.exterior, [shapely.box(3, 3, 7, 7).exterior]),
    ],
)
def test_radial_areas(geom):
    fractions = [0.7, 0.1, 0.0, 0.15, 0.05]
    parts = split(geom, fractions, strategy="radial")
    assert parts[2].area == 0 and not parts[2].is_empty
    _check_cover([p for p in parts if p.area > 0], geom, [f for f in fractions if f > 0])


def test_radial_order_is_clockwise_from_twelve():
    parts = split(SQUARE, [0.25] * 4, strategy="radial")
    np.testing.assert_array_equal(np.sign(_centers(parts) - 5), [(1, 1), (1, -1), (-1, -1), (-1, 1)])


def test_radial_slices_point_toward_their_positions():
    positions = [(1, 5), (5, 9), (9, 5), (5, 1)]
    parts = split(SQUARE, [0.25] * 4, strategy="radial", positions=shapely.points(positions))
    np.testing.assert_array_equal(np.sign(np.round(_centers(parts) - 5, 3)), [(-1, 0), (0, 1), (1, 0), (0, -1)])


HOLED = shapely.Polygon(SQUARE.exterior, [shapely.box(4, 4, 6, 6).exterior])
CONCAVE = shapely.Polygon([(0, 0), (10, 0), (10, 10), (8, 10), (8, 2), (2, 2), (2, 10), (0, 10)])


@pytest.mark.parametrize("first_cut", ["angle", "ring"])
@pytest.mark.parametrize("cuts", ["shape", "alternate", "positions"])
@pytest.mark.parametrize("geom", [SQUARE, HOLED, CONCAVE])
def test_radial_treemap_areas(geom, cuts, first_cut):
    fractions = [0.4, 0.1, 0.0, 0.2, 0.25, 0.05]
    options = {"positions": GRID[:6]} if cuts == "positions" else {}
    parts = split(geom, fractions, strategy="radial_treemap", cuts=cuts, first_cut=first_cut, **options)
    assert parts[2].area == 0 and not parts[2].is_empty
    _check_cover([p for p in parts if p.area > 0], geom, [f for f in fractions if f > 0])


def test_radial_treemap_first_cut():
    core, ring = split(SQUARE, [0.25, 0.75], strategy="radial_treemap", first_cut="ring")
    assert core.symmetric_difference(shapely.box(2.5, 2.5, 7.5, 7.5)).area < 1e-3
    assert len(ring.interiors) == 1
    right, left = split(SQUARE, [0.5, 0.5], strategy="radial_treemap")
    assert right.centroid.x > 5 > left.centroid.x


def test_radial_treemap_puts_the_parts_nearer_the_center_inside():
    positions = [(9, 5), (5, 5), (1, 5)]
    parts = split(SQUARE, [0.3, 0.4, 0.3], strategy="radial_treemap", first_cut="ring", positions=positions)
    center = shapely.Point(5, 5)
    assert parts[1].contains(center)
    assert parts[0].centroid.x > 5 > parts[2].centroid.x


def test_single_fraction_with_positions():
    first, second = split(SQUARE, 0.3, strategy="treemap", positions=[(9, 5), (1, 5)])
    assert first.centroid.x > second.centroid.x
    assert first.area == pytest.approx(30, rel=1e-3)


@pytest.mark.parametrize(
    "options, message",
    [
        ({"positions": GRID[:2]}, "positions needs"),
        ({"strategy": "treemap", "positions": GRID}, "one point for each"),
        ({"strategy": "treemap", "positions": GRID[:2], "treemap_reference": [0.5, 0.5]}, "give one of them"),
        ({"strategy": "pie"}, "strategy must be"),
        ({"strategy": "radial_treemap", "cuts": "positions"}, "needs positions"),
        ({"strategy": "radial_treemap", "cuts": "random"}, "cuts must be"),
        ({"strategy": "radial_treemap", "first_cut": "line"}, "first_cut must be"),
    ],
)
def test_wrong_input(options, message):
    with pytest.raises(ValueError, match=message):
        split(SQUARE, [0.5, 0.5], **options)


def test_partition_geometries_radial():
    gdf = gpd.GeoDataFrame({"a": [1.0, 3.0], "b": [1.0, 1.0]}, geometry=[SQUARE, shapely.box(10, 0, 20, 10)])
    result = partition_geometries(gdf, ["a", "b"], method="split", strategy="radial", normalization="row")
    np.testing.assert_allclose(result["geometry_a"].area, [50, 75], rtol=1e-3)


def test_partition_geometries_radial_treemap():
    gdf = gpd.GeoDataFrame({"a": [1.0, 3.0], "b": [1.0, 1.0]}, geometry=[SQUARE, shapely.box(10, 0, 20, 10)])
    result = partition_geometries(
        gdf, ["a", "b"], method="split", strategy="radial_treemap", first_cut="ring", normalization="row"
    )
    np.testing.assert_allclose(result["geometry_a"].area, [50, 75], rtol=1e-3)
    assert len(result["geometry_b"].iloc[0].interiors) == 1


@pytest.mark.parametrize("strategy", ["sequential", "treemap", "radial", "radial_treemap"])
def test_one_share_in_a_list(strategy):
    square = shapely.box(0, 0, 10, 10)
    (whole,) = split(square, [1.0], strategy=strategy)
    assert whole.equals(square)
    parts = split(square, [0.3], strategy=strategy)
    assert [part.area for part in parts] == pytest.approx([30, 70], rel=1e-2)


def test_one_share_with_its_position():
    square = shapely.box(0, 0, 10, 10)
    (whole,) = split(square, [1.0], strategy="treemap", positions=[(1, 1)])
    assert whole.equals(square)


@pytest.mark.parametrize("fractions", [[0.6, 0.4, 0, 0], [0, 0, 0.6, 0.4], [0.5, 0, 0, 0.5], [0, 0, 0, 1]])
@pytest.mark.parametrize("strategy", ["sequential", "treemap", "radial", "radial_treemap"])
def test_zero_shares(strategy, fractions):
    square = shapely.box(0, 0, 10, 10)
    parts = split(square, fractions, strategy=strategy)
    assert [part.area for part in parts] == pytest.approx([100 * f for f in fractions], abs=0.5)


def test_radial_treemap_does_not_depend_on_where_the_vertices_are():
    shape = shapely.Polygon([(0, 0), (30, 0), (30, 4), (12, 6), (10, 20), (0, 18)])
    # many more vertices on one side than elsewhere
    ring = list(shape.exterior.coords)
    dense = shapely.Polygon(list(shapely.segmentize(shapely.LineString(ring[:2]), 0.1).coords) + ring[2:-1])
    fractions = [0.25, 0.2, 0.2, 0.15, 0.1, 0.1]
    parts, others = (split(g, fractions, strategy="radial_treemap") for g in (shape, dense))
    for part, other in zip(parts, others, strict=True):
        assert part.symmetric_difference(other).area < 1e-3 * shape.area


def test_wedge_area_matches_the_intersection_with_a_sector():
    shape = shapely.MultiPolygon([
        shapely.Polygon([(0, 0), (10, 0), (10, 10), (0, 10)], [[(2, 2), (4, 2), (4, 6)]]),
        shapely.Polygon([(12, -3), (15, -3), (13, 8)]),
    ])
    # a center inside, one in a hole and one outside the shape
    for center in ((6.0, 5.0), (3.5, 3.0), (20.0, 20.0)):
        wedge = _Wedge(shape, np.array(center))
        for start, span in ((-6.0, 0.3), (-1.0, 2.5), (0.5, 4.0), (3.0, 2 * np.pi)):
            sector = _sector(np.array(center), 100.0, start, start + span)
            assert wedge.area(start, start + span) == pytest.approx(shape.intersection(sector).area, abs=1e-9)


def test_slivers_of_rounding_are_dropped():
    square = shapely.box(0, 0, 10, 10)
    sliver = shapely.Polygon([(100, 0), (100.001, 0), (100, 1e-9)])
    assert _polygons_of(shapely.MultiPolygon([square, sliver])).equals(square)


@pytest.mark.parametrize("share", [0.002, 0.0005, 0.0002])
def test_thin_ring_on_a_detailed_outline(share):
    # a coastline with teeth finer than the simplification of a ring cut
    teeth = [(x, 100 + (x % 2) * 0.05) for x in range(100, -1, -1)]
    shape = shapely.Polygon([(0, 0), (100, 0), *teeth])
    inner, ring = split(shape, [1 - share, share], strategy="radial_treemap", first_cut="ring")
    assert ring.area == pytest.approx(share * shape.area, rel=1e-3)
    assert inner.area == pytest.approx((1 - share) * shape.area, rel=1e-3)


@pytest.mark.parametrize(
    "collection",
    [
        GeometryCollection([box(0, 0, 2, 2), box(3, 0, 4, 1), LinearRing([(0, 0), (1, 0), (0, 0), (0, 0)])]),
        GeometryCollection([shapely.MultiPolygon([box(0, 0, 2, 2)]), GeometryCollection([box(3, 0, 4, 1)])]),
    ],
    ids=["with a ring", "nested"],
)
@pytest.mark.parametrize(
    "divide",
    [
        split,
        lambda g, f: split(g, f, strategy="treemap", positions=[(1, 1), (3.5, 0.5)]),
        lambda g, f: split(g, f, strategy="radial"),
        shrink,
    ],
    ids=["sequential", "positions", "radial", "shrink"],
)
def test_the_polygons_of_a_geometry_collection_are_divided(collection, divide):
    parts = divide(collection, [0.5, 0.5])

    assert [part.area for part in parts] == pytest.approx([2.5, 2.5], rel=0.01)
    assert all(part.geom_type in ("Polygon", "MultiPolygon") for part in parts)
