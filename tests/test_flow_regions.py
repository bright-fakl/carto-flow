"""The state of a flow morph in the plane on the internal map (carto_flow.flow_cartogram._regions)."""

import numpy as np
import pytest
import shapely
from shapely.geometry import MultiPolygon, Point, Polygon, box

from carto_flow._map import read_polygons, view
from carto_flow.flow_cartogram._regions import PlaneRegions
from carto_flow.flow_cartogram.density import compute_density_field_from_geometries
from carto_flow.flow_cartogram.grid import Grid
from carto_flow.flow_cartogram.validity import InsertionRound, RemovalRound

# clockwise and counter-clockwise outlines, a repeated vertex, a hole, two parts and a region collapsed to a point
REGIONS = [
    Polygon([(0, 0), (0, 4), (4, 4), (4, 4), (4, 0)]),
    Polygon([(4, 0), (8, 0), (8, 4), (4, 4)], holes=[[(5, 1), (7, 1), (7, 3), (5, 3)]]),
    MultiPolygon([box(8, 0, 12, 4), box(14, 0, 16, 2)]),
    MultiPolygon([box(5, 1, 7, 3)]),
    Polygon([(20, 1)] * 4),
]


def _same(a, b):
    return [(g.geom_type, shapely.get_coordinates(g).tolist()) for g in a] == [
        (g.geom_type, shapely.get_coordinates(g).tolist()) for g in b
    ]


def test_polygons_have_the_vertices_of_the_input():
    assert _same(PlaneRegions(REGIONS).geometries(), REGIONS)
    assert _same(view(read_polygons(REGIONS)), REGIONS)


def test_shared_points_are_one_point_and_rings_have_their_region_on_the_left():
    map_ = read_polygons(REGIONS)
    assert len(map_.points) == len(np.unique(shapely.get_coordinates(np.array(REGIONS, dtype=object)), axis=0))
    np.testing.assert_allclose(map_.areas(), shapely.area(np.array(REGIONS, dtype=object)))


@pytest.mark.parametrize("geometry", [Point(0, 0), shapely.LineString([(0, 0), (1, 1)])])
def test_only_polygons_are_read(geometry):
    with pytest.raises(ValueError, match=r"polygon|Polygon"):
        read_polygons([box(0, 0, 1, 1), geometry])


def test_density_and_areas_are_those_of_the_polygons():
    regions = PlaneRegions(REGIONS)
    regions.points = regions.points + np.random.default_rng(0).normal(0, 0.3, regions.points.shape)
    regions.invalidate_cache()
    polygons = regions.geometries()
    np.testing.assert_array_equal(regions.density_areas(), shapely.area(np.array(polygons, dtype=object)))
    np.testing.assert_allclose(regions.compute_areas(), regions.density_areas(), atol=1e-12)
    grid = Grid.from_bounds((-2, -2, 22, 8), size=64)
    values = np.array([1.0, 2.0, 3.0, 4.0, 0.0])
    rho, mask = regions.density(values, 0.1, grid)
    expected, expected_mask = compute_density_field_from_geometries(
        polygons, values, grid, 0.1, return_geometry_mask=True
    )
    np.testing.assert_allclose(rho, expected, rtol=1e-12)
    np.testing.assert_array_equal(mask, expected_mask)


def test_vertices_added_to_a_shared_edge_are_one_marked_point():
    squares = [box(0, 0, 1, 1), box(1, 0, 2, 1)]
    regions = PlaneRegions(squares)
    n_points = len(regions.points)
    shared = {(1.0, 0.0), (1.0, 1.0)}

    def insert(coords, fraction):
        """A round that splits both occurrences of the shared edge at *fraction* from its lower end."""
        offsets = regions.ring_offsets
        lefts = [
            i
            for i in range(len(coords) - 1)
            if i + 1 not in offsets[1:-1] and {tuple(coords[i]), tuple(coords[i + 1])} <= shared_edge
        ]
        lefts = np.array(lefts)
        t = np.where(coords[lefts, 1] < coords[lefts + 1, 1], fraction, 1 - fraction)
        new = lefts + 1 + np.arange(len(lefts))
        out = np.insert(coords, lefts + 1, coords[lefts] + t[:, None] * (coords[lefts + 1] - coords[lefts]), axis=0)
        new_offsets = offsets + np.searchsorted(lefts, offsets)
        return out, new_offsets, InsertionRound(new, lefts, t, 1)

    shared_edge = shared
    coords, offsets, first = insert(regions.coords, 0.5)
    regions.set_vertices(coords, offsets, [first])
    assert len(regions.points) == n_points + 1
    # a second point, between the input point and the first added one
    shared_edge = {(1.0, 0.0), (1.0, 0.5)}
    coords, offsets, second = insert(regions.coords, 0.5)
    regions.set_vertices(coords, offsets, [second])
    map_ = regions.map
    assert len(map_.points) == n_points + 2
    assert map_.added_at[map_.added].tolist() in ([0.5, 0.25], [0.5, 0.75])
    ends = {tuple(map_.points[i]) for i in np.concatenate([map_.added_from[map_.added], map_.added_to[map_.added]])}
    assert ends == shared  # both lie on the input edge
    np.testing.assert_allclose(map_.areas(), [1, 1])

    # removal of the second point leaves the first
    keep = np.flatnonzero(~np.all(regions.coords == (1.0, 0.25), axis=1))
    removed = np.flatnonzero(np.all(regions.coords == (1.0, 0.25), axis=1))
    offsets = regions.ring_offsets - np.searchsorted(removed, regions.ring_offsets)
    regions.set_vertices(regions.coords[keep], offsets, [RemovalRound(keep, 2)])
    assert len(regions.map.points) == n_points + 1
    assert regions.map.added_at[regions.map.added].tolist() == [0.5]
