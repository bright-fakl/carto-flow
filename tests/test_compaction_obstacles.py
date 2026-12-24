"""Fixed land that a compaction must not cross (``carto_flow.compaction.obstacles``)."""

import geopandas as gpd
import numpy as np
import shapely
from shapely.geometry import box

from carto_flow._map import read_polygons
from carto_flow.compaction.engine import compact
from carto_flow.compaction.obstacles import Obstacles


def test_outline_of_touching_polygons():
    """A border between two obstacles is not part of the outline."""
    obstacles = Obstacles([box(0, 0, 1, 1), box(1, 0, 2, 1)], 10.0)
    assert len(obstacles.polygons) == 1
    assert obstacles.polygons[0].area == 2
    assert len(obstacles.hits(np.array([[0.5, 0.5]]), np.array([[1.5, 0.5]]))) == 0
    assert obstacles.hits(np.array([[0.5, 0.5], [3.0, 3.0]]), np.array([[0.5, 1.5], [4.0, 4.0]])).tolist() == [0]


def test_near_pairs_number_outline_vertices_after_those_of_the_mesh():
    obstacles = Obstacles([box(2, 0, 3, 1)], 10.0)
    X = np.array([[0.0, 0.0], [1.9, 0.0], [1.9, 1.0]])
    p, a, b, fixed = obstacles.near_pairs(X, np.array([0, 1]), np.array([1, 2]), 0.5)
    assert len(p) > 0
    points = np.vstack([X, fixed])
    assert max(p.max(), a.max(), b.max()) == len(points) - 1
    assert (fixed[:, 0] >= 2).all()


def test_compaction_does_not_cross_an_obstacle():
    """Two squares that compaction rounds, between walls close to them."""
    regions = gpd.GeoDataFrame(geometry=[box(0, 0, 10, 10), box(10, 0, 20, 10)]).segmentize(1.0)
    walls = [box(-3, -3, 23, -0.05), box(-3, 10.05, 23, 13)]
    targets = shapely.area(regions.values)
    arguments = (targets, 0.8, 0.0, 1.0, 0.05, False, 0.0)
    free = compact(read_polygons(regions.values), *arguments).geometries
    blocked = compact(read_polygons(regions.values), *arguments, obstacles=Obstacles(walls, 0.5)).geometries
    wall = shapely.union_all(walls)
    assert shapely.union_all(free).intersection(wall).area > 0.1
    assert shapely.union_all(blocked).intersection(wall).area == 0
    np.testing.assert_allclose(shapely.area(blocked), targets, rtol=1e-3)
