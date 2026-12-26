"""A compaction leaves every outline on its side: no region covers land that its border does not cross."""

import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, MultiPolygon, box

from carto_flow import compact_coverage
from carto_flow._map import view
from carto_flow.compaction.mesh import mesh_from_rings, resample_arcs
from carto_flow.compaction.sweep import Outlines, winding

gpd = pytest.importorskip("geopandas")


def _overlap(geometries):
    """Area that two parts of the geometries share."""
    parts = shapely.get_parts(np.asarray(geometries, dtype=object))
    i, j = shapely.STRtree(parts).query(parts, predicate="intersects")
    return float(shapely.area(shapely.intersection(parts[i[i < j]], parts[j[i < j]])).sum())


@pytest.mark.parametrize("projection", [None, "sphere"])
@pytest.mark.parametrize("owner", ["same region", "other region"])
def test_an_island_in_a_narrow_bay_is_not_covered(projection, owner):
    # the coast is detailed, so it is resampled, and the pieces are much longer than the bay is wide
    mainland = shapely.segmentize(box(0, 0, 10, 10).difference(box(5.13, 9.9, 5.23, 10)), 0.05)
    island = box(5.16, 9.93, 5.20, 9.97)
    geometries = [MultiPolygon([mainland, island])] if owner == "same region" else [mainland, island]
    gdf = gpd.GeoDataFrame(geometry=geometries, crs=None if projection is None else "EPSG:4326")

    result = compact_coverage(gdf, projection=projection)

    for polygons in (result.to_geodataframe().geometry.values, view(result._map)):
        assert shapely.is_valid(np.asarray(polygons)).all()
        assert _overlap(polygons) == 0


def test_winding():
    square = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]])
    points = np.array([[1.0, 1.0], [3.0, 1.0], [2.0, 1.0], [0.0, 0.0]])  # inside, outside, on an edge, on a corner
    assert winding(points, square).tolist() == [1, 0, 0, 0]
    assert winding(points, square[::-1]).tolist() == [-1, 0, 0, 0]


def test_a_chord_is_divided_where_it_would_pass_over_another_outline():
    P = np.array([[0.0, 0.0], [4.0, 0.0], [5.0, -2.0], [6.0, 0.0], [10.0, 0.0]])
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    t = np.empty(0)  # one chord from end to end
    bay = Outlines(np.array([[5.0, -0.5]]), np.array([1]), np.empty(0, dtype=int))

    out = bay.refine(P, s, t, own=0)

    chain = np.column_stack([np.interp([0, *out, s[-1]], s, P[:, 0]), np.interp([0, *out, s[-1]], s, P[:, 1])])
    assert not winding(bay.points, np.vstack([P, chain[::-1]])).any()
    # a point of the polyline's own outline does not divide it
    assert bay.refine(P, s, t, own=1) is t


def test_resampling_after_a_topology_change_does_not_cross_outlines():
    # a narrow bent inlet: equal pieces much longer than it is wide would cross its two shores
    inlet = LineString([(10, 4), (6, 4.2), (4, 6), (4, 8)]).buffer(0.1, cap_style="flat", join_style="mitre")
    land = shapely.segmentize(shapely.orient_polygons(box(0, 0, 10, 10).difference(inlet)), 0.25)
    X = np.array(land.exterior.coords)[:-1]
    mesh, _ = mesh_from_rings(X, [(0, 0, np.arange(len(X)))], 1, 1.5, [])

    out, _, _ = resample_arcs(mesh, mesh.X.copy(), np.ones(len(mesh.X), bool))

    assert len(out.X) < len(mesh.X)
    assert shapely.Polygon(out.X[out.rings[0][2]]).is_valid


def test_resampling_after_a_topology_change_keeps_an_island_in_its_bay():
    land = shapely.segmentize(shapely.orient_polygons(box(0, 0, 10, 10).difference(box(4.9, 9, 5.1, 10))), 0.05)
    island = box(4.95, 9.5, 5.05, 9.6)
    X = np.vstack([np.array(land.exterior.coords)[:-1], np.array(island.exterior.coords)[:-1]])
    n = len(X) - 4
    rings = [(0, 0, np.arange(n)), (1, 1, np.arange(n, n + 4))]
    mesh, _ = mesh_from_rings(X, rings, 2, 1.0, [])

    out, _, _ = resample_arcs(mesh, mesh.X.copy(), np.ones(len(mesh.X), bool))

    coast = shapely.Polygon(out.X[out.rings[0][2]])
    assert len(out.X) < len(mesh.X)
    assert coast.is_valid
    assert not coast.intersects(shapely.Polygon(out.X[out.rings[1][2]]))
