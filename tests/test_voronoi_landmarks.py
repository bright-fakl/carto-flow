"""Landmarks in Voronoi cells."""

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import (
    LineString,
    box,
)

from carto_flow.voronoi_cartogram import create_voronoi_cartogram


def squares():
    cells = [shapely.segmentize(box(i, j, i + 1, j + 1), 0.1) for j in range(3) for i in range(3)]
    return gpd.GeoDataFrame({"v": [1.0, 3, 1, 3, 1, 3, 1, 3, 1]}, geometry=cells)


def landmarks(gdf, n=500):
    x0, y0, x1, y1 = gdf.total_bounds
    pts = shapely.points(np.random.default_rng(0).uniform((x0, y0), (x1, y1), (n, 2)))
    i, region = shapely.STRtree(gdf.geometry.values).query(pts, predicate="within")
    return gpd.GeoDataFrame({"region": region}, geometry=pts[i], index=i + 100), region


def holds(cells, region, points):
    return shapely.intersects(np.asarray(cells, dtype=object)[region], points.geometry.values).all()


def test_landmarks_end_in_their_cell_and_keep_orientation():
    gdf = squares()
    marks, region = landmarks(gdf)
    result = create_voronoi_cartogram(gdf, weights="v", landmarks={"marks": marks})
    out = result.landmarks["marks"]
    assert holds(result.cells, region, out) and out.index.equals(marks.index) and list(out.region) == list(region)
    for k in range(9):
        before, after = (
            shapely.get_coordinates(marks.geometry[region == k]),
            shapely.get_coordinates(out.geometry[region == k]),
        )
        a = (before - before.mean(0)) @ (1, 1j)
        b = (after - after.mean(0)) @ (1, 1j)
        assert abs(np.degrees(np.angle(np.vdot(a, b)))) < 20


def test_landmarks_enclave_island_sea_and_zero_weight():
    inner = box(3, 3, 6, 6)
    outer = box(0, 0, 10, 10).difference(inner)
    cells = [shapely.MultiPolygon([outer, box(-3, 0, -2, 1)]), inner, box(10, 0, 20, 10), box(20, 0, 30, 10)]
    gdf = gpd.GeoDataFrame({"v": [3.0, 1, 3, 0]}, geometry=[shapely.segmentize(g, 0.5) for g in cells])
    marks = gpd.GeoDataFrame(geometry=shapely.points([[1, 1], [4, 4], [15, 5], [25, 5], [-2.5, 0.5], [50, 50]]))
    result = create_voronoi_cartogram(gdf, weights="v", landmarks={"marks": marks})
    assert holds(result.cells, [0, 1, 2, 3, 0], result.landmarks["marks"].iloc[:5])
    assert result.landmarks["marks"].geometry.iloc[5] == marks.geometry.iloc[5]


def test_landmarks_follow_topology_repair():
    gdf = squares()
    marks, region = landmarks(gdf, 100)
    result = create_voronoi_cartogram(gdf, weights="v", landmarks={"marks": marks})
    repaired = result.repair_topology(orientation=True).cartogram
    assert holds(repaired.cells, region, repaired.landmarks["marks"])


def test_landmarks_must_be_points_or_polygons():
    lines = gpd.GeoDataFrame(geometry=[LineString([(0, 0), (1, 1)])])
    with pytest.raises(ValueError, match="points, polygons or multipolygons"):
        create_voronoi_cartogram(squares(), landmarks={"marks": lines})


def test_without_landmarks():
    assert create_voronoi_cartogram(squares()).landmarks is None


@pytest.mark.parametrize("premorph", [False, True])
@pytest.mark.parametrize("projection", [None, "sphere"])
def test_landmarks_on_a_collapsed_region_with_a_weight(premorph, projection):
    point = shapely.Polygon([(5, 15)] * 4)
    gdf = gpd.GeoDataFrame(
        {"w": [1.0, 2.0, 1.0]},
        geometry=[box(0, 0, 10, 10), box(10, 0, 20, 10), point],
        crs="EPSG:4326" if projection == "sphere" else None,
    )
    marks = gpd.GeoDataFrame(
        geometry=[shapely.Point(5, 15), shapely.Point(5, 15), box(4, 14, 6, 16), point, shapely.Point(5, 16)],
        crs=gdf.crs,
    )
    result = create_voronoi_cartogram(
        gdf, weights="w", landmarks={"m": marks}, projection=projection, premorph=premorph
    )
    out = result.landmarks["m"].geometry
    cell = result.cells[2]
    assert cell.area > 0
    assert cell.contains(out.iloc[0]) and out.iloc[1] == out.iloc[0]
    assert out.iloc[2].area > 0 and cell.buffer(1e-6).contains(out.iloc[2])
    assert cell.contains(out.iloc[3].representative_point())
    assert out.iloc[4] == marks.geometry.iloc[4]  # near the point but not on it: outside every region
