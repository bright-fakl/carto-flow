"""``region_by``: regions given as several rows (pieces)."""

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import box

from carto_flow.geo_utils.contiguity import repair_contiguity
from carto_flow.voronoi_cartogram import RasterBackend, VoronoiCartogram, VoronoiOptions, create_voronoi_cartogram

BACKEND = RasterBackend(resolution=80)
OPTIONS = VoronoiOptions(n_iter=40)


def pieces():
    """Four regions on a 3 x 3 board of squares; region ``a`` has a second piece off to the right."""
    rows = [("a", 0, 0, 3.0, "north"), ("b", 1, 0, 1.0, "north"), ("c", 0, 1, 1.0, "south"), ("d", 1, 1, 1.0, "south")]
    rows += [("a", 2, 1, 2.0, "north")]
    return gpd.GeoDataFrame(
        {"region": [r[0] for r in rows], "w": [r[3] for r in rows], "group": [r[4] for r in rows]},
        geometry=[box(r[1], r[2], r[1] + 1, r[2] + 1) for r in rows],
    )


def test_rows_stay_the_units_and_regions_are_their_union():
    gdf = pieces()
    result = create_voronoi_cartogram(gdf, weights="w", region_by="region", backend=BACKEND, options=OPTIONS)
    assert len(result.cells) == len(gdf) and len(result.area_errors) == len(gdf)
    regions = result.to_regions()
    assert list(regions.index) == ["a", "b", "c", "d"]
    assert regions.loc["a", "n_rows"] == 2 and regions.loc["a", "weight"] == 5.0
    assert shapely.equals(regions.geometry["a"], shapely.union_all([result.cells[0], result.cells[4]]))
    assert regions.loc["a", "area"] == pytest.approx(result.cells[0].area + result.cells[4].area)
    assert regions.loc["a", "target_area"] == pytest.approx(regions["target_area"].sum() * 5 / 8)
    assert abs(regions.area_error_pct).max() < 5


def test_without_region_by_nothing_changes():
    gdf = pieces()
    plain = create_voronoi_cartogram(gdf, weights="w", backend=BACKEND, options=OPTIONS)
    split = create_voronoi_cartogram(gdf, weights="w", region_by="region", backend=BACKEND, options=OPTIONS)
    assert all(shapely.equals(a, b) for a, b in zip(plain.cells, split.cells, strict=True))
    assert np.allclose(plain.area_errors, split.area_errors)
    with pytest.raises(ValueError, match="region_by"):
        plain.to_regions()


def test_landmark_goes_with_the_row_that_contains_it():
    gdf = pieces()
    marks = gpd.GeoDataFrame({"k": [0, 1]}, geometry=[shapely.Point(0.5, 0.5), shapely.Point(2.5, 1.5)])
    result = create_voronoi_cartogram(
        gdf, weights="w", region_by="region", landmarks=marks, backend=BACKEND, options=OPTIONS
    )
    assert result.cells[0].intersects(result.landmarks.geometry[0])
    assert result.cells[4].intersects(result.landmarks.geometry[1])
    assert not result.cells[0].intersects(result.landmarks.geometry[1])


def test_region_must_be_in_one_group():
    gdf = pieces()
    gdf.loc[4, "group"] = "south"
    with pytest.raises(ValueError, match=r"one group.*\['a'\]"):
        create_voronoi_cartogram(gdf, region_by="region", group_by="group", backend=BACKEND, options=OPTIONS)
    with pytest.raises(ValueError, match="not found"):
        create_voronoi_cartogram(gdf, region_by="nope", backend=BACKEND, options=OPTIONS)


def test_sphere_is_not_supported():
    gdf = pieces().set_crs(4326)
    with pytest.raises(ValueError, match="region_by"):
        create_voronoi_cartogram(gdf, region_by="region", projection="sphere")


def test_contiguity_repair_counts_pieces_of_a_region_as_connected():
    # four cells in a row; rows 0 and 2 are the pieces of one region of group "g"; rows 1 and 3 are the pieces of a region of group "h"
    cells = [box(i, 0, i + 1, 1) for i in range(4)]
    groups = ["g", "h", "g", "h"]
    slot_of, left = repair_contiguity(cells, groups)
    assert list(slot_of) != [0, 1, 2, 3] and not left
    slot_of, left = repair_contiguity(cells, groups, regions=["x", "y", "x", "y"])
    assert list(slot_of) == [0, 1, 2, 3] and not left


def test_group_by_with_region_by_runs_the_repair_and_saves(tmp_path):
    from carto_flow.voronoi_cartogram import TopologyRepair

    gdf = pieces()
    result = create_voronoi_cartogram(
        gdf,
        region_by="region",
        group_by="group",
        backend=BACKEND,
        options=VoronoiOptions(n_iter=20, fix_topology=TopologyRepair(adjacency=False, orientation=False)),
    )
    assert len(result.to_regions()) == 4
    report = result.repair_topology("group")
    assert report.after.n_discontiguous_groups == 0
    path = tmp_path / "r.json"
    result.save(path)
    loaded = VoronoiCartogram.load(path)
    assert loaded.to_regions().equals(result.to_regions())
    assert loaded.to_geodataframe().shape == result.to_geodataframe().shape
