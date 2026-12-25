"""Validity of the bundled datasets, as loaded and after reprojection.

Geometry datasets are checked for self-intersections; tabular datasets are
checked for the columns, coverage, and value ranges their loaders promise.

A dataset that is valid in its own CRS can still become self-intersecting once
reprojected, because reprojection maps vertices and leaves the edges between
them straight. Both properties are checked here for every bundled dataset.

``ESRI:102003`` is deliberately not among the target CRSs: it is a US-centred
Albers projection, and applying it worldwide puts geometries far outside its
domain of validity, where self-intersections are a property of the projection
rather than of the data.
"""

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon

from carto_flow.data import load_world

# Equal-area CRSs with worldwide domains.
EQUAL_AREA_CRS = ["ESRI:54009", "EPSG:6933"]


def _load(name):
    import carto_flow.data as data

    loaders = {
        "world": data.load_world,
        "us_states": data.load_us_states,
        "cities": data.load_sample_cities,
        "census_state": lambda: data.load_us_census(level="state"),
        "census_state_all": lambda: data.load_us_census(level="state", contiguous_only=False),
        "census_state_simplified": lambda: data.load_us_census(level="state", simplify=2000),
        "census_district": lambda: data.load_us_census(level="congressional_district"),
        "census_district_all": lambda: data.load_us_census(level="congressional_district", contiguous_only=False),
        "census_district_simplified": lambda: data.load_us_census(level="congressional_district", simplify=2000),
        "census_county": lambda: data.load_us_census(level="county"),
        "census_county_all": lambda: data.load_us_census(level="county", contiguous_only=False),
        "census_county_simplified": lambda: data.load_us_census(level="county", simplify=2000),
    }
    return loaders[name]()


DATASETS = [
    "world",
    "us_states",
    "cities",
    "census_state",
    "census_state_all",
    "census_state_simplified",
    "census_district",
    "census_district_all",
    "census_district_simplified",
    "census_county",
    "census_county_all",
    "census_county_simplified",
]


def _needles(gdf, width=1.0, min_length=100.0):
    """Rows with a ring that comes within ``width`` meters of itself, at least ``min_length`` meters along the ring."""
    if gdf.crs.is_geographic:
        gdf = gdf.to_crs("EPSG:6933")
    rows = set()
    for row, geometry in enumerate(gdf.geometry):
        for ring in shapely.get_rings(shapely.get_parts(geometry)):
            points = shapely.get_coordinates(ring)
            starts, steps = points[:-1], np.diff(points, axis=0)
            lengths = np.hypot(*steps.T)
            along = np.concatenate([[0.0], np.cumsum(lengths)])
            segments = shapely.linestrings(np.stack([points[:-1], points[1:]], axis=1))
            tree = shapely.STRtree(segments)
            vertex, segment = tree.query(shapely.points(starts), predicate="dwithin", distance=width)
            position = shapely.line_locate_point(segments[segment], shapely.points(starts[vertex]))
            apart = np.abs(along[vertex] - (along[segment] + position))
            if np.any(np.minimum(apart, along[-1] - apart) >= min_length):
                rows.add(row)
    return sorted(rows)


def _invalid(gdf):
    """Return ``(index, reason)`` for every invalid geometry in ``gdf``."""
    return [(i, shapely.is_valid_reason(g)) for i, g in gdf.geometry.items() if not shapely.is_valid(g)]


@pytest.mark.parametrize("dataset", DATASETS)
def test_bundled_dataset_valid_as_loaded(dataset):
    gdf = _load(dataset)
    assert _invalid(gdf) == []


@pytest.mark.parametrize("crs", EQUAL_AREA_CRS)
@pytest.mark.parametrize("dataset", DATASETS)
def test_bundled_dataset_valid_after_equal_area_reprojection(dataset, crs):
    gdf = _load(dataset).to_crs(crs)
    assert _invalid(gdf) == []


def test_a_needle_is_found():
    """A square with a slot 0.1 m wide and 1 km deep, so that the check below cannot pass by finding nothing."""
    slot = [(5000.0, 0.0), (5000.0, 1000.0), (5000.1, 0.0)]
    needle = Polygon([(0, 0), *slot, (10000, 0), (10000, 10000), (0, 10000)])
    square = Polygon([(0, 0), (10000, 0), (10000, 10000), (0, 10000)])
    assert _needles(gpd.GeoDataFrame(geometry=[square, needle], crs="EPSG:6933")) == [1]


@pytest.mark.parametrize("dataset", [name for name in DATASETS if name != "cities"])
def test_bundled_dataset_has_no_needles(dataset):
    assert _needles(_load(dataset)) == []


@pytest.mark.parametrize("dataset", ["world", "us_states"])
def test_bundled_neighbors_share_their_borders(dataset):
    assert shapely.coverage_is_valid(_load(dataset).geometry.values)


def test_us_state_population_columns_and_coverage():
    import carto_flow.data as data

    df = data.load_us_state_population()
    assert list(df.columns) == ["year", "state_fips", "state_name", "state_abbr", "population"]
    assert df["population"].gt(0).all()
    assert not df.duplicated(subset=["year", "state_abbr"]).any()


def test_us_covid_weekly_columns_and_coverage():
    import carto_flow.data as data

    df = data.load_us_covid_weekly()
    assert list(df.columns) == ["week_ending", "state_name", "new_cases"]
    assert not df.isna().any().any()
    assert not df.duplicated(subset=["week_ending", "state_name"]).any()

    # Weekly counts are non-negative new cases, never the cumulative series.
    assert df["new_cases"].ge(0).all()

    # Every state appears in every week, so a pivot has no gaps.
    weekly = df.pivot(index="week_ending", columns="state_name", values="new_cases")
    assert not weekly.isna().any().any()

    # Weeks end on Sunday and stop when JHU stopped collecting.
    assert set(weekly.index.dayofweek) == {6}
    assert str(weekly.index.max().date()) == "2023-03-12"

    # The 50 states and DC join the census snapshot on its name column.
    census_names = set(data.load_us_census(contiguous_only=False)["State Name"])
    assert census_names - {"Puerto Rico"} <= set(weekly.columns)


def test_us_covid_weekly_total_matches_reported_us_total():
    """The summed series reproduces the ~104 million US confirmed cases JHU reported."""
    import carto_flow.data as data

    total = data.load_us_covid_weekly()["new_cases"].sum()
    assert 100e6 < total < 110e6


def test_us_president_2020_matches_the_official_totals_and_joins_the_census():
    import carto_flow.data as data

    df = data.load_us_president_2020()
    assert list(df.columns) == ["state_name", "state_abbr", "votes_dem", "votes_gop"]
    assert len(df) == 51
    assert not df.isna().any().any()
    assert not df["state_abbr"].duplicated().any()
    assert df["votes_dem"].gt(0).all()
    assert df["votes_gop"].gt(0).all()

    # The official national totals of the two candidates (FEC, Federal Elections 2020).
    assert (int(df["votes_dem"].sum()), int(df["votes_gop"].sum())) == (81_283_501, 74_223_975)

    # The 50 states and DC join the census snapshot on the abbreviation.
    census = data.load_us_census(contiguous_only=False)
    assert set(census["State Abbreviation"]) - {"PR"} == set(df["state_abbr"])


def test_world_union_after_equal_area_reprojection():
    """A study union over the reprojected world must not hit a GEOS topology error."""
    gdf = _load("world")
    gdf = gdf[(gdf["name"] != "Antarctica") & (gdf["pop_est"] > 0)].to_crs("ESRI:54009")
    union = gdf.geometry.union_all()
    assert union.is_valid
    assert union.area > 0


def test_world_repair_is_idempotent():
    """The shipped file is already repaired, so re-running the repair changes no shape.

    ``set_precision`` normalizes its output, so a second pass can reorder rings;
    the geometries are compared normalized for that reason.
    """
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    try:
        from build_world_snapshot import repair
    finally:
        sys.path.pop(0)

    gdf = _load("world")
    repaired = repair(gdf.geometry.values)
    for original, again in zip(gdf.geometry.values, repaired, strict=True):
        assert shapely.normalize(original).equals_exact(shapely.normalize(again), 0.0)


def test_world_neighbors_share_their_borders():
    """Vertices just off a neighbor's border leave holes without width in the union, which can break a projection."""
    world = load_world()
    assert all(edge.is_empty for edge in shapely.coverage_invalid_edges(world.geometry.values))
    continents = world[["continent", "geometry"]].dissolve("continent")
    holes = [shapely.Polygon(ring) for g in continents.geometry for p in shapely.get_parts(g) for ring in p.interiors]
    assert all(2 * hole.area / hole.length > 1e-6 for hole in holes)
