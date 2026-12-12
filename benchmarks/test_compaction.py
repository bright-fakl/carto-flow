"""
Benchmarks for compaction performance.

Runtime of ``compact_coverage`` for the default parameters and for
``strength=1`` with a low and the default coast weight, and against the
number of regions and of vertices.

Run with:
    uv run pytest benchmarks/test_compaction.py --benchmark-enable -v
"""

import gc

import pytest
import shapely

from carto_flow.compaction import compact_coverage
from carto_flow.data import load_us_census, load_world


def _gc_collect():
    gc.collect()


_ROUNDS = 3
_WARMUP_ROUNDS = 1

_SETTINGS = {
    "default": {},
    "strength1_coast0": {"strength": 1.0, "coast_weight": 0.0},
    "strength1_coast30": {"strength": 1.0, "coast_weight": 30.0},
}


@pytest.fixture(scope="session")
def south_america_gdf():
    """The countries of South America in an equal-area projection (metres)."""
    world = load_world()
    return world[world["continent"] == "South America"].to_crs("ESRI:102033")


def _run(benchmark, gdf, settings, rounds, warmup_rounds):
    def run():
        return compact_coverage(gdf, **_SETTINGS[settings])

    benchmark.pedantic(run, setup=_gc_collect, rounds=rounds, warmup_rounds=warmup_rounds, iterations=1)
    benchmark.extra_info.update(n_regions=len(gdf))


@pytest.mark.parametrize("settings", list(_SETTINGS))
@pytest.mark.parametrize("dataset", ["us_states_gdf", "south_america_gdf"])
def test_compaction_runtime(benchmark, request, dataset, settings):
    _run(benchmark, request.getfixturevalue(dataset), settings, _ROUNDS, _WARMUP_ROUNDS)


# Congressional districts of the states in alphabetical order, up to about this many regions.
_REGION_TARGETS = [50, 100, 200, 432]
# Simplification tolerances (meters) of the US states; the number of vertices grows as the tolerance gets smaller.
_SIMPLIFY = [10000, 5000, 2000, 500]


@pytest.fixture(scope="session")
def district_subsets(us_congressional_districts_gdf):
    """Districts of the first states in alphabetical order, as many as each target number of regions needs."""
    gdf = us_congressional_districts_gdf
    sizes = gdf.groupby("State Abbreviation").size().sort_index()
    subsets, states, total = {}, [], 0
    for state, count in sizes.items():
        states.append(state)
        total += count
        for target in _REGION_TARGETS:
            if total >= target and target not in subsets:
                subsets[target] = gdf[gdf["State Abbreviation"].isin(states)].reset_index(drop=True)
    return subsets


@pytest.mark.parametrize("target", _REGION_TARGETS)
def test_compaction_regions_runtime(benchmark, district_subsets, target):
    """Default parameters on nested sets of districts: runtime against the number of regions and vertices."""
    gdf = district_subsets[target]
    _run(benchmark, gdf, "default", _ROUNDS if target < 200 else 1, _WARMUP_ROUNDS if target < 200 else 0)
    benchmark.extra_info.update(n_vertices=int(shapely.get_num_coordinates(gdf.geometry.values).sum()))


@pytest.mark.parametrize("tolerance", _SIMPLIFY)
def test_compaction_vertices_runtime(benchmark, tolerance):
    """Default parameters on the US states simplified at several tolerances: runtime against the number of vertices."""
    gdf = load_us_census(population=True, contiguous_only=True, simplify=tolerance)
    _run(benchmark, gdf, "default", _ROUNDS, _WARMUP_ROUNDS)
    benchmark.extra_info.update(n_vertices=int(shapely.get_num_coordinates(gdf.geometry.values).sum()))
