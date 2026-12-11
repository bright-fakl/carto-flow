"""
Benchmarks for compaction performance.

Runtime of ``compact_coverage`` for the default parameters and for
``strength=1`` with a low and the default coast weight.

Run with:
    uv run pytest benchmarks/test_compaction.py --benchmark-enable -v
"""

import gc

import pytest

from carto_flow.compaction import compact_coverage
from carto_flow.data import load_world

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

    benchmark.pedantic(run, setup=gc.collect, rounds=rounds, warmup_rounds=warmup_rounds, iterations=1)
    benchmark.extra_info.update(n_regions=len(gdf))


@pytest.mark.parametrize("settings", list(_SETTINGS))
@pytest.mark.parametrize("dataset", ["us_states_gdf", "south_america_gdf"])
def test_compaction_runtime(benchmark, request, dataset, settings):
    _run(benchmark, request.getfixturevalue(dataset), settings, _ROUNDS, _WARMUP_ROUNDS)


def test_compaction_districts_runtime(benchmark, us_congressional_districts_gdf):
    """One round with the default parameters: the input is much larger than compaction is meant for."""
    _run(benchmark, us_congressional_districts_gdf, "default", 1, 0)
