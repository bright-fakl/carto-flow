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


# Target numbers of regions of the nested sets of districts (fixture district_subsets).
_REGION_TARGETS = [50, 100, 200, 432]
# US states with different numbers of vertices, all from the data shipped with the package: ("simplify", tolerance)
# removes vertices, ("segmentize", length) adds vertices so that no edge is longer than the length (both in meters).
_VERTEX_CASES = [("simplify", 10_000), ("simplify", 5_000), ("simplify", 2_000), ("segmentize", 2_000)]


@pytest.mark.parametrize("target", _REGION_TARGETS)
def test_compaction_regions_runtime(benchmark, district_subsets, target):
    """Default parameters on nested sets of districts: runtime against the number of regions and vertices."""
    gdf = district_subsets[target]
    _run(benchmark, gdf, "default", _ROUNDS if target < 200 else 1, _WARMUP_ROUNDS if target < 200 else 0)
    benchmark.extra_info.update(n_vertices=int(shapely.get_num_coordinates(gdf.geometry.values).sum()))


@pytest.mark.parametrize("case", _VERTEX_CASES, ids=lambda case: f"{case[0]}-{case[1]}")
def test_compaction_vertices_runtime(benchmark, case):
    """Default parameters on the US states with several numbers of vertices: runtime against the number of vertices."""
    method, length = case
    if method == "simplify":
        gdf = load_us_census(population=True, contiguous_only=True, simplify=length)
    else:
        gdf = load_us_census(population=True, contiguous_only=True)
        gdf["geometry"] = shapely.segmentize(gdf.geometry.values, length)
    _run(benchmark, gdf, "default", _ROUNDS, _WARMUP_ROUNDS)
    benchmark.extra_info.update(n_vertices=int(shapely.get_num_coordinates(gdf.geometry.values).sum()))


@pytest.mark.parametrize("dataset", ["africa", "world"])
def test_compaction_sphere_runtime(benchmark, world_gdf, dataset):
    """Default parameters on the sphere, for one continent and for the world."""
    gdf = world_gdf if dataset == "world" else world_gdf[world_gdf["continent"] == "Africa"].reset_index(drop=True)

    def run():
        return compact_coverage(gdf, projection="sphere")

    rounds, warmup_rounds = (1, 0) if dataset == "world" else (_ROUNDS, _WARMUP_ROUNDS)
    benchmark.pedantic(run, setup=_gc_collect, rounds=rounds, warmup_rounds=warmup_rounds, iterations=1)
    benchmark.extra_info.update(n_regions=len(gdf))
