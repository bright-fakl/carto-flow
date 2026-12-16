"""
Benchmarks for Voronoi cartogram performance.

Runtime against the number of regions (US states, congressional districts)
with the default (raster) backend and the exact backend, weighted by population.

Run with:
    uv run pytest benchmarks/test_voronoi_cartogram.py --benchmark-enable -v
"""

import gc

import pytest

from carto_flow.voronoi_cartogram import ExactBackend, create_voronoi_cartogram

_ROUNDS = 5
_WARMUP_ROUNDS = 1


def _gc_collect():
    gc.collect()


@pytest.mark.parametrize("dataset", ["us_states_gdf", "us_congressional_districts_gdf"])
def test_voronoi_runtime(benchmark, request, dataset):
    gdf = request.getfixturevalue(dataset)

    def run():
        return create_voronoi_cartogram(gdf, weights="Population")

    result = benchmark.pedantic(run, setup=_gc_collect, rounds=_ROUNDS, warmup_rounds=_WARMUP_ROUNDS, iterations=1)
    benchmark.extra_info.update(n_regions=len(gdf), status=str(getattr(result, "status", None)))


@pytest.mark.parametrize("dataset", ["us_states_gdf", "us_congressional_districts_gdf"])
def test_voronoi_exact_runtime(benchmark, request, dataset):
    gdf = request.getfixturevalue(dataset)

    def run():
        return create_voronoi_cartogram(gdf, weights="Population", backend=ExactBackend())

    result = benchmark.pedantic(run, setup=_gc_collect, rounds=_ROUNDS, warmup_rounds=_WARMUP_ROUNDS, iterations=1)
    benchmark.extra_info.update(n_regions=len(gdf), status=str(getattr(result, "status", None)))


@pytest.mark.parametrize("boundary", ["union", "bbox"])
def test_voronoi_sphere_runtime(benchmark, world_gdf, boundary):
    def run():
        return create_voronoi_cartogram(world_gdf, weights="pop_est", projection="sphere", boundary=boundary)

    result = benchmark.pedantic(run, setup=_gc_collect, rounds=3, warmup_rounds=1, iterations=1)
    benchmark.extra_info.update(n_regions=len(world_gdf), status=str(getattr(result, "status", None)))
