"""
Benchmarks for non-contiguous (Olson) cartogram performance.

Runtime of ``create_noncontiguous_cartogram`` against the number of regions (US states, congressional districts),
scaling each region about the centroid of its parts together and about the centroid of each part.

Run with:
    uv run pytest benchmarks/test_noncontiguous_cartogram.py --benchmark-enable -v
"""

import gc

import pytest

from carto_flow.noncontiguous_cartogram import create_noncontiguous_cartogram

_ROUNDS = 10
_WARMUP_ROUNDS = 1


def _gc_collect():
    gc.collect()


@pytest.mark.parametrize("multipart", ["group", "parts"])
@pytest.mark.parametrize("dataset", ["us_states_gdf", "us_congressional_districts_gdf"])
def test_noncontiguous_runtime(benchmark, request, dataset, multipart):
    gdf = request.getfixturevalue(dataset)

    def run():
        return create_noncontiguous_cartogram(gdf, "Population", multipart=multipart)

    benchmark.pedantic(run, setup=_gc_collect, rounds=_ROUNDS, warmup_rounds=_WARMUP_ROUNDS, iterations=1)
    benchmark.extra_info.update(n_regions=len(gdf))
