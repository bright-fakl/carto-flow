"""
Benchmarks for dot density map performance.

Runtime of ``generate_dot_density`` against the number of regions (US states, congressional districts) and the number
of dots. The dots are placed by rejection sampling inside each region, so the runtime grows with the number of dots.

Run with:
    uv run pytest benchmarks/test_dot_density.py --benchmark-enable -v
"""

import gc

import pytest

from carto_flow.proportional_cartogram import generate_dot_density

_ROUNDS = 3
_WARMUP_ROUNDS = 1


def _gc_collect():
    gc.collect()


# Dots of the region with the largest value; the case of 10,000 dots on the districts (3 million dots) is left out.
_CASES = [
    ("us_states_gdf", 100),
    ("us_states_gdf", 1000),
    ("us_states_gdf", 10000),
    ("us_congressional_districts_gdf", 100),
    ("us_congressional_districts_gdf", 1000),
]


@pytest.mark.parametrize(("dataset", "n_dots"), _CASES)
def test_dot_density_runtime(benchmark, request, dataset, n_dots):
    gdf = request.getfixturevalue(dataset)

    def run():
        return generate_dot_density(gdf, "Population", n_dots=n_dots, seed=1)

    result = benchmark.pedantic(run, setup=_gc_collect, rounds=_ROUNDS, warmup_rounds=_WARMUP_ROUNDS, iterations=1)
    benchmark.extra_info.update(n_regions=len(gdf), n_dots=len(result))
