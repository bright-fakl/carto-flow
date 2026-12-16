"""
Benchmarks for symbol cartogram performance.

Runtime of the layouts ``centroid``, ``packing``, ``flow_density`` and ``tiles`` (also with ``pre_morph``)
against the number of regions (US states, congressional districts) and, with ``tile_count``,
against the number of symbols.

``centroid`` and ``packing`` compare all pairs of symbols, so their cases stop at about 500 symbols. The tiles layout
and ``flow_density`` are run up to 1,800 symbols.

Run with:
    uv run pytest benchmarks/test_symbol_cartogram.py --benchmark-enable -v
"""

import gc

import numpy as np
import pytest

from carto_flow.symbol_cartogram import TileLayout, TileLayoutOptions, create_symbol_cartogram


def _gc_collect():
    gc.collect()


# Layout shorthands, or the layout instance for tiles with a pre-morph.
_LAYOUTS = {
    "centroid": "centroid",
    "packing": "packing",
    "flow_density": "flow_density",
    "tiles": "tiles",
    "tiles_premorph": TileLayout(TileLayoutOptions(pre_morph=True)),
}


def _run(benchmark, gdf, layout, size, tile_count=None, rounds=None):
    """Time one call; with tile_count the symbols have one size."""
    if rounds is None:
        rounds = 3 if len(gdf) < 150 else 1

    def run():
        return create_symbol_cartogram(
            gdf,
            size,
            tile_count=tile_count,
            layout=_LAYOUTS[layout],
            show_progress=False,
        )

    result = benchmark.pedantic(
        run, setup=_gc_collect, rounds=rounds, warmup_rounds=1 if rounds > 1 else 0, iterations=1
    )
    benchmark.extra_info.update(n_regions=len(gdf), n_symbols=len(result.symbols))


@pytest.mark.parametrize("layout", list(_LAYOUTS))
@pytest.mark.parametrize("dataset", ["us_states_gdf", "us_congressional_districts_gdf"])
def test_symbol_layout_runtime(benchmark, request, dataset, layout):
    """One symbol per region, sized by population."""
    _run(benchmark, request.getfixturevalue(dataset), layout, "Population")


@pytest.mark.parametrize("layout", list(_LAYOUTS))
@pytest.mark.parametrize("target", [50, 100, 200])
def test_symbol_regions_runtime(benchmark, district_subsets, target, layout):
    """Nested sets of districts: runtime against the number of regions (the largest set is the districts case)."""
    _run(benchmark, district_subsets[target], layout, "Population")


# Total numbers of symbols (tiles) with tile_count; the layouts that compare all pairs stop earlier.
_TILE_TOTALS = {
    "centroid": [200, 500],
    "packing": [200, 500],
    "flow_density": [200, 500, 1000, 1800],
    "tiles": [200, 500, 1000, 1800],
    "tiles_premorph": [200, 500, 1000, 1800],
}
_TILE_CASES = [(layout, total) for layout, totals in _TILE_TOTALS.items() for total in totals]


@pytest.mark.parametrize(("layout", "total"), _TILE_CASES)
def test_symbol_tile_count_runtime(benchmark, us_states_gdf, layout, total):
    """US states with about *total* symbols, each state with a number of symbols proportional to its population."""
    gdf = us_states_gdf.copy()
    gdf["tiles"] = np.maximum(1, np.round(gdf["Population"] / gdf["Population"].sum() * total)).astype(int)
    _run(benchmark, gdf, layout, None, tile_count="tiles", rounds=3 if total < 1000 else 1)


@pytest.mark.parametrize("layout", ["centroid", "packing"])
def test_symbol_sphere_runtime(benchmark, world_gdf, layout):
    def run():
        return create_symbol_cartogram(world_gdf, "pop_est", layout=layout, projection="sphere")

    benchmark.pedantic(run, setup=_gc_collect, rounds=3, warmup_rounds=1, iterations=1)
    benchmark.extra_info.update(n_regions=len(world_gdf), n_symbols=len(world_gdf))
