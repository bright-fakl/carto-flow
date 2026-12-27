import json
import os
from pathlib import Path

import peak_memory
import pytest
import result_store

from carto_flow.data import load_us_census, load_world
from carto_flow.flow_cartogram import MorphOptions, create_flow_cartogram

# ``run.py`` starts pytest with these environment variables to store the results of the cases.
_STORE = os.environ.get("BENCHMARK_STORE")  # the stored results: add the run time of each case
_CURRENT = os.environ.get("BENCHMARK_CURRENT")  # a file that names the case that is running
_MEMORY_OUT = os.environ.get("BENCHMARK_MEMORY_OUT")  # measure peak memory instead, and write it to this file


def pytest_runtest_logstart(nodeid, location):
    if _CURRENT:
        Path(_CURRENT).write_text(nodeid)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """Store the run time of a case, or its failure, as soon as it ends."""
    outcome = yield
    report = outcome.get_result()
    if not _STORE:
        return
    run_id, run = json.loads(os.environ["BENCHMARK_RUN"])
    if report.failed:
        error = call.excinfo.typename if call.excinfo else "test failed"
        result_store.record_failure(Path(_STORE), run_id, run, "timing", item.nodeid, error)
    elif report.when == "call" and report.passed:
        fixture = item.funcargs.get("benchmark")
        if fixture is not None and fixture.stats:
            bench = json.loads(json.dumps(fixture.stats.as_dict(include_data=False), default=repr))
            result_store.record_timing(Path(_STORE), run_id, run, {**bench, "fullname": item.nodeid})


@pytest.fixture
def benchmark(benchmark):
    """The benchmark fixture; in a memory run, ``pedantic`` measures the peak memory of the call instead of its time."""
    if not _MEMORY_OUT:
        return benchmark

    def pedantic(target, args=(), kwargs=None, setup=None, **_options):
        def arguments():
            prepared = setup() if setup else None
            return prepared or (args, kwargs or {})

        first_args, first_kwargs = arguments()
        target(*first_args, **first_kwargs)  # imports and compiles what the call needs
        call_args, call_kwargs = arguments()
        result, memory = peak_memory.measure(lambda: target(*call_args, **call_kwargs))
        Path(_MEMORY_OUT).write_text(json.dumps(memory))
        return result

    benchmark.pedantic = pedantic
    return benchmark


@pytest.fixture(scope="session")
def us_states_gdf():
    """48 contiguous US states with population data (Albers equal-area, metres)."""
    return load_us_census(population=True, contiguous_only=True)


@pytest.fixture(scope="session")
def us_congressional_districts_gdf():
    """~430 contiguous US congressional districts with population data.

    Geometries are simplified at 1 km tolerance to keep benchmark runtimes
    reasonable while still exercising the density/displacement paths with a
    realistic high-geometry-count dataset.
    """
    return load_us_census(level="congressional_district", population=True, contiguous_only=True, simplify=1000)


@pytest.fixture(scope="session")
def world_gdf():
    """Countries of the world with a population, in longitude and latitude, for the benchmarks on the sphere."""
    world = load_world()
    return world[world["pop_est"] > 0].reset_index(drop=True)


# Target numbers of regions of the nested sets of congressional districts.
REGION_TARGETS = [50, 100, 200, 432]


@pytest.fixture(scope="session")
def district_subsets(us_congressional_districts_gdf):
    """Districts of the first states in alphabetical order, as many as each target number of regions needs."""
    gdf = us_congressional_districts_gdf
    sizes = gdf.groupby("State Abbreviation").size().sort_index()
    subsets, states, total = {}, [], 0
    for state, count in sizes.items():
        states.append(state)
        total += count
        for target in REGION_TARGETS:
            if total >= target and target not in subsets:
                subsets[target] = gdf[gdf["State Abbreviation"].isin(states)].reset_index(drop=True)
    return subsets


@pytest.fixture(scope="session", autouse=True)
def warmup_numba(us_states_gdf):
    """Trigger Numba JIT compilation before any benchmark runs.

    Numba compiles kernels on first call; without this warm-up the first
    benchmark case would absorb compilation time and skew the comparison.
    A single iteration on a tiny grid is enough to compile all hot paths.
    A memory run calls every case once before it measures, so it needs no warm-up.
    """
    if _MEMORY_OUT:
        return
    create_flow_cartogram(
        us_states_gdf,
        "Population",
        options=MorphOptions(grid=64, n_iter=2, show_progress=False, recompute_every=1),
    )
    # Also warm up the serial displacement JIT variant (compiled separately from parallel)
    create_flow_cartogram(
        us_states_gdf,
        "Population",
        options=MorphOptions(grid=64, n_iter=2, show_progress=False, recompute_every=1),
    )
