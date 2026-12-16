import pytest

from carto_flow.data import load_us_census, load_world
from carto_flow.flow_cartogram import MorphOptions, create_flow_cartogram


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
    """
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
