"""The packing simulator on the sphere has no preferred direction: mirrored and rotated input give mirrored and
rotated output, and the pair forces conserve the torque about the center of the sphere."""

import matplotlib

matplotlib.use("Agg")

import warnings

import numpy as np
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from carto_flow import create_symbol_cartogram
from carto_flow.data import load_us_state_population, load_us_states
from carto_flow.symbol_cartogram import PackingLayout
from carto_flow.symbol_cartogram.layouts.packing._simulator import TopologyPreservingSimulator

MIRROR = np.diag([1.0, 1.0, -1.0])


def _points(n=60, seed=3):
    """Random unit vectors, biased toward the north so that the data itself is not symmetric."""
    v = np.random.default_rng(seed).standard_normal((n, 3))
    v[:, 2] += 0.7
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _neighbors(positions, k=4):
    """Symmetric adjacency of the k nearest neighbors."""
    n = len(positions)
    adjacency = np.zeros((n, n))
    _, nearest = cKDTree(positions).query(positions, k + 1)
    for i, row in enumerate(nearest):
        adjacency[i, row[1:]] = adjacency[row[1:], i] = 1.0
    return adjacency


def _run(positions, adjacency, **options):
    sim = TopologyPreservingSimulator(
        positions=positions,
        original_positions=positions.copy(),
        radii=np.full(len(positions), np.radians(2.0)),
        adjacency=adjacency,
        **options,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        end, _, _ = sim.run(max_iterations=150, show_progress=False)
    return end


def _arcs(a, b):
    return np.degrees(np.arccos(np.clip(np.sum(a * b, axis=1), -1, 1)))


@pytest.mark.parametrize("options", [{}, {"compactness": 0.0, "origin_weight": 0.0}, {"origin_weight": 0.0}])
def test_mirrored_input_gives_mirrored_output(options):
    start = _points()
    adjacency = _neighbors(start)
    end = _run(start, adjacency, **options)
    mirrored = _run(start @ MIRROR, adjacency, **options)
    assert np.abs(end - start).max() > 0.05  # the symbols do move
    np.testing.assert_allclose(mirrored, end @ MIRROR, atol=1e-6)


@pytest.mark.parametrize("seed", [0, 1])
def test_rotated_input_gives_rotated_output(seed):
    start = _points()
    adjacency = _neighbors(start)
    rotation = Rotation.random(random_state=seed).as_matrix()
    end = _run(start, adjacency)
    rotated = _run(start @ rotation.T, adjacency)
    assert _arcs(rotated @ rotation, end).max() < 1e-3


def test_pair_forces_conserve_torque():
    """Neighbor attraction moves pairs toward each other along great circles, so the net torque stays near zero
    although the symbols contract by many degrees."""
    start = _points()
    end = _run(start, _neighbors(start), compactness=0.0, origin_weight=0.0, topology_weight=0.0)
    torque = np.cross(start, end - start)
    assert _arcs(start, end).mean() > 3.0
    assert np.linalg.norm(torque.sum(axis=0)) < 0.15 * np.linalg.norm(torque, axis=1).sum()


def test_mirrored_regions_give_mirrored_symbols():
    """The same holds through the whole pipeline: the states of the US and their mirror image in latitude."""
    states = load_us_states()
    population = load_us_state_population()
    population = population[population.year == 2000][["state_name", "population"]]
    states = states.merge(population, left_on="name", right_on="state_name")
    states = states[~states["name"].isin(["Alaska", "Hawaii"])][["population", "geometry"]].reset_index(drop=True)
    mirrored = states.copy()
    mirrored["geometry"] = states.geometry.scale(1, -1, origin=(0, 0))

    def centers(gdf):
        result = create_symbol_cartogram(
            gdf,
            "population",
            layout=PackingLayout(),
            projection="sphere",
            size_normalization="max",
            show_progress=False,
        )
        return result.symbols[["_symbol_x", "_symbol_y"]].to_numpy()

    a, b = centers(states), centers(mirrored)
    np.testing.assert_allclose(b[:, 0], a[:, 0], atol=1e-3)
    np.testing.assert_allclose(b[:, 1], -a[:, 1], atol=1e-3)
