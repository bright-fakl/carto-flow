"""The topology force of the packing layout."""

import numpy as np

from carto_flow.symbol_cartogram.layouts.packing._simulator import TopologyPreservingSimulator


def test_topology_force_acts_on_distant_neighbors():
    # original direction along x, current direction along y, with a gap of many radii
    sim = TopologyPreservingSimulator(
        np.array([[0.0, 0.0], [0.0, 100.0]]),
        np.array([1.0, 1.0]),
        original_positions=np.array([[0.0, 0.0], [2.0, 0.0]]),
        adjacency=np.array([[0.0, 1.0], [1.0, 0.0]]),
        compactness=0.0,
        neighbor_weight=0.0,
        topology_weight=1.0,
    )
    assert np.allclose(sim._compute_forces(), [[-1.0, 1.0], [1.0, -1.0]])
