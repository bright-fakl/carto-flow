"""The compiled construction of power diagrams and the measuring of their cells inside a boundary."""

import numpy as np
import pytest
import shapely as sh

from carto_flow.voronoi_cartogram.fields._moment_kernels import outside_counts
from carto_flow.voronoi_cartogram.fields._power import ClippedPowerDiagram

# A square with a hole, and an island
LAND = sh.Polygon([(0, 0), (20, 0), (20, 20), (0, 20)], [[(5, 5), (15, 5), (15, 15), (5, 15)]]).union(
    sh.box(30, 0, 40, 10)
)


def _scaled(diagram, points, offsets):
    """The generators and weights as ``ClippedPowerDiagram`` passes them to the construction."""
    s = diagram._scale
    lam = offsets / (s * s)
    far = np.array([[-10.0, -10.0], [10.0, -10.0], [10.0, 10.0], [-10.0, 10.0]])
    return np.vstack([(points - diagram._center) / s, far]), np.r_[lam - lam.mean(), np.zeros(4)]


@pytest.mark.parametrize("offset", [0.0, 4.0])
def test_cells_as_from_the_hull(offset):
    rng = np.random.default_rng(0)
    points = rng.random((300, 2)) * [40.0, 20.0]
    offsets = rng.random(300) * offset
    diagram = ClippedPowerDiagram(LAND)
    built = diagram._measure(diagram._cells(points, offsets), points)[0]
    from_hull = diagram._measure(diagram._cells_of_hull(*_scaled(diagram, points, offsets)), points)[0]
    np.testing.assert_allclose(built, from_hull, atol=1e-9 * LAND.area)
    assert built[0].sum() == pytest.approx(LAND.area)


@pytest.mark.parametrize("weighted", [False, True])
def test_points_on_a_lattice(weighted):
    """Many generators on one circle and coinciding generators are beyond the rounding of the predicates."""
    rng = np.random.default_rng(1)
    box = sh.box(0, 0, 10, 10)
    diagram = ClippedPowerDiagram(box)
    for _ in range(50):
        n, k = int(rng.integers(2, 150)), int(rng.integers(3, 20))
        points = diagram._separate_duplicates(rng.integers(0, k, (n, 2)) * (10 / k) + 5 / k)
        offsets = rng.integers(0, 4, n) * (10 / k) ** 2 / 4 if weighted else np.zeros(n)
        areas = diagram._measure(diagram._cells(points, offsets), points)[0][0]
        assert areas.sum() == pytest.approx(box.area, rel=1e-6)


def test_cells_away_from_the_boundary_need_no_clipping():
    points = np.random.default_rng(2).random((400, 2)) * [40.0, 20.0]
    diagram = ClippedPowerDiagram(LAND)
    cells = diagram._cells(points, np.zeros(400))
    moments, side_length = diagram._measure(cells, points)[:2]
    grid, counts = diagram._grid
    # the same with every grid cell marked as not entirely on land
    diagram._grid = grid, outside_counts(np.ones((counts.shape[0] - 1, counts.shape[1] - 1), dtype=bool))
    clipped_moments, clipped_length = diagram._measure(cells, points)[:2]
    np.testing.assert_allclose(moments, clipped_moments, atol=1e-9 * LAND.area)
    np.testing.assert_allclose(side_length, clipped_length, atol=1e-9 * 40.0)


@pytest.mark.parametrize("n", [50, 500])
def test_fit_reaches_very_different_targets(n):
    rng = np.random.default_rng(3)
    points = rng.random((n, 2)) * 10.0
    targets = rng.lognormal(0.0, 2.0, n)
    targets *= 100.0 / targets.sum()
    fit = ClippedPowerDiagram(sh.box(0, 0, 10, 10)).fit(points, targets, rtol=1e-3, want_cells=False)
    assert fit.converged
    np.testing.assert_allclose(fit.areas, targets, rtol=1e-3)
