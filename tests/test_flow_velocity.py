"""Velocity computer for repeated solves on one grid."""

import multiprocessing

import numpy as np
import pytest
import shapely
from shapely.geometry import box

from carto_flow.flow_cartogram import MorphOptions, morph_geometries
from carto_flow.flow_cartogram.grid import Grid
from carto_flow.flow_cartogram.velocity import (
    VelocityComputer,
    VelocityComputerFFTW,
    compute_velocity_anisotropic_rfft,
)


@pytest.mark.parametrize("size", [(64, 32), (45, 37), (31, 64)])
@pytest.mark.parametrize("threads", [None, 2])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_computer_matches_reference(size, threads, dtype):
    nx, ny = size
    grid = Grid((0.0, 0.0, nx, ny), size=(nx, ny), margin=0.0)
    assert (grid.sx, grid.sy) == size
    rho = np.random.default_rng(0).random((ny, nx)).astype(dtype)
    computer = VelocityComputer(grid, Dx=2.0, Dy=0.5, threads=threads)

    first = computer.compute(rho)
    second = computer.compute(np.flipud(rho))
    expected = compute_velocity_anisotropic_rfft(rho.astype(np.float64), grid, Dx=2.0, Dy=0.5)

    for value, reference in zip(first, expected, strict=True):
        assert value.dtype == np.float64
        # Also checks that the second solve left the first result alone
        np.testing.assert_allclose(value, reference, rtol=0, atol=1e-12 * np.abs(reference).max())
    assert not np.shares_memory(first[0], second[0])


def test_former_name():
    assert VelocityComputerFFTW is VelocityComputer


@pytest.mark.parametrize("cpus", [1, 8])
def test_parallel_fft_thread_count_is_positive(monkeypatch, cpus):
    monkeypatch.setattr(multiprocessing, "cpu_count", lambda: cpus)
    geometries = [shapely.segmentize(g, 0.05) for g in (box(0, 0, 1, 1), box(1, 0, 2, 1))]
    options = MorphOptions(grid_size=32, n_iter=3, parallel_fft=2, show_progress=False)

    result = morph_geometries(geometries, [1.0, 2.0], options=options)

    assert result.niterations > 0
