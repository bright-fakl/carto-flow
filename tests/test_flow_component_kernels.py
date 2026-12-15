"""The compiled loops of the component scaling against the same quantities computed directly."""

import numpy as np
import pytest

from carto_flow.flow_cartogram.component_kernels import plane_distances, sphere_distances
from carto_flow.flow_cartogram.sphere_component_flow import _window


def _ring(center, radius, count=40):
    angle = np.linspace(0, 2 * np.pi, count, endpoint=False)
    a = center + radius * np.column_stack([np.cos(angle), np.sin(angle)])
    return a, np.roll(a, -1, axis=0)


def _nearest(points, a, b):
    """Distance from every point to the nearest of the segments, and the closest point of the chord."""
    e = b - a
    t = np.clip(((points[:, None, :] - a) * e).sum(-1) / (e * e).sum(-1), 0, 1)
    closest = a + t[:, :, None] * e
    return closest


def test_plane_distances():
    x = np.linspace(0.05, 9.95, 100)
    y = np.linspace(0.05, 7.95, 80)
    a, b = (np.vstack(z) for z in zip(_ring((3, 4), 2), _ring((6.5, 3), 0.8), strict=True))
    distance = plane_distances(a, b, x, y, 2.0)
    points = np.column_stack([g.ravel() for g in np.meshgrid(x, y)])
    exact = np.linalg.norm(points[:, None, :] - _nearest(points, a, b), axis=2).min(1).reshape(distance.shape)
    np.testing.assert_allclose(distance[exact < 1.9], exact[exact < 1.9], atol=0.01)
    assert np.isinf(distance[exact > 2.0]).all()


@pytest.mark.parametrize(("lon", "lat"), [(0, 10), (178, 0), (20, 84)])
def test_sphere_distances(lon, lat):
    nx, ny = 360, 180
    lons = np.radians(-180 + (np.arange(nx) + 0.5))
    lats = np.radians(-90 + (np.arange(ny) + 0.5))
    lo, la = (g.ravel() for g in np.meshgrid(lons, lats))
    nodes = np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    # a small circle of 4 degrees around (lon, lat)
    c = np.array([
        np.cos(np.radians(lat)) * np.cos(np.radians(lon)),
        np.cos(np.radians(lat)) * np.sin(np.radians(lon)),
        np.sin(np.radians(lat)),
    ])
    u = np.cross(c, [0.0, 0.0, 1.0])
    u /= np.linalg.norm(u)
    v = np.cross(c, u)
    angle = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    radius = np.radians(4)
    a = np.cos(radius) * c + np.sin(radius) * (np.cos(angle)[:, None] * u + np.sin(angle)[:, None] * v)
    b = np.roll(a, -1, axis=0)
    reach = np.radians(10)

    # the window of all columns, which closes on itself across longitude 180 and the pole
    distance = sphere_distances(a, b, nodes, nx, ny, 0, ny, 0, nx, reach, nx).ravel()

    closest = _nearest(nodes, a, b)
    closest /= np.linalg.norm(closest, axis=2)[:, :, None]
    exact = 2 * np.arcsin(np.linalg.norm(nodes[:, None, :] - closest, axis=2).min(1) / 2)
    inside = exact < 0.95 * reach
    np.testing.assert_allclose(distance[inside], exact[inside], atol=np.radians(0.25))
    assert np.isinf(distance[exact > reach]).all()

    # the window of the component, which may go past longitude 180
    j0, j1, first, count, wrap = _window(a, b, reach, nx, ny)
    cells = (np.arange(j0, j1)[:, None] * nx + (first + np.arange(count)) % nx).ravel()
    window = sphere_distances(a, b, nodes, nx, ny, j0, j1, first, count, reach, wrap).ravel()
    np.testing.assert_allclose(window[inside[cells]], exact[cells][inside[cells]], atol=np.radians(0.25))
    assert np.isin(np.flatnonzero(inside), cells).all()
