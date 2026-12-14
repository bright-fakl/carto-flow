"""Component scaling of the flow morph on the sphere (not yet used by the morph)."""

import numpy as np
import pytest
from shapely.geometry import MultiPolygon, box

from carto_flow.flow_cartogram import sphere_component_flow as sphere_component_flow_module
from carto_flow.flow_cartogram.component_flow import ComponentFlow
from carto_flow.flow_cartogram.grid import Grid
from carto_flow.flow_cartogram.sphere import RADIUS, sphere_grid
from carto_flow.flow_cartogram.sphere_component_flow import (
    SphereComponentFlow,
    sphere_component_flow,
    sphere_polygon_components,
)
from carto_flow.flow_cartogram.sphere_rings import SphereRings

DEGREE = RADIUS * np.pi / 180


def _cap(lon0, lat0, lon1, lat1, step=0.25):
    """A box in degrees as a densified polygon of the plane of the sphere, ``x = R lon``, ``y = R sin(lat)``."""
    ring = np.array(box(lon0, lat0, lon1, lat1).segmentize(step).exterior.coords)
    plane = np.column_stack([ring[:, 0] * DEGREE, RADIUS * np.sin(np.radians(ring[:, 1]))])
    return type(box(0, 0, 1, 1))(plane)


def _flat(geometries, values, grid, **options):
    rings = SphereRings(geometries)
    areas = rings.compute_areas()
    target = np.asarray(values, float) * areas.sum() / np.sum(values)
    return rings, target, sphere_component_flow(rings, target, grid, **options)


def _centers(grid):
    lon = -np.pi + (np.arange(grid.sx) + 0.5) * 2 * np.pi / grid.sx
    lat = -np.pi / 2 + (np.arange(grid.sy) + 0.5) * np.pi / grid.sy
    return np.meshgrid(lon, lat)


def test_small_components_at_the_equator_move_as_in_the_plane():
    geometries = [_cap(-6, -3, -2, 3, 0.1), _cap(2, -3, 6, 3, 0.1)]
    grid = sphere_grid(1440)
    width, reach = 2 * DEGREE, 4 * DEGREE
    rings, target, flow = _flat(geometries, [1, 3], grid, width=width, reach=reach)
    east, north = flow.velocity(rings, grid)

    # the same cells as a grid of the plane, near the equator
    i = np.arange(660, 780)
    j = np.arange(348, 372)
    x0, y0 = -np.pi * RADIUS, -0.5 * np.pi * RADIUS
    bounds = (x0 + i[0] * grid.dx, y0 + j[0] * grid.dy, x0 + (i[-1] + 1) * grid.dx, y0 + (j[-1] + 1) * grid.dy)
    plane = Grid(bounds=bounds, size=(len(i), len(j)))
    flat = ComponentFlow(flow.labels, target, width=width, reach=reach)
    vx, vy = flat.velocity(rings.geometries(), plane)

    window = (slice(j[0], j[-1] + 1), slice(i[0], i[-1] + 1))
    speed = np.hypot(vx, vy).max()
    np.testing.assert_allclose(east[window], vx, atol=0.02 * speed)
    np.testing.assert_allclose(north[window], vy, atol=0.02 * speed)
    assert (rings.compute_areas() > 0).all()


@pytest.mark.parametrize("radius", [10, 40])
def test_a_components_area_changes_at_the_rate_of_its_size_change(radius):
    geometries = [_cap(-radius, -radius, radius, radius), _cap(150, -10, 170, 10)]
    grid = sphere_grid(512)
    rings, _, flow = _flat(geometries, [3, 1], grid)
    state = flow._state(rings)
    centers, rates = flow._growth(rings, state)
    # move every vertex a small step with its component's own scaling
    dt = 1e-4
    vectors = np.column_stack([
        np.cos(np.arcsin(rings.coords[:, 1] / RADIUS)) * np.cos(rings.coords[:, 0] / RADIUS),
        np.cos(np.arcsin(rings.coords[:, 1] / RADIUS)) * np.sin(rings.coords[:, 0] / RADIUS),
        rings.coords[:, 1] / RADIUS,
    ])
    first = slice(rings.ring_off[0], rings.ring_off[1])
    q, c = vectors[first], centers[flow.labels[0]]
    moved = q + dt * rates[flow.labels[0]] * ((q @ c)[:, None] * q - c)
    moved /= np.linalg.norm(moved, axis=1)[:, None]
    xy = np.column_stack([RADIUS * np.arctan2(moved[:, 1], moved[:, 0]), RADIUS * moved[:, 2]])
    after = SphereRings([type(geometries[0])(xy), geometries[1]]).compute_areas()[0]
    growth = np.log(after / state.areas[0]) / dt
    assert growth == pytest.approx(state.size_change[flow.labels[0]], rel=0.01)


def test_solver_input_keeps_what_the_scaling_leaves_over():
    geometries = [_cap(-10, -5, -5, 5), _cap(-5, -5, 0, 5), _cap(20, -5, 30, 5)]
    grid = sphere_grid(256)
    rings, target, flow = _flat(geometries, [1, 3, 2], grid)
    assert flow.labels.tolist() == [0, 0, 1]
    areas = rings.compute_areas()
    share = np.log(np.bincount([0, 0, 1], target) / np.bincount([0, 0, 1], areas))[[0, 0, 1]]
    np.testing.assert_allclose(flow.solver_input(rings), target / areas * np.exp(-share) - 1)


def test_the_field_turns_with_the_input_across_the_antimeridian():
    grid = sphere_grid(360)
    cells = 176  # of one degree: the two boxes end up on either side of longitude 180
    fields = []
    for shift in (0, cells):
        geometries = [_cap(-8 + shift, 20, -1 + shift, 30), _cap(1 + shift, 22, 12 + shift, 34)]
        rings, _, flow = _flat(geometries, [1, 4], grid)
        fields.append(flow.velocity(rings, grid))
    for before, after in zip(*fields, strict=True):
        np.testing.assert_allclose(after, np.roll(before, cells, axis=1), atol=1e-6 * np.abs(before).max())


def test_a_coast_moves_with_its_own_component_across_narrow_water(monkeypatch):
    geometries = [_cap(0, 0, 4, 4), _cap(4.2, 0, 8.2, 4)]  # closer than the blend width
    grid = sphere_grid(1440)
    width, reach = DEGREE, 2 * DEGREE
    values = [1, 4]
    rings, _, flow = _flat(geometries, values, grid, width=width, reach=reach)
    apart = SphereComponentFlow(flow.labels, flow.target_areas, width=0.01 * DEGREE, reach=reach)
    own = np.array(apart.velocity(rings, grid))  # a blend too narrow to reach across
    lon, lat = (np.degrees(x) for x in _centers(grid))
    coast = (np.abs(lon - 3.875) < 0.1) & (lat > 0) & (lat < 4)
    assert coast.any()

    def from_the_other():
        return np.hypot(*(np.array(flow.velocity(rings, grid)) - own))[coast].max()

    favored = from_the_other()
    monkeypatch.setattr(sphere_component_flow_module, "_NEAREST_POWER", 0)
    assert favored < 0.2 * from_the_other()


def test_components_of_the_polygons_and_one_component():
    islands = MultiPolygon([_cap(0, 0, 10, 10), _cap(60, 0, 61, 1)])
    rings = SphereRings([islands, _cap(10, 0, 20, 10)])
    assert sphere_polygon_components(rings).tolist() == [0, 1, 0]
    assert sphere_component_flow(SphereRings([_cap(0, 0, 10, 10)]), np.array([1.0]), sphere_grid(64)) is None
