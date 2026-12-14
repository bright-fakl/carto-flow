"""Tests for the component scaling of carto_flow.flow_cartogram.component_flow."""

import numpy as np
import pytest
import shapely
from shapely.geometry import MultiPolygon, box

from carto_flow.flow_cartogram import MorphOptions
from carto_flow.flow_cartogram.component_flow import ComponentFlow, blend_width, component_reach
from carto_flow.flow_cartogram.density import compute_density_field_from_geometries
from carto_flow.geo_utils.components import compute_polygon_components


def _setup(geometries, values, *, form="log", strength=1.0, size=64):
    geometries = [shapely.segmentize(g, 0.25) for g in geometries]
    options = MorphOptions(grid=size)
    grid = options.get_grid(options._calculate_bounds_from_geometries(geometries))
    total = shapely.area(np.array(geometries, dtype=object)).sum()
    labels, _ = compute_polygon_components(geometries)
    values = np.asarray(values, float)
    flow = ComponentFlow(
        labels,
        values * total / values.sum(),
        width=blend_width(total, grid),
        reach=component_reach(total),
        form=form,
        strength=strength,
    )
    return geometries, grid, flow


# Three landmasses: two regions that share a border, one of which has an island, and two regions on their own.
GEOMETRIES = [
    box(0, 0, 5, 5),
    MultiPolygon([box(5, 0, 10, 5), box(10.2, 1, 11, 2)]),
    box(12, 0, 16, 4),
    box(2, 7, 8, 12),
]
VALUES = [10.0, 60.0, 40.0, 15.0]
NODES = ([16, 24, 24, 30, 40], [20, 30, 45, 36, 24])

# Solver input and velocities at NODES of the prototype that the module was ported from, for the inputs above.
FIELD = np.array([
    [-0.1933430826, 0.0698155904],
    [-0.7990890151, 1.0338645640],
    [0.0001466592, 0.0003646813],
    [-0.0006180496, -0.0000127857],
    [0.0000845080, -0.0005982504],
])
FIELD_HALF = np.array([
    [-0.0966715413, 0.0349077952],
    [-0.3995445075, 0.5169322820],
    [0.0000733296, 0.0001823406],
    [-0.0003090248, -0.0000063929],
    [0.0000422540, -0.0002991252],
])
INPUT = {
    ("log", 1.0): [-1.2368896193, 0.5233711828, 0.0, 0.0],
    ("log", 0.5): [-1.2044235471, 0.5558372551, 0.3303119944, -0.4744069618],
    ("ratio", 1.0): [-0.7097142857, 0.6877076412, 0.0, 0.0],
    ("ratio", 0.5): [-0.7001351924, 0.7434000444, 0.3914021705, -0.3777460326],
}


@pytest.mark.parametrize(("form", "strength"), list(INPUT))
def test_reproduces_the_prototype(form, strength):
    geometries, grid, flow = _setup(GEOMETRIES, VALUES, form=form, strength=strength)
    assert flow.labels.tolist() == [0, 0, 0, 1, 2]
    np.testing.assert_allclose(flow.solver_input(geometries), INPUT[form, strength], atol=1e-9)
    vx, vy = flow.velocity(geometries, grid)
    expected = FIELD if strength == 1.0 else FIELD_HALF
    np.testing.assert_allclose(np.column_stack([vx[NODES], vy[NODES]]), expected, atol=1e-9)


def test_one_component_scales_about_its_center():
    geometries, grid, flow = _setup([box(0, 0, 4, 4)], [1.0])
    target = ComponentFlow(flow.labels, flow.target_areas * 2, flow.width, flow.reach, "log")
    vx, vy = target.velocity(geometries, grid)
    inside = (np.abs(grid.X - 2) < 1.5) & (np.abs(grid.Y - 2) < 1.5)
    np.testing.assert_allclose(vx[inside], 0.5 * np.log(2) * (grid.X[inside] - 2), atol=1e-12)
    np.testing.assert_allclose(vy[inside], 0.5 * np.log(2) * (grid.Y[inside] - 2), atol=1e-12)
    np.testing.assert_allclose(target.solver_input(geometries), 0, atol=1e-12)


def test_growing_components_move_apart():
    geometries, grid, flow = _setup([box(0, 0, 4, 4), box(5, 0, 9, 4)], [1.0, 1.0])
    target = ComponentFlow(flow.labels, flow.target_areas * 2, flow.width, reach=10.0, form="log")
    vx, _ = target.velocity(geometries, grid)
    scaling = 0.5 * np.log(2)
    left = (np.abs(grid.X - 2) < 1.5) & (np.abs(grid.Y - 2) < 1.5)
    shift = vx[left] - scaling * (grid.X[left] - 2)
    assert np.ptp(shift) < 1e-8  # the other square reaches in only with a vanishing weight
    assert shift.mean() < -scaling  # the left square moves left, about half of the 9 units of water growth


@pytest.mark.parametrize("form", ["log", "ratio"])
def test_zero_targets_and_collapsed_polygons_give_finite_results(form):
    geometries, grid, flow = _setup([box(0, 0, 4, 4), box(6, 0, 10, 4), box(12, 0, 16, 4)], [1.0, 0.0, 1.0], form=form)
    geometries[2] = shapely.transform(geometries[2], lambda c: np.column_stack([c[:, 0], np.zeros(len(c))]))
    source = flow.solver_input(geometries)
    assert np.isfinite(source).all()
    assert source[1] == (0.0 if form == "log" else -1.0)
    areas = shapely.area(np.array(geometries, dtype=object))
    assert np.isfinite(compute_density_field_from_geometries(geometries, source * areas, grid, 0.0)).all()
    assert all(np.isfinite(v).all() for v in flow.velocity(geometries, grid))


def test_velocity_is_independent_of_the_units():
    geometries, grid, flow = _setup(GEOMETRIES, VALUES)
    _, large_grid, large_flow = _setup([shapely.transform(g, lambda c: c * 1000) for g in GEOMETRIES], VALUES)
    # the same vertices in both, not those that segmentize places in each unit
    large = [shapely.transform(g, lambda c: c * 1000) for g in geometries]
    for small_v, large_v in zip(flow.velocity(geometries, grid), large_flow.velocity(large, large_grid), strict=True):
        np.testing.assert_allclose(large_v, 1000 * small_v, rtol=1e-8, atol=1e-8)


def test_blend_width_and_reach():
    options = MorphOptions(grid=64)
    grid = options.get_grid((0, 0, 100, 100))
    cell = max(grid.dx, grid.dy)
    assert blend_width(1.0, grid) == 1.5 * cell
    assert blend_width(1e8, grid) == pytest.approx(0.773 * 0.02 * 1e4)
    assert component_reach(1e8) == pytest.approx(1630)


def test_unknown_form():
    with pytest.raises(ValueError, match="form"):
        ComponentFlow(np.array([0]), np.array([1.0]), 1.0, 1.0, form="linear")
