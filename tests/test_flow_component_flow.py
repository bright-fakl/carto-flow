"""Tests for the component scaling of carto_flow.flow_cartogram.component_flow, and ``component_scaling="flow"``."""

import warnings

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import MultiPolygon, Point, Polygon, box

from carto_flow.flow_cartogram import (
    CartogramWorkflow,
    DensityBorderExtension,
    LadderSpec,
    MorphOptions,
    create_flow_cartogram,
    morph_geometries,
)
from carto_flow.flow_cartogram import component_flow as component_flow_module
from carto_flow.flow_cartogram.anisotropy import BoundaryDecay, VelocityModulator
from carto_flow.flow_cartogram.component_flow import (
    ComponentFlow,
    blend_width,
    component_flow,
    component_reach,
)
from carto_flow.flow_cartogram.density import compute_density_field_from_geometries
from carto_flow.flow_cartogram.grid import Grid
from carto_flow.flow_cartogram.velocity import VelocityComputerFFTW
from carto_flow.geo_utils.components import compute_polygon_components
from carto_flow.voronoi_cartogram import VoronoiOptions, create_voronoi_cartogram


def _setup(geometries, values, *, strength=1.0, size=64):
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
    1.0: [-0.7097142857, 0.6877076412, 0.0, 0.0],
    0.5: [-0.7001351924, 0.7434000444, 0.3914021705, -0.3777460326],
}


@pytest.mark.parametrize("strength", list(INPUT))
def test_reproduces_the_prototype(strength, monkeypatch):
    monkeypatch.setattr(component_flow_module, "_NEAREST_POWER", 0)  # the prototype did not favor the nearest
    geometries, grid, flow = _setup(GEOMETRIES, VALUES, strength=strength)
    assert flow.labels.tolist() == [0, 0, 0, 1, 2]
    np.testing.assert_allclose(flow.solver_input(geometries), INPUT[strength], atol=1e-9)
    vx, vy = flow.velocity(geometries, grid)
    expected = FIELD if strength == 1.0 else FIELD_HALF
    np.testing.assert_allclose(np.column_stack([vx[NODES], vy[NODES]]), expected, atol=1e-9)


def test_one_component_scales_about_its_center():
    geometries, grid, flow = _setup([box(0, 0, 4, 4)], [1.0])
    target = ComponentFlow(flow.labels, flow.target_areas * 2, flow.width, flow.reach)
    vx, vy = target.velocity(geometries, grid)
    inside = (np.abs(grid.X - 2) < 1.5) & (np.abs(grid.Y - 2) < 1.5)
    np.testing.assert_allclose(vx[inside], 0.5 * np.log(2) * (grid.X[inside] - 2), atol=1e-12)
    np.testing.assert_allclose(vy[inside], 0.5 * np.log(2) * (grid.Y[inside] - 2), atol=1e-12)
    np.testing.assert_allclose(target.solver_input(geometries), 0, atol=1e-12)


def test_growing_components_move_apart():
    geometries, grid, flow = _setup([box(0, 0, 4, 4), box(5, 0, 9, 4)], [1.0, 1.0])
    target = ComponentFlow(flow.labels, flow.target_areas * 2, flow.width, reach=10.0)
    vx, _ = target.velocity(geometries, grid)
    scaling = 0.5 * np.log(2)
    left = (np.abs(grid.X - 2) < 1.5) & (np.abs(grid.Y - 2) < 1.5)
    shift = vx[left] - scaling * (grid.X[left] - 2)
    assert np.ptp(shift) < 1e-8  # the other square reaches in only with a vanishing weight
    assert shift.mean() < -scaling  # the left square moves left, about half of the 9 units of water growth


def test_zero_targets_and_collapsed_polygons_give_finite_results():
    geometries, grid, flow = _setup([box(0, 0, 4, 4), box(6, 0, 10, 4), box(12, 0, 16, 4)], [1.0, 0.0, 1.0])
    geometries[2] = shapely.transform(geometries[2], lambda c: np.column_stack([c[:, 0], np.zeros(len(c))]))
    source = flow.solver_input(geometries)
    assert np.isfinite(source).all()
    assert source[1] == -1.0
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


def test_a_coast_moves_with_its_own_component_across_narrow_water():
    geometries = [box(0, 0, 4, 4), box(4.2, 0, 8.2, 4)]  # closer than the blend width
    grid = Grid(bounds=(-2, -2, 10, 6), size=(240, 160))
    flow = ComponentFlow(np.array([0, 1]), np.array([16.0, 64.0]), width=1.0, reach=2.0)
    vx, vy = flow.velocity(geometries, grid)
    apart = ComponentFlow(np.array([0, 1]), np.array([16.0, 64.0]), width=0.01, reach=2.0)
    own_x, own_y = apart.velocity(geometries, grid)  # a blend too narrow to reach across
    coast = (np.abs(grid.X - 3.975) < 0.03) & (grid.Y > 0) & (grid.Y < 4)
    assert coast.any()
    other = np.hypot(vx - own_x, vy - own_y)[coast].max()
    assert other < 0.05 * np.hypot(own_x, own_y)[grid.X > 4.2].max()


def test_blend_width_and_reach():
    options = MorphOptions(grid=64)
    grid = options.get_grid((0, 0, 100, 100))
    cell = max(grid.dx, grid.dy)
    assert blend_width(1.0, grid) == 1.5 * cell
    assert blend_width(1e8, grid) == pytest.approx(0.773 * 0.02 * 1e4)
    assert component_reach(1e8) == pytest.approx(1630)


# --- component_scaling="flow" in the morph ---------------------------------------------------------------------------

# two landmasses, one of two regions, and a small third one
MAP = [box(0, 0, 4, 4), box(4, 0, 8, 4), box(11, 0, 15, 4), box(17, 1, 18, 2)]
POPULATION = [10.0, 30.0, 60.0, 5.0]


def _morph(geometries=MAP, values=POPULATION, *, scaling="flow", **options):
    geometries = [shapely.segmentize(g, 0.25) if g.area > 0 else g for g in geometries]
    kwargs = {}
    for name in ("landmarks", "coords"):
        if name in options:
            kwargs[name] = options.pop(name)
    options = {"grid": 128, "show_progress": False, "component_scaling": scaling, **options}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return morph_geometries(geometries, np.asarray(values, float), options=MorphOptions(**options), **kwargs)


def _areas(result):
    return shapely.area(np.array(list(result.best.geometry), dtype=object))


def test_flow_reaches_the_targets_and_keeps_the_shapes_of_the_components():
    result = _morph()
    assert result.status.name == "CONVERGED"
    total = shapely.area(np.array(MAP)).sum()
    np.testing.assert_allclose(_areas(result), total * np.array(POPULATION) / sum(POPULATION), rtol=0.11)
    # a landmass of one region grows as a whole: it stays about a square
    third = result.best.geometry[2]
    assert third.area / third.minimum_rotated_rectangle.area > 0.95


def test_flow_with_repair_quadtree_resizes_single_region_components():
    # a component of one region has a flat solver input, so only the outlines refine the mesh there
    geometries = [shapely.segmentize(g, 0.25) for g in (box(0, 0, 4, 4), box(4, 0, 8, 4), box(30, 0, 34, 4))]
    options = MorphOptions(component_scaling="flow", validity="repair-quadtree", grid=128, show_progress=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = morph_geometries(geometries, np.array([1.0, 1.0, 8.0]), options=options)
    assert result.status.name == "CONVERGED"
    assert all(g.is_valid for g in result.get_geometry())


def test_internals_of_flow_hold_the_density_and_both_parts_of_the_field():
    flow = _morph(MAP, VALUES, save_internals=True).internals.snapshots[0]
    plain = _morph(MAP, VALUES, scaling="none", save_internals=True).internals.snapshots[0]
    np.testing.assert_allclose(flow.rho, plain.rho)  # the same geometries at the first iteration
    assert not np.allclose(flow.rho_flow, flow.rho)
    assert plain.rho_flow is None and plain.vx_scaling is None
    # what remains of the field is the solver's field for rho_flow, up to the normalization
    options = MorphOptions(grid=128)
    grid = options.get_grid(options._calculate_bounds_from_geometries(MAP))
    ux, uy = VelocityComputerFFTW(grid).compute(flow.rho_flow)
    rest = np.concatenate([flow.vx - flow.vx_scaling, flow.vy - flow.vy_scaling])
    solver = np.concatenate([ux, uy])
    factor = np.sum(rest * solver) / np.sum(solver**2)
    np.testing.assert_allclose(rest, factor * solver, atol=1e-9 * np.abs(rest).max())


def test_flow_leaves_a_line_drawn_as_a_polygon_to_the_flow():
    line = Polygon([(9, 6), (10, 6), (11, 6), (9, 6)])
    result = _morph([*MAP, line], [*POPULATION, 5.0])
    assert all(np.isfinite(shapely.get_coordinates(g)).all() for g in result.get_geometry())
    assert result.status.name == "CONVERGED"


def test_the_result_holds_the_component_of_every_polygon(tmp_path):
    two_parts = MultiPolygon([MAP[2], MAP[3]])
    result = _morph([*MAP[:2], two_parts], POPULATION[:3])
    np.testing.assert_array_equal(result.components, [0, 0, 1, 2])
    np.testing.assert_array_equal(_morph(MAP[:2], POPULATION[:2]).components, [0, 0])
    assert _morph(scaling="none").components is None
    result.save(tmp_path / "result.json")
    np.testing.assert_array_equal(type(result).load(tmp_path / "result.json").components, result.components)


@pytest.mark.parametrize(
    "option", [{"Dx": 2.0}, {"anisotropy": BoundaryDecay(decay_length=1.0)}, {"density_mod": DensityBorderExtension()}]
)
def test_flow_works_with_the_modifiers(option):
    assert _morph(**option).status.name == "CONVERGED"


class _Still(VelocityModulator):
    def __call__(self, vx, vy, grid, mask):
        return np.zeros_like(vx), np.zeros_like(vy)


def test_anisotropy_does_not_modulate_the_scaling_of_the_landmasses():
    # one region per landmass: the scaling alone reaches the targets when the flow is stopped
    geometries = [MAP[0], MAP[2], MAP[3]]
    values = [10.0, 60.0, 5.0]
    assert _morph(geometries, values, anisotropy=_Still()).status.name == "CONVERGED"
    assert _morph(geometries, values, scaling="none", anisotropy=_Still()).status.name != "CONVERGED"


def test_flow_of_one_component_is_the_plain_morph():
    values = [1.0, 3.0]
    flow, plain = _morph(MAP[:2], values), _morph(MAP[:2], values, scaling="none")
    assert flow.niterations == plain.niterations
    for a, b in zip(flow.best.geometry, plain.best.geometry, strict=True):
        # the same code runs; the FFT plans and parallel kernels differ between runs in the last digit
        np.testing.assert_allclose(shapely.get_coordinates(a), shapely.get_coordinates(b), rtol=0, atol=1e-12)
    grid = flow.grid
    assert component_flow(MAP[:2], np.ones(2), grid) is None
    assert component_flow(MAP, np.ones(4), grid) is not None


def test_flow_with_a_value_of_zero_gives_finite_results():
    result = _morph(values=[10.0, 0.0, 60.0, 0.0])
    assert np.isfinite(shapely.get_coordinates(np.array(list(result.best.geometry), dtype=object))).all()
    assert np.isfinite(result.get_errors().max_error_pct)


def test_flow_with_a_region_collapsed_to_a_point():
    collapsed = shapely.Polygon([(20.0, 2.0)] * 4)
    result = _morph([*MAP, collapsed], [*POPULATION, 0.0])
    assert np.isfinite(shapely.get_coordinates(np.array(list(result.best.geometry), dtype=object))).all()
    assert result.status.name == "CONVERGED"


def test_flow_moves_landmarks_and_coords_with_the_field():
    corners = np.array([[11.0, 0.0], [15.0, 4.0]])  # two vertices of the third region
    result = _morph(landmarks=[Point(xy) for xy in corners], coords=corners)
    outline = result.best.geometry[2].exterior
    for point, xy in zip(result.best.landmarks, result.best.coords, strict=True):
        assert outline.distance(point) < 1e-6
        np.testing.assert_allclose(xy, point.coords[0])
    assert np.hypot(*(result.best.coords - corners).T).min() > 0.1


def test_flow_strength_width_and_reach_change_the_result():
    default = _areas(_morph(n_iter=3))
    for option in ({"component_strength": 0.5}, {"component_blend_width": 2.0}, {"component_reach": 0.1}):
        assert not np.allclose(_areas(_morph(n_iter=3, **option)), default, rtol=1e-6), option


def test_blend_width_below_the_grid_is_raised():
    grid = MorphOptions(grid=64).get_grid((0, 0, 100, 100))
    assert blend_width(1e4, grid, 1e-9) == 1.5 * max(grid.dx, grid.dy)
    assert blend_width(1e4, grid, 30.0) == 30.0


def test_flow_records_the_density_of_its_solver_input():
    result = _morph(n_iter=1, save_internals=True)
    rho = result.internals[0].rho
    assert rho.min() >= -1e-12
    assert np.isclose(np.median(rho), result.target_density)  # the water


@pytest.mark.parametrize(
    "options",
    [
        {"component_strength": 1.5},
        {"component_strength": None},
        {"component_blend_width": 0.0},
        {"component_reach": -1.0},
        {"component_reach": float("inf")},
    ],
)
def test_invalid_flow_options(options):
    with pytest.raises(ValueError, match=next(iter(options))):
        MorphOptions(**options)


@pytest.mark.parametrize(
    ("options", "named"),
    [
        ({"domain": "sphere"}, "sphere"),
    ],
)
def test_flow_rejects_what_it_does_not_support(options, named):
    with pytest.raises(ValueError, match=rf"component_scaling='flow'.*{named}|{named}.*flow"):
        MorphOptions(component_scaling="flow", **options)
    # also when the combination is assigned after construction
    changed = MorphOptions(component_scaling="flow")
    with pytest.raises(ValueError, match=named):
        for name, value in options.items():
            setattr(changed, name, value)


def _gdf(crs="EPSG:3857"):
    return gpd.GeoDataFrame({"v": POPULATION}, geometry=list(MAP), crs=crs)


def test_flow_rejects_the_sphere_from_the_cartogram_function():
    gdf = gpd.GeoDataFrame({"v": POPULATION}, geometry=list(MAP), crs="EPSG:4326")
    with pytest.raises(ValueError, match="flow"):
        create_flow_cartogram(gdf, "v", projection="sphere", options=MorphOptions(component_scaling="flow"))


@pytest.mark.parametrize("grid", ["auto", LadderSpec(min_resolution=32, levels=3)])
def test_flow_runs_a_ladder_of_grids(grid):
    options = MorphOptions(component_scaling="flow", grid=grid, show_progress=False)
    result = create_flow_cartogram(_gdf(), "v", options=options)
    assert result.status.name == "CONVERGED"
    np.testing.assert_array_equal(result.components, [0, 0, 1, 2])


@pytest.mark.parametrize("first", ["flow", "none"])
def test_later_runs_keep_the_components_of_the_input(first):
    gdf = gpd.GeoDataFrame({"v": [10.0, 30.0]}, geometry=[box(0, 0, 4, 4), box(4.5, 0, 8.5, 4)], crs="EPSG:3857")
    workflow = CartogramWorkflow(gdf, "v", projection=None)
    workflow.morph(MorphOptions(component_scaling=first, grid=64, show_progress=False, n_iter=3))
    # as if the first run had closed the gap: a detection on its result would join the two
    workflow.last.best.geometry = [box(0, 0, 4, 4), box(4, 0, 8, 4)]
    second = workflow.morph(MorphOptions(component_scaling="flow", grid=64, show_progress=False, n_iter=3))
    np.testing.assert_array_equal(second.components, [0, 1])


@pytest.mark.parametrize("scaling", ["flow", "none"])
def test_voronoi_does_not_prescale_after_a_flow_premorph(monkeypatch, scaling):
    calls = []
    monkeypatch.setattr(
        "carto_flow.geo_utils.prescale.prescale_connected_components", lambda g, *a, **k: calls.append(1) or g
    )
    premorph = MorphOptions(grid=64, n_iter=5, show_progress=False, component_scaling=scaling)
    create_voronoi_cartogram(
        _gdf(), weights="v", premorph=premorph, options=VoronoiOptions(n_iter=1, prescale_components=True)
    )
    assert len(calls) == (scaling == "none")
