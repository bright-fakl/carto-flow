"""Voronoi cartograms on the sphere (``projection="sphere", backend=SphereBackend()``)."""

import matplotlib

matplotlib.use("Agg")

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import shapely
from shapely.geometry import box

from carto_flow import plot_globe, to_globe_html
from carto_flow.data import load_world
from carto_flow.flow_cartogram import MorphOptions
from carto_flow.geo_utils import equal_area_crs, geodesic_area
from carto_flow.voronoi_cartogram import (
    SphereBackend,
    VoronoiCartogram,
    VoronoiOptions,
    create_voronoi_cartogram,
)

pytestmark = pytest.mark.filterwarnings("ignore:Polygon overlaps a neighbor")

SPHERE = 4 * np.pi * 6371007.18**2


def _regions(boxes, values):
    return gpd.GeoDataFrame({"value": values}, geometry=[box(*b) for b in boxes], crs="EPSG:4326")


def _sphere_areas(frame):
    """Areas on the sphere of geometries in longitude and latitude, in steradians."""
    return np.array([
        shapely.transform(
            shapely.segmentize(g, 0.5),
            lambda c: np.column_stack([np.radians(c[:, 0]), np.sin(np.radians(c[:, 1]))]),
        ).area
        for g in frame.geometry
    ])


@pytest.fixture(scope="module")
def world():
    return load_world()


@pytest.fixture(scope="module")
def result(world):
    return create_voronoi_cartogram(
        world, projection="sphere", backend=SphereBackend(resolution=200), options=VoronoiOptions(n_iter=10)
    )


def test_world(world, result):
    frame = result.to_geodataframe()
    assert result.metrics["converged"]
    assert frame.crs.to_epsg() == 4326
    assert len(frame) == len(world)
    assert frame.geometry.is_valid.all()
    land = shapely.union_all(world.geometry.values)
    cells = shapely.union_all(frame.geometry.values)
    # the cells cover the land and do not overlap
    assert shapely.symmetric_difference(cells, land).area < 1e-6 * land.area
    np.testing.assert_allclose(sum(g.area for g in frame.geometry), cells.area, rtol=1e-8)
    areas = _sphere_areas(frame)
    np.testing.assert_allclose(areas, areas.mean(), rtol=0.011)
    assert np.abs(frame.total_bounds[[0, 2]]).max() <= 180


def test_whole_earth_across_the_poles_and_longitude_180():
    regions = _regions(
        [(170, -10, 180, 10), (-180, -10, -170, 10), (0, -10, 10, 10), (40, 60, 50, 70)], [1.0, 1.0, 2.0, 4.0]
    )
    result = create_voronoi_cartogram(
        regions, weights="value", projection="sphere", backend=SphereBackend(resolution=200), boundary="bbox"
    )
    frame = result.to_geodataframe()
    assert result.metrics["converged"]
    assert frame.geometry.is_valid.all()
    np.testing.assert_allclose(geodesic_area(frame), SPHERE * np.array([1, 1, 2, 4]) / 8, rtol=0.02)
    np.testing.assert_allclose(sum(g.area for g in frame.geometry), 360 * 180, rtol=1e-6)


def test_projected_input_zero_weight_and_drawing(world):
    africa = world[world["continent"] == "Africa"].reset_index(drop=True)
    africa = africa.assign(v=africa["pop_est"].astype(float))
    africa.loc[0, "v"] = 0.0
    projected = africa.to_crs(equal_area_crs("laea", data=africa))
    result = create_voronoi_cartogram(
        projected,
        weights="v",
        projection="sphere",
        backend=SphereBackend(resolution=200),
        options=VoronoiOptions(n_iter=10),
    )
    frame = result.to_geodataframe()
    assert frame.crs == projected.crs  # the coordinate system of the input
    point = frame.geometry.iloc[0]
    assert point.geom_type == "Polygon" and point.area == 0 and len(set(point.exterior.coords)) == 1
    assert result.degenerate_cells == []
    assert result.metrics["mean_area_error_pct"] < 1.0
    assert plot_globe(result, "v").collections
    assert result.plot() is not None
    assert str(to_globe_html(result)).startswith("<!")
    plt.close("all")


def test_arguments(world):
    backend = SphereBackend()
    with pytest.raises(ValueError, match="coordinate system"):
        create_voronoi_cartogram(world.set_crs(None, allow_override=True), projection="sphere", backend=backend)
    with pytest.raises(ValueError, match="group_by"):
        create_voronoi_cartogram(world, projection="sphere", backend=backend, group_by="continent")
    with pytest.raises(ValueError, match="premorph option Dx/Dy"):
        premorph = MorphOptions(Dx=2.0)
        create_voronoi_cartogram(world, projection="sphere", backend=backend, premorph=premorph)
    scaled = VoronoiOptions(prescale_components=True)
    for premorph in (None, MorphOptions(component_scaling="none")):
        with pytest.raises(ValueError, match="prescale_components"):
            create_voronoi_cartogram(world, projection="sphere", options=scaled, premorph=premorph)
    with pytest.raises(ValueError, match="generator_anchor"):
        SphereBackend(generator_anchor=1.5)
    with pytest.raises(ValueError, match="record_history"):
        create_voronoi_cartogram(
            world, projection="sphere", backend=backend, options=VoronoiOptions(record_history=True)
        )
    with pytest.raises(ValueError, match="boundary"):
        create_voronoi_cartogram(world, projection="sphere", backend=backend, boundary="convex_hull")
    with pytest.raises(ValueError, match="resolution"):
        SphereBackend(resolution=1)


def test_globe_views_of_a_region_without_area():
    regions = gpd.GeoDataFrame(geometry=[box(0, 0, 10, 10), shapely.Polygon([(20, 5)] * 4)], crs="EPSG:4326")
    assert plot_globe(regions).collections
    assert str(to_globe_html(regions)).startswith("<!")
    plt.close("all")


@pytest.fixture(scope="module")
def landmasses():
    """Two landmasses of two regions each, on the two sides of longitude 180, whose weights are far from their areas."""
    boxes = [(150, -20, 165, 20), (165, -20, 180, 20), (-140, -20, -125, 20), (-125, -20, -110, 20)]
    return _regions(boxes, [1.0, 2.0, 6.0, 3.0])


def _premorphed(frame, weights="value", **kwargs):
    kwargs.setdefault("backend", SphereBackend(resolution=200))
    return create_voronoi_cartogram(frame, weights=weights, projection="sphere", premorph=True, **kwargs)


@pytest.fixture(scope="module")
def continents(world):
    world = world[(world.pop_est > 0) & ~world.continent.isin(["Antarctica", "Seven seas (open ocean)"])]
    return world[["continent", "pop_est", "geometry"]].dissolve("continent", aggfunc="sum").reset_index()


def test_premorph_reaches_the_weights_of_the_continents(continents):
    result = _premorphed(continents, weights="pop_est")
    assert result.metrics["converged"] and result.metrics["max_area_error_pct"] < 1


def test_land_that_only_one_generator_reaches_is_named_when_the_areas_are_missed(continents):
    # Oceania has to shrink to a twelfth of its land, but the land far from the other generators stays with it
    with pytest.warns(RuntimeWarning, match=r"90 degrees from every generator but one.*row\(s\) 4.*premorph=True"):
        result = create_voronoi_cartogram(
            continents, weights="pop_est", projection="sphere", backend=SphereBackend(resolution=200)
        )
    assert not result.metrics["converged"]
    assert result.area_errors.argmax() == 4


def test_sole_claims_are_the_land_within_90_degrees_of_one_generator_only():
    from carto_flow.voronoi_cartogram.sphere import _sole_claims

    # two opposite generators: every place is within 90 degrees of exactly one of them
    samples = np.random.default_rng(0).standard_normal((4000, 3))
    samples /= np.linalg.norm(samples, axis=1, keepdims=True)
    generators = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
    index = pd.Index(["a", "b"])
    present = np.array([0, 1])
    text = _sole_claims(samples, generators, np.array([0.3, 0.7]), present, index, 0.01, advise=False)
    assert "row(s) 'a'" in text and "premorph" not in text
    assert _sole_claims(samples, generators, np.array([0.5, 0.5]), present, index, 0.05, advise=True) == ""
    # three generators in a plane share the places near their directions: some are within 90 degrees of two
    around = np.array([[1.0, 0.0, 0.0], [-0.5, 0.866, 0.0], [-0.5, -0.866, 0.0]])
    assert _sole_claims(samples, around, np.full(3, 1 / 3), np.arange(3), pd.RangeIndex(3), 0.01, advise=True) == ""


def test_premorph_warns_when_the_morph_does_not_converge(landmasses):
    unfinished = MorphOptions(grid=64, n_iter=2, show_progress=False)
    with pytest.warns(RuntimeWarning, match="premorph flow cartogram did not converge.*component_scaling"):
        create_voronoi_cartogram(
            landmasses, weights="value", projection="sphere", premorph=unfinished, backend=SphereBackend(resolution=100)
        )


def test_premorph_of_separate_landmasses(landmasses, tmp_path):
    with pytest.warns(RuntimeWarning, match="premorph=True"):
        create_voronoi_cartogram(landmasses, weights="value", projection="sphere")
    cities = gpd.GeoDataFrame(geometry=shapely.points([(172, 0), (-132, 5)]), crs="EPSG:4326")
    result = _premorphed(landmasses, landmarks={"cities": cities})
    assert result.metrics["converged"] and result.metrics["mean_area_error_pct"] < 1
    frame = result.to_geodataframe()
    assert frame.geometry.is_valid.all()
    assert result.premorph.projection == "sphere"
    morphed = result.premorph.to_geodataframe()
    assert list(morphed["value"]) == list(landmasses["value"])
    # the cells are clipped to the morphed regions, and the generators stay near them
    land = shapely.union_all(morphed.geometry.values)
    cells = shapely.union_all(frame.geometry.values)
    assert shapely.symmetric_difference(cells, land).area < 1e-6 * land.area
    for point, region in zip(shapely.points(result.positions), morphed.geometry, strict=True):
        assert region.distance(point) < 2
    # landmarks are placed from the input regions into the cells
    placed = result.landmarks["cities"].geometry
    assert frame.geometry.iloc[1].buffer(1e-6).intersects(placed.iloc[0])
    assert frame.geometry.iloc[2].buffer(1e-6).intersects(placed.iloc[1])

    result.save(tmp_path / "result.json")
    loaded = VoronoiCartogram.load(tmp_path / "result.json")
    assert loaded.projection == loaded.premorph.projection == "sphere"
    assert loaded.to_geodataframe().geometry.geom_equals_exact(frame.geometry, 1e-9).all()
    assert loaded.premorph.to_geodataframe().geometry.geom_equals_exact(morphed.geometry, 1e-9).all()
    assert loaded.premorph.plot("value") is not None
    assert loaded.plot() is not None
    plt.close("all")


def test_premorph_weights_prescaling_and_auto(landmasses, continents):
    array = _premorphed(landmasses, weights=landmasses["value"].to_numpy())
    np.testing.assert_allclose(array.cells[2].area, _premorphed(landmasses).cells[2].area, rtol=1e-6)
    assert _premorphed(landmasses, weights=None).metrics["converged"]
    scaled = _premorphed(landmasses, options=VoronoiOptions(prescale_components=True))
    assert scaled.premorph.options.component_scaling == "prescale"
    assert scaled.metrics["converged"]
    zero = _premorphed(landmasses.assign(value=[1.0, 0.0, 6.0, 3.0]))
    assert zero.cells[1].area == 0 and zero.metrics["mean_area_error_pct"] < 1
    with pytest.warns(UserWarning, match="on the sphere"):
        auto = create_voronoi_cartogram(
            continents,
            weights=None,
            premorph=MorphOptions(n_iter=2, show_progress=False),
            options=VoronoiOptions(n_iter=1),
        )
    assert auto.projection == auto.premorph.projection == "sphere"


def test_anchor_holds_the_generators(landmasses):
    held = create_voronoi_cartogram(
        landmasses, projection="sphere", backend=SphereBackend(resolution=200, generator_anchor=1.0)
    )
    np.testing.assert_allclose(held.positions, shapely.get_coordinates(landmasses.centroid), atol=1.0)


def _dual(samples, generators, w, target):
    """The dual function of the optimal transport of the sample points to the generators with the cost -log(cos)."""
    cosine = samples @ generators.T
    cost = np.where(cosine > 0.0, -np.log(np.maximum(cosine, 1e-300)) - w, np.inf)
    return float(w @ target + cost.min(axis=1).mean())


@pytest.fixture(scope="module")
def six_cells():
    from carto_flow.voronoi_cartogram import sphere

    land = box(-60, -45, 70, 60)
    lon = np.array([-40.0, -5.0, 30.0, 55.0, 0.0, -30.0])
    lat = np.array([-20.0, -25.0, -10.0, 30.0, 45.0, 30.0])
    generators = sphere._unit_vectors(lon, lat)
    w = np.array([0.1, -0.05, 0.0, 0.08, -0.1, 0.02])
    return sphere, land, generators, w


def test_the_area_vector_is_the_gradient_of_a_concave_dual(six_cells):
    sphere, land, generators, w = six_cells
    samples = sphere._samples(land, 300)
    owner = sphere._owners(samples, generators, 2.0 * w)
    shares = np.bincount(owner, minlength=len(w)) / len(samples)
    target = np.full(len(w), 1.0 / len(w))
    # the gradient of the dual is target - area (exactly, for the points that stand for the land)
    step = 1e-5
    gradient = [
        (_dual(samples, generators, w + step * e, target) - _dual(samples, generators, w - step * e, target))
        / (2 * step)
        for e in np.eye(len(w))
    ]
    np.testing.assert_allclose(gradient, target - shares, atol=1e-5)
    # which approximates the area of the cells, and the dual is concave
    cells, _ = sphere._cells(generators, 2.0 * w, land)
    exact = np.array([sphere._area(c) for c in cells]) / sphere._area(land)
    np.testing.assert_allclose(shares, exact, atol=2e-3)
    rng = np.random.default_rng(0)
    for _ in range(5):
        direction = rng.standard_normal(len(w))
        values = [_dual(samples, generators, w + t * direction, target) for t in np.linspace(-0.05, 0.05, 5)]
        assert (np.diff(values, 2) < 1e-12).all()


def test_the_derivative_of_the_areas_is_a_laplacian_and_the_hessian_of_the_dual(six_cells):
    sphere, land, generators, w = six_cells
    _, jacobian = sphere._cells(generators, 2.0 * w, land)
    scale = np.abs(jacobian).max()
    np.testing.assert_allclose(jacobian, jacobian.T, atol=1e-9 * scale)
    np.testing.assert_allclose(jacobian.sum(axis=1), 0.0, atol=1e-9 * scale)
    assert np.linalg.eigvalsh(jacobian).min() > -1e-9 * scale
    # it is the derivative of the areas with respect to w
    step = 1e-4
    for j in range(len(w)):
        e = np.zeros(len(w))
        e[j] = step
        up, down = (
            np.array([sphere._area(c) for c in sphere._cells(generators, 2.0 * (w + s), land, False)[0]])
            for s in (e, -e)
        )
        np.testing.assert_allclose((up - down) / (2 * step), jacobian[:, j], atol=0.03 * scale)


def test_fit_cell_finds_the_offset_of_a_cell_that_has_just_appeared_or_has_none():
    from carto_flow.voronoi_cartogram.sphere import _W_LIMIT, _fit_cell

    def area(w):
        return 1e-3 * max(w - 0.3, 0.0) ** 2

    # no area at the start, a target of 1e-8: found by widening the bracket and bisecting
    found = _fit_cell(area, 0.0, 1e-8, 1e-3)
    assert abs(area(found) / 1e-8 - 1.0) <= 1e-3
    # from a cell that is too large, with the derivative known
    found = _fit_cell(area, 1.0, 1e-8, 1e-3, slope=2e-3 * 0.7)
    assert abs(area(found) / 1e-8 - 1.0) <= 1e-3
    # an area that cannot go below 1e-6 does not reach 1e-8: the offset stops at the limit
    assert _fit_cell(lambda w: 1e-6 + area(w), 0.0, 1e-8, 1e-3) == -_W_LIMIT


def test_solve_reaches_targets_far_below_the_area_of_a_cell(six_cells):
    sphere, land, generators, _ = six_cells
    target = np.array([3e-8, 2e-6, 0.3, 0.25, 0.2, 0.0])
    target[-1] = 1.0 - target[:-1].sum()
    home = generators.copy()
    _, cells, share, _ = sphere._solve_exact(
        generators, np.zeros(len(target)), home, land, sphere._area, target, 0.01, 20
    )
    assert np.abs(share / target - 1.0).max() <= 0.01
    assert len(cells) == len(target)


@pytest.fixture(scope="module")
def tiny_regions(world):
    """South America with Antarctica and the French Southern and Antarctic Lands: three targets of 1e-8 to 1e-6."""
    land = world[(world.pop_est > 0) & world.continent.isin(["South America", "Antarctica", "Seven seas (open ocean)"])]
    return land.reset_index(drop=True)


def test_premorph_reaches_the_targets_of_tiny_regions(tiny_regions):
    result = _premorphed(tiny_regions, weights="pop_est")
    errors = np.abs(result.area_errors)
    assert result.metrics["converged"] and errors.max() < 1, (result.metrics["converged"], np.round(errors, 3))
    smallest = tiny_regions.pop_est.to_numpy().argsort()[:3]
    assert set(tiny_regions.name[smallest]) >= {"Fr. S. Antarctic Lands", "Falkland Is."}
