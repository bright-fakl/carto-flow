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


def test_premorph_weights_prescaling_and_auto(landmasses):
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
            load_world(),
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
