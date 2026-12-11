"""Tests for the flow cartogram on the sphere (``projection="sphere"``)."""

import warnings

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import MultiPolygon, box

from carto_flow.flow_cartogram import (
    Cartogram,
    CartogramWorkflow,
    MorphOptions,
    MorphOptionsValidationError,
    create_flow_cartogram,
)
from carto_flow.flow_cartogram.grid import LadderSpec
from carto_flow.flow_cartogram.sphere import RADIUS, SphereVelocityComputer, sphere_grid, to_plane
from carto_flow.geo_utils.sphere import geodesic_area

OPTIONS = {"grid": 128, "show_progress": False}


def _caps() -> gpd.GeoDataFrame:
    """Blocks of a band around the equator, the block across the antimeridian split in two, and a polar cap."""
    seam = MultiPolygon([box(150, -30, 180, 30), box(-180, -30, -150, 30)])
    blocks = [box(lon, -30, lon + 60, 30) for lon in (-150, -90, -30, 30, 90)]
    cap = box(-180, 60, 180, 90)
    geometries = [seam, *blocks, cap]
    return gpd.GeoDataFrame(
        {"value": [3.0, 1.0, 2.0, 1.0, 2.0, 1.0, 1.0]}, geometry=shapely.segmentize(geometries, 5), crs="EPSG:4326"
    )


def _morph(gdf: gpd.GeoDataFrame, **options) -> Cartogram:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return create_flow_cartogram(gdf, "value", projection="sphere", options=MorphOptions(**{**OPTIONS, **options}))


@pytest.fixture(scope="module")
def result() -> Cartogram:
    return _morph(_caps())


def test_areas_on_the_earth_follow_the_values(result):
    out = result.to_geodataframe()
    areas = geodesic_area(out.geometry)
    target = areas.sum() * out["value"] / out["value"].sum()
    assert np.max(np.abs(areas / target - 1)) < 0.11
    # the areas in the plane are the areas on the earth
    np.testing.assert_allclose(areas, shapely.area(np.asarray(result._computed_geometry())), rtol=1e-3)


def test_output_is_lonlat_within_the_globe(result):
    out = result.to_geodataframe()
    assert out.crs.to_epsg() == 4326
    minx, miny, maxx, maxy = out.total_bounds
    assert minx >= -180 and maxx <= 180
    assert miny >= -90 and maxy <= 90
    assert out.geometry.is_valid.all()


def test_vertices_stay_between_and_on_the_pole_lines(result):
    before = shapely.get_coordinates(np.asarray(result._source_gdf.geometry.values))
    after = shapely.get_coordinates(np.asarray(result._computed_geometry()))
    assert np.abs(after[:, 1]).max() <= RADIUS
    np.testing.assert_allclose(after[np.abs(before[:, 1]) > RADIUS - 1e-3, 1], RADIUS)


def test_sides_of_the_antimeridian_stay_together(result):
    before = shapely.get_coordinates(np.asarray(result._source_gdf.geometry.values))
    after = shapely.get_coordinates(np.asarray(result._computed_geometry()))
    east = {round(y): i for i, (x, y) in enumerate(before) if abs(x - np.pi * RADIUS) < 1e-3}
    west = {round(y): i for i, (x, y) in enumerate(before) if abs(x + np.pi * RADIUS) < 1e-3}
    shared = sorted(set(east) & set(west))
    assert len(shared) > 5
    gap = after[[east[y] for y in shared]] - after[[west[y] for y in shared]]
    gap[:, 0] -= 2 * np.pi * RADIUS
    np.testing.assert_allclose(gap, 0.0, atol=1.0)


def test_result_does_not_depend_on_where_the_antimeridian_is(result):
    columns = 32
    gdf = _caps()
    shifted = gdf.copy()
    shifted["geometry"] = gdf.geometry.translate(xoff=columns * 360 / 128)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        other = create_flow_cartogram(
            shifted, "value", projection="sphere", options=MorphOptions(**OPTIONS), validate=False
        )
    expected = shapely.get_coordinates(np.asarray(result._computed_geometry()))
    expected[:, 0] += columns * 2 * np.pi * RADIUS / 128
    np.testing.assert_allclose(shapely.get_coordinates(np.asarray(other._computed_geometry())), expected, atol=1.0)


def test_projected_input(result):
    gdf = _caps().to_crs("+proj=eqearth")
    np.testing.assert_allclose(to_plane(gdf).area, to_plane(_caps()).area, rtol=2e-2)


def test_velocity_flows_from_dense_to_sparse_across_the_seam():
    grid = sphere_grid((64, 32))
    rho = np.ones((32, 64))
    rho[14:18, -4:] = 5.0
    vx, vy = SphereVelocityComputer(grid).compute(rho)
    # points move away from the dense block, so that it grows: east on its east side, which is across the seam
    assert vx[16, 0] > 0
    assert vx[16, -8] < 0
    assert np.abs(vy[0]).max() < np.abs(vx).max()


def test_save_and_load(result, tmp_path):
    result.save(tmp_path / "c.json")
    loaded = Cartogram.load(tmp_path / "c.json")
    assert loaded.projection == "sphere"
    np.testing.assert_allclose(loaded.to_geodataframe().total_bounds, result.to_geodataframe().total_bounds, atol=1e-6)


@pytest.mark.parametrize(
    "options",
    [
        {"grid": "auto"},
        {"grid": LadderSpec()},
        {"Dx": 2.0},
        {"prescale_components": True},
        {"validity": "repair-crossings"},
    ],
)
def test_unsupported_options(options):
    with pytest.raises(MorphOptionsValidationError, match="projection='sphere' does not support"):
        MorphOptions(domain="sphere", **{"grid": 128, **options})


def test_unsupported_calls():
    gdf = _caps()
    workflow = CartogramWorkflow(gdf, "value", projection="sphere", options=MorphOptions(**OPTIONS))
    with pytest.raises(ValueError, match="ladder"):
        workflow.morph_multiresolution()
    with pytest.raises(ValueError, match="projection='sphere'"):
        CartogramWorkflow(gdf, "value", options=MorphOptions(domain="sphere", **OPTIONS))
    with pytest.raises(ValueError, match="landmarks"):
        CartogramWorkflow(gdf, "value", projection="sphere", landmarks=gdf, options=MorphOptions(**OPTIONS))
    with pytest.raises(ValueError, match="coordinate system"):
        to_plane(gdf.set_crs(None, allow_override=True))


def test_polygon_around_a_pole_without_closure_is_rejected():
    ring = [(lon, 70) for lon in range(-180, 180, 30)]
    gdf = gpd.GeoDataFrame({"value": [1.0]}, geometry=[shapely.Polygon(ring)], crs="EPSG:4326")
    with pytest.raises(ValueError, match="180 degrees"):
        to_plane(gdf)
