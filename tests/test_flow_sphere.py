"""Tests for the flow cartogram on the sphere (``projection="sphere"``)."""

import itertools
import warnings

import geopandas as gpd
import numpy as np
import pytest
import shapely
from scipy.spatial import SphericalVoronoi, cKDTree
from shapely.geometry import MultiPolygon, box

from carto_flow._map import SPHERE, cylinder, read
from carto_flow._map import sphere as surface
from carto_flow.data import load_world
from carto_flow.flow_cartogram import (
    Cartogram,
    CartogramWorkflow,
    MorphOptions,
    MorphOptionsValidationError,
    MorphStatus,
    create_flow_cartogram,
)
from carto_flow.flow_cartogram._regions import SphereRegions, SphereSegments
from carto_flow.flow_cartogram._sphere import SphereVelocityComputer, sphere_grid
from carto_flow.flow_cartogram.grid import GridSpec, LadderSpec
from carto_flow.geo_utils.plane import RADIUS, from_plane, to_plane
from carto_flow.geo_utils.sphere import _ring, _wrap, geodesic_area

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


def test_vertices_stay_on_the_sphere(result):
    after = shapely.get_coordinates(np.asarray(result._computed_geometry()))
    assert np.abs(after[:, 1]).max() <= RADIUS


def _unit(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    lon, lat = np.radians(lon), np.radians(lat)
    return np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def _lonlat_polygon(ring: np.ndarray) -> shapely.Geometry:
    """A region on the sphere, given by a counter-clockwise ring of unit vectors, in longitude and latitude."""
    lonlat = np.column_stack([np.degrees(np.arctan2(ring[:, 1], ring[:, 0])), np.degrees(np.arcsin(ring[:, 2]))])
    return _wrap(_ring(np.vstack([lonlat, lonlat[:1]])))


def _cells(rotation: np.ndarray | None = None) -> gpd.GeoDataFrame:
    """Voronoi cells that cover the sphere, one on each pole; the north cap must grow 8 times, the south cap shrink 8."""
    rng = np.random.default_rng(1)
    seeds = rng.normal(size=(20, 3))
    seeds = np.vstack([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], seeds / np.linalg.norm(seeds, axis=1)[:, None]])
    voronoi = SphericalVoronoi(seeds)
    voronoi.sort_vertices_of_regions()
    polygons = []
    for i, region in enumerate(voronoi.regions):
        ring = voronoi.vertices[region]
        if np.cross(ring[1] - ring[0], ring[2] - ring[0]) @ seeds[i] < 0:
            ring = ring[::-1]
        dense = []
        for a, b in zip(ring, np.roll(ring, -1, axis=0), strict=False):  # 2-degree steps along the great circle
            angle = np.arccos(np.clip(a @ b, -1.0, 1.0))
            t = np.linspace(0.0, 1.0, max(int(np.ceil(np.degrees(angle) / 2.0)), 1), endpoint=False)[:, None]
            dense.append((np.sin((1 - t) * angle) * a + np.sin(t * angle) * b) / np.sin(angle))
        ring = np.vstack(dense)
        polygons.append(_lonlat_polygon(ring if rotation is None else ring @ rotation.T))
    gdf = gpd.GeoDataFrame(geometry=polygons, crs="EPSG:4326")
    area = geodesic_area(gdf.geometry)
    gdf["value"] = area * 2 ** np.random.default_rng(3).uniform(-0.5, 0.5, len(area))
    gdf.loc[0, "value"], gdf.loc[1, "value"] = 8 * area[0], area[1] / 8
    return gdf


@pytest.fixture(scope="module")
def cells() -> Cartogram:
    return _morph(_cells(), grid=64)


def _vertices(geometry: shapely.Geometry) -> np.ndarray:
    """The vertices of a region in the plane as unit vectors, without the closures along a pole."""
    return SphereRegions.from_plane([geometry]).coords


def _turns(geometry: shapely.Geometry) -> np.ndarray:
    """Number of times each ring of a region in the plane goes around a pole."""
    rings = SphereRegions.from_plane([geometry])
    offsets = rings.ring_offsets
    x = cylinder.unroll(cylinder.from_unit(rings.coords), offsets, rings.x0)[:, 0]
    return np.array([
        round((x[b - 2] + _step(x[b - 2], x[a]) - x[a]) / cylinder.TURN) for a, b in itertools.pairwise(offsets)
    ])


def _step(x: float, to: float) -> float:
    """The shorter way from one x to another around the earth."""
    return (to - x + 0.5 * cylinder.TURN) % cylinder.TURN - 0.5 * cylinder.TURN


def test_a_region_on_a_pole_reaches_its_target_and_leaves_the_pole(cells):
    assert cells.status.value == "converged"
    out = cells.to_geodataframe()
    areas = geodesic_area(out.geometry)
    ratio = areas / (areas.sum() * out["value"] / out["value"].sum())
    assert np.abs(ratio - 1).max() < 0.11
    assert out.geometry.is_valid.all()
    north, south = cells._computed_geometry()[:2]
    assert _turns(north)[0] == 1  # the growing cap still holds the north pole
    assert _turns(south)[0] == 0  # the shrinking cap left the south pole, and another cell holds it
    assert out.geometry.iloc[1].bounds[1] > -89.0
    holder = [i for i, g in enumerate(cells._computed_geometry()) if _turns(g)[0] == -1]
    assert len(holder) == 1 and holder[0] > 1


def test_result_does_not_depend_on_where_the_poles_are():
    angle = np.radians(50.0)
    rotation = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])
    result, rotated = _morph(_cells(), grid=128), _morph(_cells(rotation), grid=128)
    cell = 2 * np.pi * RADIUS / 128
    for a, b in zip(result._computed_geometry(), rotated._computed_geometry(), strict=False):
        # The rotation turns geodetic coordinates, the morph runs on authalic ones: the inputs differ by up to 25 km.
        distance = RADIUS * cKDTree(_vertices(b) @ rotation).query(_vertices(a))[0]
        assert np.median(distance) < 0.1 * cell
        assert distance.max() < 0.5 * cell


def test_solver_matches_spherical_harmonics():
    """Velocity for the right-hand side Re((a.p)^l): the surface gradient of -Re((a.p)^l) / (l (l + 1))."""
    grid = sphere_grid(128)
    computer = SphereVelocityComputer(grid)
    lat_faces = np.linspace(-np.pi / 2, np.pi / 2, grid.sy + 1)
    lon = np.radians(np.arange(grid.sx) * 360 / grid.sx - 180)

    def points(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        """Unit vectors on the grid of the longitudes and latitudes (radians), row by row."""
        lat_grid, lon_grid = np.meshgrid(lat, lon, indexing="ij")
        return _unit(np.degrees(lon_grid.ravel()), np.degrees(lat_grid.ravel()))

    for degree, axis in ((1, [0.3, -0.5, 0.8]), (3, [0.9, 0.2, 0.4])):
        axis = np.asarray(axis) / np.linalg.norm(axis)
        u = np.cross(axis, [1.0, 0.0, 0.0])
        u /= np.linalg.norm(u)
        null = u + 1j * np.cross(axis, u)  # a.a = 0
        # cell means over sub-cells of equal area
        rho = np.zeros((grid.sy, grid.sx))
        t = (np.arange(4) + 0.5) / 4
        for a in t:
            s = np.sin(lat_faces[:-1]) + a * np.diff(np.sin(lat_faces))
            for b in t:
                sub = points(lon + b * 2 * np.pi / grid.sx, np.arcsin(s))
                rho += np.real((sub @ null) ** degree).reshape(rho.shape) / 16
        east, north = computer.compute(rho)

        def exact(p: np.ndarray, degree=degree, null=null) -> np.ndarray:
            ap = p @ null
            gradient = np.real(degree * ap[:, None] ** (degree - 1) * null) - degree * np.real(ap**degree)[:, None] * p
            return -RADIUS * gradient / (degree * (degree + 1))

        centers = points(lon + np.pi / grid.sx, 0.5 * (lat_faces[1:] + lat_faces[:-1]))
        expected = exact(centers)
        e_lon = np.column_stack([-centers[:, 1], centers[:, 0], 0 * centers[:, 0]])
        e_lon /= np.linalg.norm(e_lon, axis=1)[:, None]
        e_lat = np.cross(centers, e_lon)
        computed = east.reshape(-1, 1) * e_lon + north.reshape(-1, 1) * e_lat
        scale = np.linalg.norm(expected, axis=1).max()
        assert np.linalg.norm(computed - expected, axis=1).max() < 0.005 * scale
        # a point on a pole moves with the velocity of the pole
        dt = 1e-6 * RADIUS / scale
        start = np.array([[0.0, 0.0, 1.0]])
        moved = SphereRegions.move(start, grid, east, north, dt)
        velocity = RADIUS * (moved - start) / dt
        np.testing.assert_allclose(velocity[0], exact(start)[0], atol=0.005 * scale)


def test_a_hole_around_a_pole():
    """A cap above 50 degrees with a hole whose ring goes around the pole: area, polygon in the plane, conversion."""
    cap = shapely.Polygon(
        [(x * RADIUS, np.sin(np.radians(50)) * RADIUS) for x in np.linspace(-np.pi, np.pi, 91)]
        + [(np.pi * RADIUS, RADIUS), (-np.pi * RADIUS, RADIUS)]
    )
    # a hole, given as a ring that goes clockwise around the north pole at 80 degrees
    lon = np.linspace(np.pi, -np.pi, 61)[:-1]
    hole = np.column_stack([lon * RADIUS, np.full(60, np.sin(np.radians(80)) * RADIUS)])
    rings = SphereRegions.from_plane([shapely.Polygon(cap.exterior, [hole])])
    band = 2 * np.pi * RADIUS**2 * (np.sin(np.radians(80)) - np.sin(np.radians(50)))
    np.testing.assert_allclose(rings.compute_areas(), [band], rtol=1e-3)
    geometry = rings.geometries()[0]
    assert geometry.is_valid
    np.testing.assert_allclose(geometry.area, band, rtol=1e-3)
    lonlat = from_plane([geometry])[0]
    np.testing.assert_allclose(geodesic_area(np.array([lonlat]))[0], band, rtol=2e-3)
    _, miny, _, maxy = lonlat.bounds
    assert miny > 49.9 and maxy < 80.1
    np.testing.assert_allclose(SphereRegions.from_plane([geometry]).compute_areas(), [band], rtol=1e-3)


def test_regions_that_meet_at_a_pole():
    slices = [box(lon, -90, lon + 60, -60) for lon in range(-180, 180, 60)]
    gdf = gpd.GeoDataFrame(
        {"value": [1.0, 3.0, 1.0, 2.0, 1.0, 0.5, 20.0, 30.0]},
        geometry=shapely.segmentize([*slices, box(-180, -60, 180, 0), box(-180, 0, 180, 90)], 2),
        crs="EPSG:4326",
    )
    result = _morph(gdf, grid=64)
    assert result.status.value == "converged"
    out = result.to_geodataframe()
    assert out.geometry.is_valid.all()
    # the corner that the slices share at the pole moves as one point
    vertices = [_vertices(g) for g in result._computed_geometry()[:6]]
    gap = np.max([cKDTree(other).query(vertices[0])[0] for other in vertices[1:]], axis=0)
    corner = np.argmin(gap)
    assert RADIUS * gap[corner] < 1.0
    assert vertices[0][corner, 2] < -0.9


def _lunes(values) -> gpd.GeoDataFrame:
    """Lunes between meridians -180, 0, 60 and 180; the first has a hole, filled by a fourth region."""
    island = box(-100, -10, -80, 10)
    lunes = [box(-180, -90, 0, 90).difference(island), box(0, -90, 60, 90), box(60, -90, 180, 90), island]
    return gpd.GeoDataFrame({"value": values}, geometry=shapely.segmentize(lunes, 2), crs="EPSG:4326")


@pytest.mark.parametrize("values", [[1.0, 2.0, 2.0, 0.05], [4.0, 1.0, 1.0, 0.05], [1.0, 1.0, 6.0, 0.05]])
def test_regions_from_pole_to_pole(values):
    """Once the poles move off the corners of the lunes, one lune encloses both poles and still reaches its target."""
    gdf = _lunes(values)
    plane = to_plane(gdf)
    sphere = 4 * np.pi * RADIUS**2
    np.testing.assert_allclose(plane.area.sum(), sphere, rtol=1e-4)
    result = _morph(gdf, grid=64)
    assert result.status.value == "converged"
    rings = SphereRegions.from_plane(list(result._computed_geometry()))
    output = result.to_geodataframe(line_tolerance=10.0)
    assert output.geometry.is_valid.all()
    # areas of the result in longitude and latitude, as the next morph reads them
    area = to_plane(output).area.to_numpy()
    np.testing.assert_allclose(area, rings.compute_areas(), rtol=1e-5)
    target = sphere * np.array(values) / np.sum(values)
    assert np.all(np.abs(np.log2(area / target)) < np.log2(1.2))


def test_outputs_of_a_region_around_both_poles(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    from carto_flow.flow_cartogram.animation import animate_morph_history

    gdf = _lunes([4.0, 1.0, 1.0, 0.05])
    result = _morph(gdf, grid=64, snapshot_every=5)
    band = result._computed_geometry()[0]
    assert band.geom_type == "Polygon" and len(band.interiors) == 2  # the ring of the lune and the island
    assert result.to_geodataframe(repair=True).geometry.is_valid.all()
    result.plot()
    animate_morph_history(result, duration=0.2, fps=5)
    matplotlib.pyplot.close("all")
    result.save(tmp_path / "lunes.json")
    loaded = Cartogram.load(tmp_path / "lunes.json")
    for a, b in zip(loaded.to_geodataframe().geometry, result.to_geodataframe().geometry, strict=True):
        assert a.equals_exact(b, 1e-9)
    # a second pass starts from a region that encloses both poles
    workflow = CartogramWorkflow(gdf, "value", options=MorphOptions(**{**OPTIONS, "grid": 64}))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        first = workflow.morph()
        second = workflow.morph(MorphOptions(**{**OPTIONS, "grid": 64, "max_tol": 0.05}))
    assert second.get_errors().max_error_pct <= first.get_errors().max_error_pct + 1e-9
    assert second.to_geodataframe().geometry.is_valid.all()


def test_outputs_with_rings_around_a_pole(cells, tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    from carto_flow.flow_cartogram.animation import animate_morph_history

    assert cells.to_geodataframe(repair=True).geometry.is_valid.all()
    cells.plot()
    animate_morph_history(cells, duration=0.2, fps=5)
    matplotlib.pyplot.close("all")
    cells.save(tmp_path / "cells.json")
    loaded = Cartogram.load(tmp_path / "cells.json")
    for a, b in zip(loaded.to_geodataframe().geometry, cells.to_geodataframe().geometry, strict=False):
        assert a.equals_exact(b, 1e-9)
    # a second pass starts from the result
    workflow = CartogramWorkflow(_cells(), "value", options=MorphOptions(**{**OPTIONS, "grid": 64}))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        workflow.morph()
        second = workflow.morph(MorphOptions(**{**OPTIONS, "grid": 64, "max_tol": 0.05}))
    assert second.to_geodataframe().geometry.is_valid.all()


def test_sides_of_the_antimeridian_stay_together(result):
    """The block across longitude 180 is one polygon during the morph; the output cuts it there again."""
    assert result._computed_geometry()[0].geom_type == "Polygon"
    west, east = shapely.get_parts(result.to_geodataframe().geometry.iloc[0])
    cuts = []
    for part in (west, east):
        xy = shapely.get_coordinates(part)
        on = np.abs(np.abs(xy[:, 0]) - 180.0) < 1e-9
        cuts.append(np.unique(np.round(xy[on, 1], 6)))
    assert len(cuts[0]) > 1
    np.testing.assert_allclose(cuts[0], cuts[1], atol=1e-5)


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
    turn = np.radians(columns * 360 / 128)
    rotation = np.array([[np.cos(turn), -np.sin(turn), 0], [np.sin(turn), np.cos(turn), 0], [0, 0, 1]])
    for a, b in zip(result._computed_geometry(), other._computed_geometry(), strict=True):
        distance = RADIUS * cKDTree(_vertices(b)).query(_vertices(a) @ rotation.T)[0]
        assert distance.max() < 1.0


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
        {"grid": GridSpec(128, margin=0.2)},
        {"grid": GridSpec(128, square=True)},
        {"validity": "repair-quadtree"},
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
    with pytest.raises(ValueError, match="coordinate system"):
        to_plane(gdf.set_crs(None, allow_override=True))


def test_polygon_around_a_pole_without_closure_is_rejected():
    ring = [(lon, 70) for lon in range(-180, 180, 30)]
    gdf = gpd.GeoDataFrame({"value": [1.0]}, geometry=[shapely.Polygon(ring)], crs="EPSG:4326")
    with pytest.raises(ValueError, match="180 degrees"):
        to_plane(gdf)


# --- prescale_components ---------------------------------------------------------------------------------------------


def _prescale(gdf, values):
    from carto_flow.flow_cartogram.sphere_prescale import prescale_sphere

    plane = list(to_plane(gdf).geometry)
    rings = SphereRegions.from_plane(plane)
    before = rings.compute_areas()
    values = np.asarray(values, dtype=float)
    density = values.sum() / before.sum()
    scalings = prescale_sphere(rings, plane, values, density)
    return before, rings.compute_areas(), values / density, scalings, rings


def test_prescale_scales_a_group_on_a_pole_and_the_others():
    # a cap around the south pole that has to shrink to a thousandth of its area, and a block that grows
    cap = box(-180, -80, 180, -90)
    block = box(10, 0, 50, 30)
    gdf = gpd.GeoDataFrame({"value": [1.0, 1000.0]}, geometry=shapely.segmentize([cap, block], 5), crs="EPSG:4326")
    before, after, target, scalings, rings = _prescale(gdf, gdf["value"])
    assert [group for group, _, _ in scalings] == [[0], [1]]
    np.testing.assert_allclose(after, target, rtol=2e-2)
    assert after[0] / before[0] < 0.01
    assert rings.compute_areas().min() > 0


def test_prescale_grows_a_group_that_has_room_to_its_target():
    geometry = shapely.segmentize([box(10, 0, 50, 30), box(100, 0, 140, 30)], 1)
    gdf = gpd.GeoDataFrame({"value": [1.0, 3.0]}, geometry=geometry, crs="EPSG:4326")
    _, after, target, scalings, _ = _prescale(gdf, gdf["value"])
    assert [group for group, _, _ in scalings] == [[0], [1]]
    np.testing.assert_allclose(after, target, rtol=1e-3)


def test_prescale_scales_regions_across_longitude_180_as_one_group():
    a, b = box(150, 0, 180, 30), box(-180, 0, -150, 30)  # touch along longitude 180
    c = box(-100, 0, 100, 30)
    gdf = gpd.GeoDataFrame({"value": [1.0, 1.0, 1000.0]}, geometry=shapely.segmentize([a, b, c], 2), crs="EPSG:4326")
    before, after, target, scalings, rings = _prescale(gdf, gdf["value"])
    assert [sorted(group) for group, _, _ in scalings] == [[0, 1], [2]]
    np.testing.assert_allclose(after[:2].sum(), target[:2].sum(), rtol=1e-3)
    np.testing.assert_allclose(after[0] / before[0], after[1] / before[1], rtol=1e-3)
    out = from_plane(rings.geometries())
    assert shapely.is_valid(out).all()
    border = [
        np.unique(
            np.round(shapely.get_coordinates(g)[np.abs(shapely.get_coordinates(g)[:, 0]) > 179.999, 1], 6)
        ).tolist()
        for g in out[:2]
    ]
    assert len(border[0]) > 10
    assert border[0] == border[1]  # the vertices on the two sides of longitude 180 are the same


def _island_regions():
    """A region with a mainland and an island across longitude 180, and a second region far away that grows."""
    split = shapely.MultiPolygon([box(150, 0, 170, 20), box(-175, 0, -170, 5)])
    geometry = shapely.segmentize([split, box(0, 0, 40, 30)], 2)
    return gpd.GeoDataFrame({"value": [1.0, 100.0]}, geometry=geometry, crs="EPSG:4326")


def test_prescale_of_polygon_groups_of_whole_regions_matches_the_region_groups():
    from carto_flow.flow_cartogram.sphere_prescale import prescale_sphere

    plane = list(to_plane(_island_regions()).geometry)
    values = np.array([1.0, 100.0])
    by_region, by_polygon = SphereRegions.from_plane(plane), SphereRegions.from_plane(plane)
    density = values.sum() / by_region.compute_areas().sum()
    first = prescale_sphere(by_region, plane, values, density)
    second = prescale_sphere(by_polygon, plane, values, density, polygon_components=[[0], [1], [2]])
    assert [group for group, _, _ in first] == [[0], [1]]
    assert [group for group, _, _ in second] == [[0], [1], [2]]  # each polygon about its own center
    np.testing.assert_allclose(by_polygon.compute_areas(), by_region.compute_areas(), rtol=1e-3)

    again = SphereRegions.from_plane(plane)
    joined = prescale_sphere(again, plane, values, density, polygon_components=[[0, 1], [2]])
    assert [group for group, _, _ in joined] == [[0, 1], [2]]
    np.testing.assert_allclose(again.coords, by_region.coords, atol=1e-6)


def test_prescale_of_polygon_groups_scales_each_polygon_about_its_center_and_moves_points():
    from carto_flow.flow_cartogram.sphere_prescale import prescale_points, prescale_sphere

    plane = list(to_plane(_island_regions()).geometry)
    polygons = list(shapely.get_parts(np.asarray(plane, dtype=object)))
    values = np.array([1.0, 100.0])
    rings = SphereRegions.from_plane(plane)
    density = values.sum() / rings.compute_areas().sum()
    before = SphereRegions.from_plane(polygons).compute_areas()
    scalings = prescale_sphere(rings, plane, values, density, polygon_components=[[0], [1], [2]])

    after = SphereRegions.from_plane(
        list(shapely.get_parts(np.asarray(rings.geometries(), dtype=object)))
    ).compute_areas()
    share = before[:2] / before[:2].sum()
    np.testing.assert_allclose(after[:2], share * values[0] / density, rtol=1e-3)
    np.testing.assert_allclose(after[2], values[1] / density, rtol=2e-2)

    centers = shapely.get_coordinates(shapely.centroid(np.asarray(polygons, dtype=object)))
    moved = prescale_points(centers, polygons, scalings)
    new = shapely.get_parts(np.asarray(rings.geometries(), dtype=object))
    assert all(polygon.contains(shapely.Point(xy)) for polygon, xy in zip(new, moved, strict=True))
    assert np.linalg.norm(moved[1] - centers[1]) < 1e5  # the island stays about where it is


def test_prescale_raises_when_a_group_has_no_center():
    band = box(-180, -30, 180, 30)
    gdf = gpd.GeoDataFrame(
        {"value": [0.1, 1.0]}, geometry=shapely.segmentize([band, box(0, 60, 40, 70)], 5), crs="EPSG:4326"
    )
    with pytest.raises(ValueError, match="no center"):
        _prescale(gdf, gdf["value"])


def test_prescale_raises_when_a_group_surrounds_the_antipode_of_its_center():
    from carto_flow.flow_cartogram.sphere_prescale import _contains_antipode

    region = to_plane(gpd.GeoDataFrame(geometry=[box(-60, -20, 60, 20)], crs="EPSG:4326")).geometry
    assert not _contains_antipode(list(region), np.array([1.0, 0.0, 0.0]))
    assert _contains_antipode(list(region), np.array([-1.0, 0.0, 0.0]))


def test_prescale_components_morph_reaches_the_targets():
    gdf = _caps()
    out = _morph(gdf, component_scaling="prescale")
    areas = geodesic_area(out.to_geodataframe().geometry)
    target = areas.sum() * gdf["value"] / gdf["value"].sum()
    assert np.max(np.abs(areas / target - 1)) < 0.11


def test_prescale_components_of_a_map_that_covers_the_earth_changes_nothing():
    cells = _cells()
    a = _morph(cells, grid=64, component_scaling="prescale")
    b = _morph(cells, grid=64)
    np.testing.assert_allclose(
        shapely.area(np.asarray(a._computed_geometry())), shapely.area(np.asarray(b._computed_geometry()))
    )


def _shrinking_cap():
    """A cap on the south pole that has to shrink, and a separate group across longitude 180 and the north."""
    cap = box(-180, -90, 180, -65)
    seam = shapely.union(box(170, -10, 180, 10), box(-180, -10, -170, 10))
    rest = box(-180, -55, 180, 90).difference(box(-180, -20, -170, 20)).difference(box(170, -20, 180, 20))
    geometry = shapely.segmentize([cap, seam, rest], 2)
    return gpd.GeoDataFrame({"value": [0.1, 5.0, 10.0]}, geometry=geometry, crs="EPSG:4326")


# three points in the cap that shrinks, one in a region that grows
_MARKS = np.array([[0.0, -70.0], [100.0, -80.0], [-179.0, -66.0], [0.0, 40.0]])


def _prescaled(**options):
    """The state right after the pre-scaling (one negligible step), with the marks as landmarks and as coordinates."""
    outline = shapely.segmentize(box(20, -85, 60, -70), 2)
    marks = gpd.GeoDataFrame(geometry=[*shapely.points(_MARKS), outline], crs="EPSG:4326")
    morph = MorphOptions(**{**OPTIONS, "component_scaling": "prescale", "n_iter": 1, "dt": 1e-9, **options})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return create_flow_cartogram(
            _shrinking_cap(), "value", landmarks={"marks": marks}, displacement_coords=_MARKS.copy(), options=morph
        )


def test_prescale_moves_landmarks_and_coords_with_their_region():
    result = _prescaled(prescale_coords=True)
    cap = result.to_geodataframe().geometry.iloc[0]
    moved = np.asarray(result.get_landmarks()["marks"].geometry.values, dtype=object)
    assert all(cap.buffer(1e-6).covers(geometry) for geometry in [*moved[:3], moved[4]])
    coords = np.asarray(result.get_coords())
    np.testing.assert_allclose(coords, shapely.get_coordinates(moved[:4]), atol=1e-6)
    assert np.all(coords[:3, 1] < _MARKS[:3, 1])  # toward the pole, the center of the cap
    rest = result.to_geodataframe().geometry.iloc[2]
    assert rest.distance(shapely.Point(coords[3])) < 1e-6
    assert not np.allclose(coords[3], _MARKS[3], atol=1e-3)  # moved with its growing region


def test_prescale_leaves_coords_without_prescale_coords():
    result = _prescaled()
    np.testing.assert_allclose(np.asarray(result.get_coords()), _MARKS, atol=1e-6)
    assert result.get_landmarks()["marks"].geometry.values[0].y < -75  # landmarks always move with their region


def _plane_ring(lons, lats) -> np.ndarray:
    """A closed ring in the plane."""
    ring = np.column_stack([RADIUS * np.radians(lons), RADIUS * np.sin(np.radians(lats))])
    return np.vstack([ring, ring[:1]])


def _box_ring(west, south, east, north) -> np.ndarray:
    return _plane_ring([west, east, east, west], [south, south, north, north])


#: Area of the cap south of 87 degrees south.
_SMALL_CAP = 2 * np.pi * RADIUS**2 * (1 - np.sin(np.radians(87)))


def _ring_area(ring: np.ndarray) -> float:
    """Area on the left of a closed ring of unit vectors, edges as shortest paths; between -half and half the earth."""
    n = len(ring) - 1
    area = surface.ring_areas(ring[:n], np.arange(n), np.array([0, n]))[0]
    return float(RADIUS**2 * ((area + 2 * np.pi) % (4 * np.pi) - 2 * np.pi))


def _cap_between(ring: np.ndarray) -> float:
    """Area of the part around the south pole that the ring encloses."""
    return abs(_ring_area(ring))


def test_folded_ring_around_a_pole_keeps_its_area():
    """An outline that goes around a pole the wrong way has a small negative area; it does not enclose both poles."""
    start = _box_ring(0, -88, 90, -86)
    rings = SphereRegions.from_plane([shapely.Polygon(start)])
    area = rings.compute_areas()
    # eastward around the south pole with the region on the left: the region would be everything north of the ring
    folded = cylinder.to_unit(_plane_ring([0, 90, 180, 270], [-87] * 4))
    rings.coords = folded
    cap = _cap_between(folded)
    np.testing.assert_allclose(rings.compute_areas(), -cap, rtol=1e-9)
    # the edges in the plane are straight, so the polygon there is the cap south of the parallel
    np.testing.assert_allclose(shapely.area(rings.geometries()[0]), _SMALL_CAP, rtol=1e-9)
    rings.coords = cylinder.to_unit(start)
    np.testing.assert_allclose(rings.compute_areas(), area, rtol=1e-9)


def test_folded_hole_around_a_pole_keeps_its_area():
    outline, start = _box_ring(-60, -89, 100, -80), _box_ring(0, -88, 90, -86)[::-1]
    rings = SphereRegions.from_plane([shapely.Polygon(outline, [start])])
    area = rings.compute_areas()
    hole = -_ring_area(cylinder.to_unit(start))
    folded = cylinder.to_unit(_plane_ring([90, 0, -90, -180], [-87] * 4))
    rings.coords = np.vstack([cylinder.to_unit(outline), folded])
    np.testing.assert_allclose(rings.compute_areas(), area + hole + _cap_between(folded), rtol=1e-9)
    rings.geometries()
    rings.coords = np.vstack([cylinder.to_unit(outline), cylinder.to_unit(start)])
    np.testing.assert_allclose(rings.compute_areas(), area, rtol=1e-9)


def test_region_that_folds_over_a_pole_does_not_end_the_run():
    """One of four blocks near the pole grows so much that an outline folds over and goes around the pole."""
    blocks = [box(lon, 65, lon + 10, 75) for lon in (0, 10, 20, 30)]
    gdf = gpd.GeoDataFrame({"value": [1.0, 1e5, 1.0, 1.0]}, geometry=shapely.segmentize(blocks, 1.0), crs="EPSG:4326")
    result = _morph(gdf, grid=32)
    assert result.get_errors().max_error_pct < _morph(gdf, grid=32, n_iter=1).get_errors().max_error_pct
    areas = result.to_geodataframe().geometry
    assert not areas.is_empty.any()


def test_triangle_around_a_pole_has_its_area():
    """Three corners at 60 degrees north, joined by shortest paths around the pole."""
    corners = cylinder.to_unit(_plane_ring([0, 120, -120], [60] * 3))
    exact = _ring_area(corners)
    assert exact == pytest.approx(15.8e12, rel=0.01)
    # the polygon in the plane, closed along the pole line; its edge at 60 degrees is straight there
    closed = _plane_ring([0, 120, 240, 360, 360, 0], [60, 60, 60, 60, 90, 90])
    ring = SphereRegions.from_plane([shapely.Polygon(closed)])
    np.testing.assert_allclose(ring.compute_areas(), [exact], rtol=1e-9)


def test_repair_crossings_leaves_no_crossing_and_keeps_the_points_of_a_border():
    gdf = load_world()
    gdf = gdf[gdf.pop_est > 0].reset_index(drop=True)
    crossed = {}
    for validity in ("check", "repair-crossings"):
        options = MorphOptions(grid=64, show_progress=False, validity=validity)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            result = create_flow_cartogram(gdf, "pop_est", projection="sphere", options=options)
        rings = SphereRegions.from_plane(list(result._computed_geometry()))
        crossed[validity] = int(SphereSegments(rings.coords, rings.ring_offsets).crossing_mask().sum())
    assert crossed["check"] > 0
    assert crossed["repair-crossings"] == 0
    assert result.to_geodataframe().geometry.notna().all()


def test_run_with_a_ring_that_folds_far_over_completes():
    world = load_world()
    asia = world[(world.continent == "Asia") & (world.gdp_md_est > 0)].reset_index(drop=True)
    options = MorphOptions(grid=16, stall_patience=None, n_iter=3000, show_progress=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        result = create_flow_cartogram(asia, "gdp_md_est", projection="sphere", options=options)
    assert result.status == MorphStatus.COMPLETED
    assert result.niterations == 3000
    assert np.isfinite(result.to_geodataframe().total_bounds).all()


def test_the_state_of_projected_input_has_the_points_and_marks_of_one_reading():
    """Also where the corners of neighbors differ in the last digits."""
    scale = 1.0 + 1e-11
    boxes = [box(x * scale, y * scale, (x + 2e6) * scale, (y + 2e6) * scale) for x in (-2e6, 0) for y in (-1e6, 1e6)]
    gdf = gpd.GeoDataFrame(
        {"v": [1.0, 3.0, 1.0, 2.0]}, geometry=boxes, crs="+proj=eqc +lon_0=180 +datum=WGS84 +units=m"
    )
    map_ = read(gdf, SPHERE)
    state = CartogramWorkflow(gdf, "v", projection="sphere")._input_state
    assert len(state.points) == len(map_.points)
    assert (state.added_from >= 0).sum() == map_.added.sum() > 0
