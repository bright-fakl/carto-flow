"""Compaction of data that covers the earth (``compact_coverage(..., projection="sphere")``)."""

import matplotlib

matplotlib.use("Agg")

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pytest
import shapely
import shapely.affinity
from shapely.geometry import MultiPolygon, Point, Polygon, box

from carto_flow import compact_coverage, create_flow_cartogram, plot_globe
from carto_flow._map import view
from carto_flow.geo_utils import equal_area_crs, geodesic_area, to_lonlat


def _regions():
    """Two rectangles that touch across longitude 180, a pair at high latitude and one region on two landmasses."""
    geometries = [
        box(170, -10, 180, 10),
        box(-180, -10, -170, 10),
        box(0, 60, 20, 75),
        MultiPolygon([box(20, 60, 40, 75), box(-80, -10, -60, 5)]),
    ]
    regions = gpd.GeoDataFrame({"v": [1.0, 1.0, 1.0, 1.0]}, geometry=geometries, crs="EPSG:4326")
    return regions.set_geometry(regions.segmentize(1.0))


def test_areas_borders_and_longitude_180():
    regions = _regions()
    result = compact_coverage(regions, 0.8, projection="sphere")
    assert np.nanmax(np.abs(result.area_error_pct)) < 0.5
    result = result.to_geodataframe()
    assert result.crs.is_geographic
    assert result.geometry.is_valid.all()
    np.testing.assert_allclose(geodesic_area(result), geodesic_area(regions), rtol=5e-3)
    west, east = result.geometry.iloc[0], result.geometry.iloc[1]
    # the two sides of longitude 180 stay neighbors and get rounder as one pair
    assert west.bounds[2] == pytest.approx(180) or east.bounds[0] == pytest.approx(-180)
    assert result.geometry.iloc[3].geom_type == "MultiPolygon"
    assert not result.geometry.iloc[2].equals(regions.geometry.iloc[2])
    assert plot_globe(result).collections
    plt.close("all")


def test_target_areas_and_projected_input():
    regions = _regions().assign(v=[1.0, 1.2, 1.0, 1.0])
    projected = regions.to_crs(equal_area_crs())
    result = compact_coverage(projected, 0.3, target_areas="v", projection="sphere")
    assert np.nanmax(np.abs(result.area_error_pct)) < 1
    result = result.to_geodataframe()
    area = np.asarray(geodesic_area(result))
    total = geodesic_area(to_lonlat(projected)).sum()
    np.testing.assert_allclose(area, total * regions["v"] / regions["v"].sum(), rtol=1e-2)


def test_needs_a_coordinate_system():
    with pytest.raises(ValueError, match="coordinate system"):
        compact_coverage(_regions().set_crs(None, allow_override=True), projection="sphere")


def test_unsupported_inputs():
    regions = _regions()
    marks = gpd.GeoDataFrame(geometry=[Point(175, 0)], crs=regions.crs)
    with pytest.raises(ValueError, match="landmarks"):
        compact_coverage(regions, projection="sphere", landmarks={"marks": marks})
    collapsed = regions.copy()
    collapsed.loc[2, "geometry"] = Polygon([(10, 65)] * 4)
    with pytest.raises(ValueError, match="collapsed to a point"):
        compact_coverage(collapsed, projection="sphere")


def test_neighbors_without_a_shared_point_are_joined():
    regions = gpd.GeoDataFrame(geometry=[box(0, 0, 10, 10), box(10, 2.5, 20, 8.5)], crs="EPSG:4326")
    result = compact_coverage(regions, 0.8, projection="sphere")
    west, east = result.to_geodataframe().geometry
    assert west.intersection(east).area == 0
    assert west.intersection(east).length > 1  # they still share a border
    assert result._map.landmasses().tolist() == [0, 0]
    assert len(result._map.crossings()) == 0


def test_a_result_is_passed_on():
    regions = _regions().assign(v=[1.0, 1.2, 1.0, 1.0])
    flow = create_flow_cartogram(regions, "v", projection="sphere")
    first = compact_coverage(flow)
    assert first.projection == "sphere"
    assert np.nanmax(np.abs(first.area_error_pct)) < 1
    second = compact_coverage(first)
    assert second.projection == "sphere"
    np.testing.assert_allclose(second.target_areas, first.target_areas, rtol=5e-3)
    assert second.to_geodataframe().geometry.is_valid.all()


def test_a_flow_result_on_the_sphere_takes_its_values():
    regions = _regions().assign(v=[1.0, 1.2, 1.0, 1.0])
    flow = create_flow_cartogram(regions, "v", projection="sphere")
    wanted = compact_coverage(flow).target_areas
    np.testing.assert_allclose(wanted / wanted.sum(), regions.v / regions.v.sum(), rtol=1e-9)
    # a value of zero has no target on the sphere
    flow._source_gdf = flow._source_gdf.assign(v=[0.0, 1.2, 1.0, 1.0])
    with pytest.warns(UserWarning, match="target value of zero"):
        kept = compact_coverage(flow)
    np.testing.assert_allclose(kept.target_areas, compact_coverage(flow.to_geodataframe()).target_areas, rtol=5e-3)


def test_points_of_the_export():
    """A table in longitude and latitude has the points of the map; a projected one also has points along the edges."""
    regions = _regions()
    geographic = compact_coverage(regions, 0.3, projection="sphere")
    projected = compact_coverage(regions.to_crs(equal_area_crs()), 0.3, projection="sphere")
    counts = [shapely.get_num_coordinates(r.to_geodataframe().geometry.values).sum() for r in (geographic, projected)]
    assert counts[1] > 2 * counts[0]
    assert np.nanmax(np.abs(projected.area_error_pct)) < 0.5


def test_a_flat_result_stays_in_its_projection():
    regions = gpd.GeoDataFrame({"v": [1.0, 1.5]}, geometry=[box(0, 40, 10, 50), box(10, 40, 20, 50)], crs="EPSG:4326")
    flow = create_flow_cartogram(regions, "v", projection=equal_area_crs("laea", data=regions))
    result = compact_coverage(flow)
    assert result.projection == flow.projection
    assert result.to_geodataframe().crs.is_geographic


@pytest.mark.parametrize("edge", [10.0, 180.0])
def test_landmasses_do_not_move_onto_each_other(edge):
    """Two landmasses on both sides of a strait of 1 km, also at longitude 180."""
    gap = 1 / 111.32

    def wrapped(west, east):
        return box(west, 0, east, 4) if east <= 180 else box(west - 360, 0, east - 360, 4)

    south, north = wrapped(edge - 10, edge), shapely.affinity.translate(wrapped(edge - 10, edge), 0, 4)
    other = box(edge + gap, 0, edge + 3, 8) if edge < 180 else box(gap - 180, 0, -177, 8)
    regions = gpd.GeoDataFrame(geometry=[south, north, other], crs="EPSG:4326")
    result = compact_coverage(regions.set_geometry(regions.segmentize(1.0)), 0.8, projection="sphere")
    geometries = result.to_geodataframe().geometry
    assert result._map.landmasses().tolist() == [0, 0, 1]
    assert geometries.iloc[0].intersection(geometries.iloc[2]).area == 0
    assert geometries.iloc[1].intersection(geometries.iloc[2]).area == 0
    assert np.nanmax(np.abs(result.area_error_pct)) < 0.5


def test_a_tiny_part_on_the_coast_does_not_stop_the_compaction():
    side = 10 / 111_320  # about 10 m, in degrees
    speck = Polygon([(10, 0), (10 + side, 0), (10 + side / 2, -side)])
    first = box(0, 0, 10, 10)
    regions = gpd.GeoDataFrame(
        geometry=[
            MultiPolygon([first, speck]),
            Polygon([(10, 0), (10 + side, 0), (20, 0), (20, 10), (10, 10)]),
            Polygon([(0, 10), (10, 10), (20, 10), (20, 20), (0, 20)]),
        ],
        crs="EPSG:4326",
    )
    result = compact_coverage(regions, strength=0.8, projection="sphere").to_geodataframe()
    moved = max(shapely.get_parts(result.geometry.iloc[0]), key=lambda p: p.area)
    # without the triangle the share of the area that moves is 0.079
    assert moved.symmetric_difference(first).area / first.area > 0.075


def test_conic_input_around_a_pole_has_no_slivers_at_the_pole():
    """The arc of the pole in a conic projection is the pole, not straight lines that leave slivers of water at it."""
    lon = np.arange(-60.0, 61.0)
    sector = Polygon([*((x, -70.0) for x in lon), *((x, -90.0) for x in lon[::-1])])
    projected = gpd.GeoDataFrame(geometry=[sector], crs="EPSG:4326").to_crs("+proj=aea +lat_1=20 +lat_2=60")

    result = compact_coverage(projected, projection="sphere")

    # one ring, and on the sphere the area of the region that reaches the pole
    assert len(result._map.ring_offsets) == 2
    computed = gpd.GeoDataFrame(geometry=view(result._map), crs="EPSG:4326")
    np.testing.assert_allclose(geodesic_area(computed), result.target_areas, rtol=5e-3)
    np.testing.assert_allclose(
        result.target_areas, geodesic_area(gpd.GeoDataFrame(geometry=[sector], crs=4326)), rtol=2e-3
    )


def test_conic_input_that_surrounds_a_pole_is_returned_along_the_pole():
    """The compacted region is closed along the pole, which a conic projection draws as an arc."""
    lon = np.arange(-180.0, 181.0)
    cap = Polygon([*((x, -72.0) for x in lon), *((x, -90.0) for x in lon[::-1])])
    projected = gpd.GeoDataFrame(geometry=[cap], crs="EPSG:4326").to_crs("+proj=aea +lat_1=20 +lat_2=60")

    result = compact_coverage(projected, projection="sphere")

    assert result.to_geodataframe().geometry.is_valid.all()
    assert np.nanmax(np.abs(result.area_error_pct)) < 0.5
    np.testing.assert_allclose(
        result.target_areas, geodesic_area(gpd.GeoDataFrame(geometry=[cap], crs=4326)), rtol=2e-3
    )
