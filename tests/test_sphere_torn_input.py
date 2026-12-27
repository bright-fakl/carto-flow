"""Projected input of the sphere methods that reprojection has torn."""

import geopandas as gpd
import numpy as np
import pyproj
import pytest
import shapely
from shapely.geometry import Polygon, box

from carto_flow import data
from carto_flow._map.read import check_torn
from carto_flow.compaction import compact_coverage
from carto_flow.flow_cartogram import create_flow_cartogram
from carto_flow.geo_utils.plane import to_plane
from carto_flow.symbol_cartogram import create_layout
from carto_flow.voronoi_cartogram import create_voronoi_cartogram


def check(gdf: gpd.GeoDataFrame) -> None:
    check_torn(gdf, pyproj.CRS(gdf.crs))


def boxes(*bounds: tuple[float, float, float, float], spacing: float = 1.0) -> gpd.GeoDataFrame:
    geometries = [shapely.segmentize(box(*b), spacing) for b in bounds]
    return gpd.GeoDataFrame({"value": np.arange(1.0, len(bounds) + 1)}, geometry=geometries, crs="EPSG:4326")


# boxes on both sides of the edge of the map of each projection, and one far from it
TORN = [
    ("+proj=cea +lon_0=10", (-175, 0, -165, 10)),
    ("+proj=moll +lon_0=150", (-35, 60, -25, 70)),
    ("+proj=robin +lon_0=45", (-140, 30, -130, 40)),
    ("+proj=eqc +lon_0=180", (-5, -5, 5, 5)),
    ("+proj=igh", (-45, 60, -35, 70)),
    ("+proj=ob_tran +o_proj=moll +o_lat_p=40 +o_lon_p=0", (-5, -88, 5, -30)),
]


@pytest.mark.parametrize(("crs", "bounds"), TORN)
def test_torn_regions_are_rejected(crs, bounds):
    gdf = boxes((20, 20, 30, 30), bounds)
    check(gdf)
    with pytest.raises(ValueError, match=r"rows \[1\] have edges that run the long way"):
        to_plane(gdf.to_crs(crs))


@pytest.mark.parametrize("crs", ["+proj=aeqd +lat_0=40", "+proj=laea +lat_0=40"])
@pytest.mark.parametrize("spacing", [0.5, 5.0])
def test_a_region_around_the_opposite_point_of_an_azimuthal_projection_is_rejected(crs, spacing):
    around = shapely.segmentize(box(175, -45, 185, -35), spacing)
    around = shapely.transform(around, lambda c: np.column_stack([(c[:, 0] + 180) % 360 - 180, c[:, 1]]))
    gdf = gpd.GeoDataFrame(geometry=[around, shapely.segmentize(box(0, 30, 20, 50), spacing)], crs="EPSG:4326")
    with pytest.raises(ValueError, match=r"rows \[0\]"):
        to_plane(gdf.to_crs(crs))


@pytest.mark.parametrize(
    "method",
    [
        lambda g: create_flow_cartogram(g, "value", projection="sphere"),
        lambda g: create_layout(g, "value", layout="packing", projection="sphere", show_progress=False),
        lambda g: create_layout(g, "value", layout="tiles", projection="sphere", show_progress=False),
        lambda g: create_voronoi_cartogram(g, weights="value", projection="sphere"),
        lambda g: create_voronoi_cartogram(g, weights="value", projection="sphere", validate=False),
        lambda g: compact_coverage(g, projection="sphere"),
    ],
    ids=["flow", "packing", "tiles", "voronoi", "voronoi-unvalidated", "compaction"],
)
def test_every_sphere_method_rejects_torn_regions(method):
    gdf = boxes((20, 20, 30, 30), (-175, 0, -165, 10)).to_crs("+proj=cea +lon_0=10")
    with pytest.raises(ValueError, match="long way round the earth"):
        method(gdf)


@pytest.mark.parametrize(
    "crs",
    [
        "+proj=cea",
        "+proj=moll",
        "+proj=eqearth",
        "+proj=robin",
        "+proj=sinu",
        "+proj=eqc",
        "+proj=laea",
        "+proj=aeqd",
        "+proj=laea +lat_0=52 +lon_0=10",
        "+proj=aeqd +lat_0=90",
    ],
)
def test_the_world_in_projections_that_do_not_tear_it_is_accepted(crs):
    check(data.load_world().to_crs(crs))


@pytest.mark.parametrize("crs", ["+proj=cea", "+proj=cea +lon_0=-100", "+proj=eqc +lon_0=35"])
def test_long_edges_that_the_input_means_are_accepted(crs):
    crs = pyproj.CRS(crs)
    forward = pyproj.Transformer.from_crs(crs.geodetic_crs, crs, always_xy=True)
    center = crs.to_dict().get("lon_0", 0)
    half, _ = forward.transform((center + 179.9999999999 + 180) % 360 - 180, 0.0)
    _, north = forward.transform(center, 60.0)
    width = abs(half)
    # around the world with a vertex in each corner, and three quarters of the way round
    for geometry in (box(-width, -north, width, north), box(-0.75 * width, 0, 0.75 * width, north)):
        check(gpd.GeoDataFrame(geometry=[geometry], crs=crs))


@pytest.mark.parametrize("points", [4, 36])
def test_the_outline_of_an_azimuthal_map_is_accepted(points):
    radius = np.pi * 6378137.0 * (1 - 1e-7)
    angle = np.linspace(0, 2 * np.pi, points, endpoint=False)
    disk = Polygon(np.column_stack([radius * np.cos(angle), radius * np.sin(angle)]))
    check(gpd.GeoDataFrame(geometry=[disk], crs="+proj=aeqd +lat_0=40"))
