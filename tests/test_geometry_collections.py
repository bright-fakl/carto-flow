"""A GeometryCollection is read as the polygons in it, by every function that takes regions."""

import geopandas as gpd
import pytest
import shapely
from shapely.affinity import scale
from shapely.geometry import GeometryCollection, LineString, MultiPolygon, box

from carto_flow import compact_coverage
from carto_flow.flow_cartogram import MorphOptions, create_flow_cartogram
from carto_flow.geo_utils.validity import collections_to_polygons
from carto_flow.grouped_cartogram import create_grouped_cartogram, subdivide
from carto_flow.noncontiguous_cartogram import create_noncontiguous_cartogram
from carto_flow.proportional_cartogram import generate_dot_density, partition_geometries, shrink, split
from carto_flow.symbol_cartogram import create_symbol_cartogram
from carto_flow.voronoi_cartogram import VoronoiOptions, create_voronoi_cartogram

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

SQUARES = [box(0, 0, 2, 2), box(3, 0, 4, 1)]
COLLECTIONS = {
    "with a line": GeometryCollection([*SQUARES, LineString([(0, 2), (0, 3)])]),
    "nested": GeometryCollection([MultiPolygon(SQUARES[:1]), GeometryCollection(SQUARES[1:])]),
}


def _frame(first):
    shapes = [first, box(2, 0, 3, 2), box(0, -2, 4, 0)]
    shapes = [scale(shape, 1e5, 1e5, origin=(0, 0)) for shape in shapes]
    return gpd.GeoDataFrame({"v": [1.0, 2.0, 1.0], "a": [0.5] * 3, "b": [0.5] * 3}, geometry=shapes, crs="EPSG:6933")


FUNCTIONS = {
    "flow": lambda gdf: create_flow_cartogram(gdf, "v", options=MorphOptions(grid=64, show_progress=False)),
    "noncontiguous": lambda gdf: create_noncontiguous_cartogram(gdf, "v"),
    "voronoi": lambda gdf: create_voronoi_cartogram(gdf, weights="v", options=VoronoiOptions(n_iter=3)),
    "packing": lambda gdf: create_symbol_cartogram(gdf, "v", layout="packing", show_progress=False),
    "centroid": lambda gdf: create_symbol_cartogram(gdf, "v", layout="centroid", show_progress=False),
    "tiles": lambda gdf: create_symbol_cartogram(gdf, "v", layout="tiles", show_progress=False),
    "compaction": compact_coverage,
    "partition": lambda gdf: partition_geometries(gdf, ["a", "b"]),
    "dots": lambda gdf: generate_dot_density(gdf.assign(a=200.0), ["a"], n_dots=100, seed=1),
}


def _shapes(result):
    if isinstance(result, tuple):
        result = result[0]
    if not isinstance(result, gpd.GeoDataFrame):
        result = result.to_geodataframe()
    return result.geometry


@pytest.mark.parametrize("collection", COLLECTIONS.values(), ids=COLLECTIONS)
@pytest.mark.parametrize("function", FUNCTIONS.values(), ids=FUNCTIONS)
def test_a_collection_gives_the_result_of_its_polygons(function, collection):
    result = _shapes(function(_frame(collection)))
    expected = _shapes(function(_frame(MultiPolygon(SQUARES))))

    assert "GeometryCollection" not in set(result.geom_type)
    assert result.area.to_numpy() == pytest.approx(expected.area.to_numpy(), rel=1e-6)


@pytest.mark.parametrize("collection", COLLECTIONS.values(), ids=COLLECTIONS)
@pytest.mark.parametrize("divide", [split, shrink])
def test_split_and_shrink_divide_the_polygons_of_a_collection(divide, collection):
    parts = divide(collection, [0.5, 0.5])

    assert [part.area for part in parts] == pytest.approx([2.5, 2.5], rel=0.01)


def _groups(geometry) -> gpd.GeoDataFrame:
    """Two groups of two regions; the first region is *geometry*, the others are squares to its right."""
    others = [box(x, 0, x + 1, 1) for x in (6, 8, 10)]
    table = {"g": ["a", "a", "b", "b"], "v": [2.0, 1.0, 1.0, 2.0]}
    return gpd.GeoDataFrame(table, geometry=[geometry, *others], crs="EPSG:5070")


@pytest.mark.parametrize("collection", COLLECTIONS.values(), ids=COLLECTIONS)
@pytest.mark.parametrize("method", ["flow", "voronoi", "symbol", "noncontiguous"])
def test_grouped_cartograms_take_a_collection_as_its_polygons(method, collection):
    result = create_grouped_cartogram(method, _groups(collection), by="g", size="v")
    expected = create_grouped_cartogram(method, _groups(MultiPolygon(SQUARES)), by="g", size="v")

    assert "GeometryCollection" not in set(result.members.geom_type)
    assert result.members.area.to_numpy() == pytest.approx(expected.members.area.to_numpy(), rel=1e-6)


@pytest.mark.parametrize("collection", COLLECTIONS.values(), ids=COLLECTIONS)
@pytest.mark.parametrize("method", ["voronoi", "proportional"])
def test_subdivide_takes_a_collection_as_its_polygons(method, collection):
    def filled(geometry):
        children = _groups(geometry)
        parents = gpd.GeoDataFrame(index=["a", "b"], geometry=[geometry, box(6, 0, 11, 1)], crs=children.crs)
        return subdivide(parents, children, "g", size="v", method=method)[0]

    result, expected = filled(collection), filled(MultiPolygon(SQUARES))

    assert "GeometryCollection" not in set(result.geom_type)
    assert result.area.to_numpy() == pytest.approx(expected.area.to_numpy(), rel=1e-6)


def test_other_input_is_returned_as_it_is():
    frame = _frame(MultiPolygon(SQUARES))
    lines_only = GeometryCollection([LineString([(0, 0), (1, 1)])])

    assert collections_to_polygons(frame) is frame
    assert collections_to_polygons(lines_only) is lines_only
    assert collections_to_polygons(None) is None
    assert shapely.equals(collections_to_polygons(COLLECTIONS["nested"]), MultiPolygon(SQUARES))
