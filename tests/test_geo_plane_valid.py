"""Edges of a polygon that is valid in longitude and latitude do not cross once read into the plane of the sphere."""

import geopandas as gpd
import pytest
import shapely

from carto_flow.geo_utils.plane import lonlat_to_plane, read_to_plane, to_plane
from carto_flow.geo_utils.projection import resolve_projection
from carto_flow.voronoi_cartogram import create_voronoi_cartogram


def _thin():
    # about 2 m wide at its narrowest, between sides whose points are at different places; near the south pole
    return shapely.Polygon([(0.0, -78.6), (0.3, -78.4), (0.6, -78.2), (0.3597, -78.36), (0.2397, -78.44)])


def _crossing_paths():
    # valid with straight edges, but the shortest paths of its two sides cross
    return shapely.Polygon([(0.0, -78.6), (1.35, -78.15), (2.7, -77.7), (2.0249, -77.925), (0.6749, -78.375)])


def _frame(*geometries):
    return gpd.GeoDataFrame(geometry=list(geometries), crs=4326)


def test_points_are_added_where_edges_would_cross():
    thin = _thin()
    assert thin.is_valid
    assert not shapely.transform(thin, lonlat_to_plane).is_valid  # the case that needs points
    plane, map_ = read_to_plane(_frame(thin))
    read = plane.geometry.iloc[0]
    assert read.is_valid and read.geom_type == "Polygon"
    assert map_.added.sum() == len(read.exterior.coords) - len(thin.exterior.coords) > 0
    assert not len(map_.tangled)


def test_neighbors_get_the_same_points():
    other = shapely.Polygon([(0.0, -78.6), (0.2397, -78.44), (0.3597, -78.36), (0.6, -78.2), (0.0, -78.2)])
    plane = to_plane(_frame(_thin(), other))
    assert shapely.is_empty(shapely.coverage_invalid_edges(plane.geometry.values)).all()


def test_edges_whose_paths_cross_are_an_input_error():
    frame = _frame(_crossing_paths())
    assert frame.is_valid.all()
    _, map_ = read_to_plane(frame)
    assert map_.tangled.tolist() == [0]
    assert not map_.added.any()
    with pytest.raises(ValueError, match="cross each other"):
        to_plane(frame, check=True)


def test_voronoi_on_the_sphere_takes_it_as_input():
    regions = _frame(_thin(), shapely.box(1.0, -79.0, 3.0, -77.0))
    result = create_voronoi_cartogram(regions, projection="sphere")
    assert len(result.to_geodataframe()) == 2


def test_a_flat_projection_gets_the_points_too():
    thin = _thin()
    other = shapely.Polygon([(0.0, -78.6), (0.2397, -78.44), (0.3597, -78.36), (0.6, -78.2), (0.0, -78.2)])
    frame = _frame(thin, other)
    assert not frame.to_crs("ESRI:54034").is_valid.all()  # the case that needs points
    resolution = resolve_projection(frame, "ESRI:54034", unsupported=[], method="a test")
    flat = resolution.forward(frame)
    assert flat.is_valid.all()
    assert shapely.is_empty(shapely.coverage_invalid_edges(flat.geometry.values)).all()
