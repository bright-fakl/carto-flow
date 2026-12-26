"""Edges of a polygon that is valid in longitude and latitude do not cross once read into the plane of the sphere."""

import geopandas as gpd
import pytest
import shapely
from scipy.spatial import cKDTree

from carto_flow.flow_cartogram import CartogramWorkflow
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


def _two_regions():
    """Two regions about 20 m apart whose edges cross only as straight segments of an equal-area cylindrical plane."""
    one = shapely.Polygon([(0.0, -78.6), (0.3, -78.4), (0.6, -78.2), (0.6, -78.6)])
    other = shapely.Polygon([(0.0, -78.5998), (0.2397, -78.44), (0.3597, -78.36), (0.6, -78.1998), (0.0, -78.0)])
    return one, other


def test_two_regions_keep_their_arrangement():
    upper, lower = _two_regions()
    frame = _frame(upper, lower)
    assert not upper.intersects(lower)
    drawn = [shapely.transform(g, lonlat_to_plane) for g in (upper, lower)]
    assert drawn[0].intersects(drawn[1])  # the case that needs points
    plane = to_plane(frame, check=True).geometry
    assert plane.is_valid.all()
    assert not plane.iloc[0].intersects(plane.iloc[1])

    resolution = resolve_projection(frame, "ESRI:54034", unsupported=[], method="a test")
    flat, marks = resolution.forward_marked(frame)
    assert not flat.geometry.iloc[0].intersects(flat.geometry.iloc[1])
    assert marks is not None and len(marks.points)
    coordinates = shapely.get_coordinates(flat.geometry.values)
    assert cKDTree(coordinates).query(marks.points)[0].max() < 1e-6


def test_input_that_overlaps_gets_no_points():
    overlapping = _frame(shapely.box(0.0, 0.0, 0.5, 0.5), shapely.box(0.25, 0.25, 0.75, 0.75))
    assert read_to_plane(overlapping)[1].added.sum() == 0
    resolution = resolve_projection(overlapping, "ESRI:54034", unsupported=[], method="a test")
    assert resolution.forward_marked(overlapping)[1] is None


def test_flat_flow_marks_the_added_points():
    upper, lower = _two_regions()
    frame = _frame(upper, lower)
    frame["value"] = [2.0, 1.0]
    workflow = CartogramWorkflow(frame, "value", projection="ESRI:54034")
    start = workflow.last.best._state
    assert start is not None and (start.added_from >= 0).sum() > 0


def test_borders_without_shared_points_that_cross_are_reported():
    def line(x):
        return round(-78.6 + x * 2 / 3, 7)

    one = shapely.Polygon([(0.0, line(0.0)), (0.3, line(0.3)), (0.6, line(0.6)), (0.6, -78.6)])
    other = shapely.Polygon([(0.05, line(0.05) + 5e-5), (0.55, line(0.55) + 5e-5), (0.0, -78.0)])
    frame = _frame(one, other)
    assert not one.intersects(other)
    with pytest.warns(UserWarning, match="borders that cross"):
        to_plane(frame, check=True)


def test_borders_that_differ_in_the_last_digits_get_no_points():
    """Edges from two points that are one point but for rounding would cross there however many points they get."""
    one, other = (-138.34439351860763, 66.91772733117703), (-138.3443935187788, 66.91772733147343)
    start, down, side = (
        (-138.45992270402922, 67.1177689023813),
        (-138.29557020223507, 66.83318858122458),
        (-138.327252293, 66.922185941),
    )
    frame = _frame(
        shapely.Polygon([start, one, (-138.6, 66.9)]),
        shapely.Polygon([other, down, (-138.5, 66.8)]),
        shapely.Polygon([other, one, side]),
    )
    assert read_to_plane(frame)[1].added.sum() == read_to_plane(_frame(frame.geometry.iloc[0]))[1].added.sum()
    resolution = resolve_projection(frame, "ESRI:54034", unsupported=[], method="a test")
    assert resolution.forward_marked(frame)[1] is None
