"""Point input: the neighbor graph, the shape strategies and what the layouts take from them."""

import warnings

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import Point, Polygon, box

from carto_flow.geo_utils.plane import RADIUS, to_plane
from carto_flow.symbol_cartogram import create_layout, get_layout, prepare_layout_data
from carto_flow.symbol_cartogram.layouts._points import (
    SHAPE_STRATEGIES,
    build_point_input,
    build_sphere_point_input,
    cell_shapes_on_sphere,
    disk_shapes,
    disk_shapes_on_sphere,
    neighbor_graph,
    neighbor_graph_on_sphere,
    point_cells_on_sphere,
    resolve_point_shapes,
)
from carto_flow.symbol_cartogram.layouts.base import _LAYOUT_REGISTRY
from carto_flow.symbol_cartogram.options import AdjacencyMode

BOUNDARY = box(0, 0, 10, 10)
XY = np.random.default_rng(3).uniform(0.5, 9.5, (12, 2))
LAYOUT_NAMES = sorted(_LAYOUT_REGISTRY)
# Every layout with every kind of polygon it can read: the kinds for a layout that needs polygons, else no kind
CASES = [
    (name, shapes)
    for name in LAYOUT_NAMES
    for shapes in (SHAPE_STRATEGIES if _LAYOUT_REGISTRY[name].needs_point_polygons else [None])
]


def _points(xy=XY, **columns):
    return gpd.GeoDataFrame(columns, geometry=[Point(p) for p in xy])


class TestEveryLayoutAndStrategy:
    """Runs over every registered layout, so a layout added later is covered without a change here."""

    def test_the_flag_is_a_bool_and_there_is_a_kind_of_polygon(self):
        assert SHAPE_STRATEGIES
        assert all(isinstance(_LAYOUT_REGISTRY[name].needs_point_polygons, bool) for name in LAYOUT_NAMES)

    @pytest.mark.parametrize(("name", "shapes"), CASES)
    def test_layout_runs_and_keeps_the_points(self, name, shapes):
        gdf = _points(value=np.linspace(1, 4, len(XY)))
        result = create_layout(gdf, "value", layout=name, boundary=BOUNDARY, point_shapes=shapes, show_progress=False)
        assert len(result.transforms) == len(XY)
        np.testing.assert_allclose(result.positions, XY)
        centers = np.array([[t.position[0], t.position[1]] for t in result.transforms])
        assert np.isfinite(centers).all()

    @pytest.mark.parametrize("name", LAYOUT_NAMES)
    def test_default_shapes_run(self, name):
        result = create_layout(_points(), layout=name, boundary=BOUNDARY, show_progress=False)
        assert len(result.transforms) == len(XY)

    @pytest.mark.parametrize("name", [n for n in LAYOUT_NAMES if not _LAYOUT_REGISTRY[n].needs_point_polygons])
    def test_an_option_for_a_layout_without_polygons_raises(self, name):
        with pytest.raises(ValueError, match="has no effect"):
            create_layout(_points(), layout=name, boundary=BOUNDARY, point_shapes="disk", show_progress=False)

    @pytest.mark.parametrize("name", [n for n in LAYOUT_NAMES if _LAYOUT_REGISTRY[n].needs_point_polygons])
    def test_the_default_polygons_are_cells(self, name):
        layout = get_layout(name)
        assert resolve_point_shapes(layout, None) == "cell"

    @pytest.mark.parametrize(("name", "shapes"), CASES)
    def test_sizes_do_not_depend_on_the_shapes(self, name, shapes):
        values = np.linspace(1, 4, len(XY))
        gdf = _points(value=values)
        frame = BOUNDARY
        reference = build_point_input(XY, frame, None)
        data = prepare_layout_data(gdf, "value", points=reference)
        other = prepare_layout_data(gdf, "value", points=build_point_input(XY, frame, shapes))
        np.testing.assert_array_equal(data.sizes, other.sizes)
        np.testing.assert_array_equal(data.adjacency, other.adjacency)
        np.testing.assert_array_equal(data.positions, other.positions)


class TestNeighborGraph:
    def test_square_has_the_sides(self):
        # a point on the circle of an edge does not remove it: the diagonals stay
        xy = np.array([[1.0, 1], [9, 1], [9, 9], [1, 9]])
        adjacency = neighbor_graph(xy, BOUNDARY)
        assert adjacency[0, 1] == adjacency[1, 2] == adjacency[2, 3] == adjacency[3, 0] == 1

    def test_symmetric_and_binary(self):
        adjacency = neighbor_graph(XY, BOUNDARY)
        np.testing.assert_array_equal(adjacency, adjacency.T)
        assert set(np.unique(adjacency)) <= {0.0, 1.0}
        assert (np.diag(adjacency) == 0).all()

    def test_point_in_the_disk_on_an_edge_removes_it(self):
        # (1,5)-(5,5) has (3,5.5) in its diametral disk: the Delaunay edge is not a Gabriel edge
        xy = np.array([[1.0, 5], [5, 5], [3, 5.5]])
        adjacency = neighbor_graph(xy, BOUNDARY)
        assert adjacency[0, 1] == 0
        assert adjacency[0, 2] == adjacency[1, 2] == 1

    def test_edges_leave_the_boundary_only_where_it_allows(self):
        u_shape = Polygon([(0, 0), (10, 0), (10, 10), (7, 10), (7, 3), (3, 3), (3, 10), (0, 10)])
        xy = np.array([[1.5, 8.0], [8.5, 8.0], [1.5, 1.5], [8.5, 1.5]])
        adjacency = neighbor_graph(xy, u_shape)
        assert adjacency[0, 1] == 0  # the segment crosses the gap of the U
        assert adjacency[0, 2] == 1
        assert adjacency[1, 3] == 1
        assert adjacency[2, 3] == 1

    def test_coincident_points_are_neighbors_of_each_other_and_share_the_neighbors(self):
        xy = np.array([[2.0, 2], [2, 2], [8, 2], [5, 8]])
        adjacency = neighbor_graph(xy, BOUNDARY)
        assert adjacency[0, 1] == 1
        np.testing.assert_array_equal(adjacency[0, 2:], adjacency[1, 2:])
        assert adjacency[0, 2] == 1

    def test_points_on_a_line_are_chained(self):
        xy = np.array([[1.0, 5], [4, 5], [2, 5], [8, 5]])
        adjacency = neighbor_graph(xy, BOUNDARY)
        assert adjacency.sum() == 6
        assert adjacency[0, 2] == adjacency[2, 1] == adjacency[1, 3] == 1

    def test_one_and_two_points(self):
        assert neighbor_graph(np.array([[5.0, 5]]), BOUNDARY).sum() == 0
        assert neighbor_graph(np.array([[2.0, 5], [8, 5]]), BOUNDARY).sum() == 2


class TestDisks:
    def test_centroid_is_the_point_and_radius_is_given(self):
        radii = np.array([0.5, 1.0, 2.0])
        xy = np.array([[2.0, 2], [5, 5], [8, 8]])
        disks = disk_shapes(xy, radii, BOUNDARY)
        for disk, p, r in zip(disks, xy, radii, strict=True):
            assert disk.centroid.distance(Point(p)) < 1e-9
            assert disk.area == pytest.approx(np.pi * r**2, rel=0.01)

    def test_a_region_has_the_area_of_its_symbols(self):
        values = np.arange(1.0, len(XY) + 1)
        data = prepare_layout_data(_points(value=values), "value", points=build_point_input(XY, BOUNDARY, "disk"))
        np.testing.assert_allclose(data.source_gdf.area.to_numpy(), np.pi * data.sizes**2, rtol=0.01)

    def test_with_tile_count_a_region_holds_all_its_tiles(self):
        counts = np.arange(1, len(XY) + 1)
        data = prepare_layout_data(_points(n=counts), tile_count="n", points=build_point_input(XY, BOUNDARY, "disk"))
        np.testing.assert_allclose(data.source_gdf.area.to_numpy(), counts * np.pi * data.sizes_G**2, rtol=0.01)

    def test_zero_size_gets_a_region(self):
        values = np.ones(len(XY))
        values[0] = 0
        data = prepare_layout_data(_points(value=values), "value", points=build_point_input(XY, BOUNDARY, "disk"))
        assert (data.source_gdf.area > 0).all()


class TestNormalization:
    @pytest.mark.parametrize("shapes", list(SHAPE_STRATEGIES))
    def test_total_symbol_area_is_the_area_of_the_boundary(self, shapes):
        values = np.arange(1.0, len(XY) + 1)
        data = prepare_layout_data(_points(value=values), "value", points=build_point_input(XY, BOUNDARY, shapes))
        assert np.pi * np.sum(data.sizes**2) == pytest.approx(BOUNDARY.area)
        assert data.total_area == BOUNDARY.area

    @pytest.mark.parametrize("shapes", list(SHAPE_STRATEGIES))
    def test_max_symbol_has_the_mean_area_of_the_boundary(self, shapes):
        values = np.arange(1.0, len(XY) + 1)
        data = prepare_layout_data(
            _points(value=values), "value", size_normalization="max", points=build_point_input(XY, BOUNDARY, shapes)
        )
        assert np.pi * data.sizes.max() ** 2 == pytest.approx(BOUNDARY.area / len(XY))

    def test_collapse_group_weights_by_the_sizes(self):
        xy = np.array([[1.0, 5], [3, 5], [9, 5], [9, 1]])
        gdf = _points(xy, value=[1.0, 9.0, 1.0, 1.0], g=["a", "a", "b", "b"])
        results = [
            prepare_layout_data(
                gdf, "value", group_by="g", collapse_group=1.0, points=build_point_input(xy, BOUNDARY, shapes)
            ).positions
            for shapes in SHAPE_STRATEGIES
        ]
        for other in results[1:]:
            np.testing.assert_array_equal(results[0], other)
        # sizes are sqrt of the values: the group a center lies at (1 * 1 + 3 * 9) / 10 along x
        assert results[0][0, 0] == pytest.approx(2.8)


class TestOptionAndPolygons:
    def test_option_picks_the_kind(self):
        assert resolve_point_shapes(get_layout("tiles"), "disk") == "disk"
        assert resolve_point_shapes(get_layout("centroid"), None) is None

    def test_unknown_kind_raises(self):
        with pytest.raises(ValueError, match="Unknown point_shapes"):
            resolve_point_shapes(get_layout("tiles"), "triangle")
        with pytest.raises(ValueError, match="Unknown point_shapes"):
            build_point_input(XY, BOUNDARY, "triangle")

    def test_all_points_without_a_value_raises(self):
        with (
            pytest.warns(UserWarning, match="Skipping"),
            pytest.raises(ValueError, match="No row is left"),
        ):
            create_layout(
                _points(value=[np.nan] * len(XY)), "value", layout="centroid", boundary=BOUNDARY, show_progress=False
            )

    def test_prepare_rejects_pre_scale_a_wrong_count_and_missing_values(self):
        points = build_point_input(XY, BOUNDARY)
        with pytest.raises(ValueError, match="pre_scale"):
            prepare_layout_data(_points(), pre_scale=True, points=points)
        with pytest.raises(ValueError, match="positions for"):
            prepare_layout_data(_points(XY[:5]), points=points)
        values = np.ones(len(XY))
        values[2] = np.nan
        with pytest.raises(ValueError, match="every row"):
            prepare_layout_data(_points(value=values), "value", points=points)

    def test_option_with_polygons_raises(self):
        gdf = gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)])
        with pytest.raises(ValueError, match="point_shapes is used with point input"):
            create_layout(gdf, layout="centroid", point_shapes="disk", show_progress=False)

    def test_weighted_adjacency_with_points_raises(self):
        with pytest.raises(ValueError, match="binary"):
            create_layout(
                _points(), layout="centroid", boundary=BOUNDARY, adjacency_mode="weighted", show_progress=False
            )

    def test_polygon_input_is_unchanged(self):
        gdf = gpd.GeoDataFrame(
            {"v": [1.0, 2.0, 3.0, 4.0]},
            geometry=[box(0, 0, 1, 1), box(1, 0, 3, 1), box(0, 1, 2, 3), box(2, 1, 3, 2)],
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            data = prepare_layout_data(gdf, "v")
        assert data.total_area is None
        assert not data.point_input
        assert np.pi * np.sum(data.sizes**2) == pytest.approx(gdf.area.sum())
        np.testing.assert_allclose(data.positions, [[0.5, 0.5], [2, 0.5], [1, 2], [2.5, 1.5]])
        assert data.adjacency[0, 1] == 1
        assert data.adjacency[0, 3] == 0
        assert data.source_gdf.geometry.equals(gdf.geometry)
        assert shapely.get_type_id(data.source_gdf.geometry.values).tolist() == [3, 3, 3, 3]


class TestBoundary:
    def test_boundary_as_a_geodataframe(self):
        frame = gpd.GeoDataFrame(geometry=[BOUNDARY])
        result = create_layout(_points(), layout="centroid", boundary=frame, show_progress=False)
        assert len(result.transforms) == len(XY)

    def test_boundary_without_area_raises(self):
        with pytest.raises(ValueError, match="no area"):
            create_layout(_points(), layout="centroid", boundary=Polygon([(0, 0), (1, 1), (2, 2)]), show_progress=False)

    def test_points_at_one_location_are_neighbors(self):
        adjacency = neighbor_graph(np.array([[5.0, 5], [5, 5], [5, 5]]), BOUNDARY)
        assert adjacency.sum() == 6

    def test_collapse_group_with_tile_count_keeps_the_points(self):
        gdf = _points(XY[:4], n=[2, 1, 3, 1], g=["a", "a", "b", "b"])
        data = prepare_layout_data(
            gdf, tile_count="n", collapse_group=1.0, points=build_point_input(XY[:4], BOUNDARY, "disk")
        )
        np.testing.assert_allclose(data.positions, np.repeat(XY[:4], [2, 1, 3, 1], axis=0))


# On the sphere: longitude and latitude of cities, a cluster across longitude 180 and one around the north pole
WORLD = np.array([
    (139.7, 35.7),
    (77.2, 28.6),
    (-46.6, -23.5),
    (31.2, 30.0),
    (-74.0, 40.7),
    (-0.1, 51.5),
    (151.2, -33.9),
    (-99.1, 19.4),
])
EARTH = shapely.box(-180, -90, 180, 90)
SPHERE_LAYOUTS = [name for name in LAYOUT_NAMES if _LAYOUT_REGISTRY[name].supports_sphere]
SPHERE_CASES = [
    (name, shapes)
    for name in SPHERE_LAYOUTS
    for shapes in (SHAPE_STRATEGIES if _LAYOUT_REGISTRY[name].needs_point_polygons else [None])
]


def _world(**columns):
    return gpd.GeoDataFrame(columns, geometry=[Point(p) for p in WORLD], crs=4326)


class TestEveryLayoutAndStrategyOnTheSphere:
    """Runs over every registered layout that has a sphere mode, with every kind of polygon it reads."""

    def test_there_are_layouts_on_the_sphere(self):
        assert SPHERE_CASES

    @pytest.mark.parametrize(("name", "shapes"), SPHERE_CASES)
    def test_layout_runs_and_keeps_the_points(self, name, shapes):
        gdf = _world(value=np.linspace(1, 4, len(WORLD)))
        result = create_layout(
            gdf,
            "value",
            layout=name,
            projection="sphere",
            size_normalization="max",
            point_shapes=shapes,
            show_progress=False,
        )
        assert len(result.transforms) == len(WORLD)
        assert result.projection == "sphere"
        np.testing.assert_allclose(result.positions, WORLD, atol=1e-6)

    @pytest.mark.parametrize("name", [n for n in SPHERE_LAYOUTS if not _LAYOUT_REGISTRY[n].needs_point_polygons])
    def test_an_option_for_a_layout_without_polygons_raises(self, name):
        with pytest.raises(ValueError, match="has no effect"):
            create_layout(_world(), layout=name, projection="sphere", point_shapes="disk", show_progress=False)

    @pytest.mark.parametrize("name", [n for n in LAYOUT_NAMES if n not in SPHERE_LAYOUTS])
    def test_a_layout_without_a_sphere_mode_raises(self, name):
        with pytest.raises(ValueError, match="sphere"):
            create_layout(_world(), layout=name, projection="sphere", show_progress=False)

    @pytest.mark.parametrize("shapes", list(SHAPE_STRATEGIES))
    def test_sizes_and_neighbors_do_not_depend_on_the_shapes(self, shapes):
        gdf = _world(value=np.linspace(1, 4, len(WORLD)))
        reference = prepare_layout_data(gdf, "value", points=build_sphere_point_input(WORLD, EARTH, None))
        data = prepare_layout_data(gdf, "value", points=build_sphere_point_input(WORLD, EARTH, shapes))
        np.testing.assert_array_equal(data.sizes, reference.sizes)
        np.testing.assert_array_equal(data.adjacency, reference.adjacency)
        np.testing.assert_array_equal(data.positions, reference.positions)

    @pytest.mark.parametrize("shapes", list(SHAPE_STRATEGIES))
    def test_normalization_uses_the_area_of_the_boundary_on_the_earth(self, shapes):
        gdf = _world(value=np.arange(1.0, len(WORLD) + 1))
        points = build_sphere_point_input(WORLD, EARTH, shapes)
        assert points.total_area == pytest.approx(4 * np.pi * RADIUS**2)
        total = prepare_layout_data(gdf, "value", points=points)
        assert np.pi * np.sum(total.sizes**2) == pytest.approx(points.total_area)
        largest = prepare_layout_data(gdf, "value", size_normalization="max", points=points)
        assert np.pi * largest.sizes.max() ** 2 == pytest.approx(points.total_area / len(WORLD))

    def test_collapse_group_weights_by_the_sizes(self):
        gdf = _world(value=[1.0, 9.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], g=list("aabbbbbb"))
        data = prepare_layout_data(
            gdf, "value", group_by="g", collapse_group=1.0, points=build_sphere_point_input(WORLD, EARTH, None)
        )
        from carto_flow.symbol_cartogram.layouts._sphere import sphere_data

        shifted = sphere_data(data, 1.0, None, AdjacencyMode.BINARY)
        # group a: the second point has nine times the area, so the collapsed position lies nearer to it
        a = _unit(WORLD[:2])
        weights = data.sizes[:2] ** 2
        mean = (weights[:, None] * a).sum(axis=0)
        np.testing.assert_allclose(shifted.positions[0], mean / np.linalg.norm(mean), atol=1e-9)


def _unit(lonlat):
    lon, lat = np.radians(lonlat).T
    return np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


class TestNeighborGraphOnTheSphere:
    def test_symmetric_binary_without_a_diagonal(self):
        adjacency = neighbor_graph_on_sphere(WORLD, EARTH)
        np.testing.assert_array_equal(adjacency, adjacency.T)
        assert set(np.unique(adjacency)) <= {0.0, 1.0}
        assert (np.diag(adjacency) == 0).all()

    def test_every_edge_is_a_border_of_two_cells(self):
        rng = np.random.default_rng(5)
        xy = np.column_stack([rng.uniform(-180, 180, 40), np.degrees(np.arcsin(rng.uniform(-1, 1, 40)))])
        adjacency = neighbor_graph_on_sphere(xy, EARTH)
        cells = point_cells_on_sphere(xy, EARTH)
        i, j = np.nonzero(np.triu(adjacency))
        assert len(i) >= len(xy)
        # cells that share a border: the borders are great circles, so the cells touch in more than a point
        assert all(shapely.intersection(cells[a], cells[b]).length > 0 for a, b in zip(i, j, strict=True))

    def test_points_across_longitude_180_are_neighbors(self):
        xy = np.array([[179.0, 10.0], [-179.0, 10.0], [0.0, 10.0], [90.0, 10.0], [-90.0, 10.0]])
        adjacency = neighbor_graph_on_sphere(xy, EARTH)
        assert adjacency[0, 1] == 1
        assert adjacency[0, 2] == 0  # 180 degrees apart, with the points of 90 and -90 between

    def test_points_around_a_pole_are_neighbors_across_it(self):
        xy = np.array([[0.0, 85.0], [180.0, 85.0], [90.0, 70.0], [-90.0, 70.0], [0.0, -40.0]])
        adjacency = neighbor_graph_on_sphere(xy, EARTH)
        assert adjacency[0, 1] == 1  # 10 degrees apart over the pole, 170 along the meridian circle of latitude

    def test_a_point_in_the_disk_on_an_arc_removes_it(self):
        xy = np.array([[-30.0, 0.0], [30.0, 0.0], [0.0, 5.0]])
        adjacency = neighbor_graph_on_sphere(xy, EARTH)
        assert adjacency[0, 1] == 0
        assert adjacency[0, 2] == adjacency[1, 2] == 1

    def test_arcs_leave_the_boundary_only_where_it_allows(self):
        # two bands of the earth joined at the west: the arc between the eastern points crosses the gap
        boundary = shapely.union_all([
            shapely.box(-60, 20, 60, 60),
            shapely.box(-60, -60, 60, -20),
            shapely.box(-60, -60, -40, 60),
        ])
        xy = np.array([[50.0, 40.0], [50.0, -40.0], [-50.0, 40.0], [-50.0, -40.0]])
        adjacency = neighbor_graph_on_sphere(xy, boundary)
        assert adjacency[0, 1] == 0
        assert adjacency[0, 2] == adjacency[1, 3] == adjacency[2, 3] == 1

    def test_coincident_points_are_neighbors_of_each_other_and_share_the_neighbors(self):
        xy = np.array([[10.0, 20], [10, 20], [100, 0], [-100, 30]])
        adjacency = neighbor_graph_on_sphere(xy, EARTH)
        assert adjacency[0, 1] == 1
        np.testing.assert_array_equal(adjacency[0, 2:], adjacency[1, 2:])
        assert adjacency[0, 2:].sum() > 0

    def test_points_on_a_great_circle_are_chained(self):
        xy = np.array([[0.0, 0], [40, 0], [-40, 0], [180, 0]])
        adjacency = neighbor_graph_on_sphere(xy, EARTH)
        assert adjacency.sum() == 8  # a ring of four
        assert adjacency[0, 1] == adjacency[0, 2] == adjacency[1, 3] == adjacency[2, 3] == 1

    def test_one_and_two_points(self):
        assert neighbor_graph_on_sphere(np.array([[5.0, 5]]), EARTH).sum() == 0
        assert neighbor_graph_on_sphere(np.array([[2.0, 5], [80, 5]]), EARTH).sum() == 2


class TestShapesOnTheSphere:
    def test_a_disk_has_the_area_of_its_symbols_anywhere(self):
        xy = np.array([[0.0, 0.0], [179.5, 10.0], [20.0, 89.0], [-100.0, -85.0]])
        radii = np.array([5e5, 8e5, 1e6, 2e5])
        caps = disk_shapes_on_sphere(xy, radii, EARTH)
        plane = to_plane(gpd.GeoDataFrame(geometry=caps, crs=4326))
        np.testing.assert_allclose(plane.area.to_numpy(), np.pi * radii**2, rtol=0.01)

    def test_a_disk_is_centered_on_its_point(self):
        xy = np.array([[179.5, 10.0], [20.0, 89.0]])
        caps = disk_shapes_on_sphere(xy, np.array([5e5, 5e5]), EARTH)
        for cap, (lon, lat) in zip(caps, xy, strict=True):
            assert cap.intersects(Point(lon, lat))

    def test_a_disk_larger_than_a_hemisphere_raises(self):
        with pytest.raises(ValueError, match="hemisphere"):
            disk_shapes_on_sphere(np.array([[0.0, 0.0]]), np.array([2.0 * RADIUS]), EARTH)

    def test_cells_hold_their_points_and_fill_the_boundary(self):
        cells = cell_shapes_on_sphere(WORLD, np.zeros(len(WORLD)), EARTH)
        assert all(cell.intersects(Point(p)) for cell, p in zip(cells, WORLD, strict=True))
        plane = to_plane(gpd.GeoDataFrame(geometry=cells, crs=4326))
        assert plane.area.sum() == pytest.approx(4 * np.pi * RADIUS**2, rel=1e-6)

    @pytest.mark.parametrize("shapes", list(SHAPE_STRATEGIES))
    def test_polygons_of_a_point_input_are_in_the_plane_of_the_sphere(self, shapes):
        gdf = _world(value=np.arange(1.0, len(WORLD) + 1))
        data = prepare_layout_data(gdf, "value", points=build_sphere_point_input(WORLD, EARTH, shapes))
        areas = shapely.area(np.asarray(data.source_gdf.geometry.values, dtype=object))
        assert (areas > 0).all()
        if shapes == "disk":
            np.testing.assert_allclose(areas, np.pi * data.sizes**2, rtol=0.01)

    def test_a_boundary_of_a_smaller_area_sets_the_area_to_cover(self):
        boundary = shapely.box(-10, 40, 20, 60)
        points = build_sphere_point_input(np.array([[0.0, 45.0], [10.0, 50.0]]), boundary)
        share = (np.sin(np.radians(60)) - np.sin(np.radians(40))) * 30 / 360 / 2
        assert points.total_area == pytest.approx(share * 4 * np.pi * RADIUS**2, rel=0.01)

    def test_unknown_kind_raises(self):
        with pytest.raises(ValueError, match="Unknown point_shapes"):
            build_sphere_point_input(WORLD, EARTH, "triangle")

    def test_one_point_and_the_whole_earth_raises(self):
        with pytest.raises(ValueError, match="pass a boundary"):
            build_sphere_point_input(WORLD[:1], EARTH)
