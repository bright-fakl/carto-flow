"""Point input: the neighbor graph, the shape strategies and what the layouts take from them."""

import warnings

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import Point, Polygon, box

from carto_flow.symbol_cartogram import create_layout, get_layout, prepare_layout_data
from carto_flow.symbol_cartogram.layouts._points import (
    SHAPE_STRATEGIES,
    build_point_input,
    disk_shapes,
    neighbor_graph,
    resolve_point_shapes,
)
from carto_flow.symbol_cartogram.layouts.base import _LAYOUT_REGISTRY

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
