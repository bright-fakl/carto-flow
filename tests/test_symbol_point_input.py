"""Point geometries with a boundary as input to the symbol cartograms."""

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import Point, box

from carto_flow.geo_utils.plane import RADIUS, to_plane
from carto_flow.symbol_cartogram import TileLayout, create_layout, create_symbol_cartogram
from carto_flow.symbol_cartogram.layouts._points import point_cells, point_cells_on_sphere

BOUNDARY = box(0, 0, 10, 10)
LAYOUTS = ["packing", "centroid", "tiles"]


def _points(xy=((2, 2), (8, 2), (2, 8), (8, 8)), crs=None, **columns):
    return gpd.GeoDataFrame(columns, geometry=[Point(p) for p in xy], crs=crs)


def _create(gdf, size=None, **kwargs):
    kwargs.setdefault("boundary", BOUNDARY)
    return create_symbol_cartogram(gdf, size, show_progress=False, **kwargs)


class TestCells:
    def test_cells_partition_the_boundary_in_point_order(self):
        xy = np.array([[8.0, 8.0], [2.0, 2.0], [8.0, 2.0], [2.0, 8.0]])
        cells = point_cells(xy, BOUNDARY)
        assert sum(c.area for c in cells) == pytest.approx(100)
        assert all(cell.contains(Point(p)) for cell, p in zip(cells, xy, strict=True))

    def test_coincident_points_get_their_own_cells(self):
        cells = point_cells(np.array([[5.0, 5.0], [5.0, 5.0], [5.0, 5.0]]), BOUNDARY)
        assert all(c.area > 0 for c in cells)
        assert shapely.union_all(cells).area == pytest.approx(100)

    def test_single_point_gets_the_boundary(self):
        assert point_cells(np.array([[3.0, 3.0]]), BOUNDARY)[0].equals(BOUNDARY)


class TestLayouts:
    @pytest.mark.parametrize("layout", LAYOUTS)
    def test_one_symbol_per_point(self, layout):
        result = _create(_points(), layout=layout)
        assert len(result.symbols) == 4
        assert (result.symbols.area > 0).all()

    @pytest.mark.parametrize("layout", ["packing", "centroid"])
    def test_symbol_area_is_normalized_to_the_boundary(self, layout):
        result = _create(_points(value=[1, 2, 3, 4]), "value", layout=layout)
        assert result.symbols.area.sum() == pytest.approx(100, rel=0.05)

    def test_positions_are_the_points(self):
        xy = ((1, 1), (9, 2), (2, 7), (7, 9))
        layout_result = create_layout(_points(xy), boundary=BOUNDARY, layout="centroid", show_progress=False)
        np.testing.assert_allclose(layout_result.positions, xy)

    def test_tiles_stay_in_the_boundary(self):
        circle = Point(0, 0).buffer(10)
        rng = np.random.default_rng(1)
        gdf = _points(rng.uniform(-5, 5, (30, 2)))
        result = _create(gdf, layout="tiles", boundary=circle)
        centers = shapely.centroid(np.asarray(result.symbols.geometry.values))
        assert shapely.contains(circle, centers).all()

    def test_tile_count(self):
        result = _create(_points(n=[1, 2, 3, 4]), layout="tiles", tile_count="n")
        assert len(result.symbols) == 10

    def test_group_by(self):
        xy = [(x, y) for x in range(1, 10, 2) for y in range(1, 10, 2)]
        result = _create(_points(xy, g=["a" if x < 5 else "b" for x, _ in xy]), layout="tiles", group_by="g")
        assert len(result.symbols) == 25

    def test_explicit_compactness_is_kept(self):
        result = _create(_points(), layout=TileLayout(compactness=0.0))
        assert len(result.symbols) == 4

    def test_rows_without_a_value_are_dropped(self):
        with pytest.warns(UserWarning, match="Skipping 1 rows with null values"):
            result = _create(_points(value=[1.0, np.nan, 3.0, 4.0]), "value", layout="centroid")
        assert len(result.symbols) == 3
        assert result.symbols.area.sum() == pytest.approx(100, rel=0.05)


class TestPointsOutside:
    XY = ((2, 2), (15, 5), (2, 8), (8, 8), (8, 2))

    @pytest.mark.parametrize("layout", LAYOUTS)
    def test_they_are_ignored(self, layout):
        gdf = _points(self.XY, name=list("abcde"))
        with pytest.warns(UserWarning, match="Ignoring 1 of 5 points that lie outside the boundary"):
            result = _create(gdf, layout=layout)
        assert sorted(result.to_geodataframe()["name"]) == list("acde")

    def test_symbol_area_is_that_of_the_boundary(self):
        with pytest.warns(UserWarning, match="outside the boundary"):
            result = _create(_points(self.XY), layout="centroid")
        assert result.symbols.area.sum() == pytest.approx(100, rel=0.05)

    def test_together_with_rows_without_a_value(self):
        gdf = _points(self.XY, name=list("abcde"), value=[1.0, 2.0, np.nan, 4.0, 5.0])
        with (
            pytest.warns(UserWarning, match="outside the boundary"),
            pytest.warns(UserWarning, match="Skipping 1 rows with null values"),
        ):
            result = _create(gdf, "value", layout="centroid")
        assert sorted(result.to_geodataframe()["name"]) == list("ade")

    def test_point_on_the_outline_is_kept(self):
        result = _create(_points(((0, 5), (5, 5))), layout="centroid")
        assert len(result.symbols) == 2

    def test_no_point_inside_raises(self):
        with pytest.raises(ValueError, match="None of the 2 points lies inside the boundary"):
            _create(_points(((15, 5), (20, 5))))


class TestCoordinateSystems:
    def test_lonlat_points_with_a_projected_boundary(self):
        outline = gpd.GeoSeries([box(5, 50, 8, 53)], crs=4326)
        gdf = _points(((5.5, 50.5), (7.5, 50.5), (6.5, 52.5)), crs=4326)
        with pytest.warns(UserWarning, match="equal-area"):
            result = _create(gdf, layout="centroid", boundary=outline.to_crs(3857))
        area = result.symbols.to_crs(6933).area.sum()
        assert area == pytest.approx(outline.to_crs(6933).area.sum(), rel=0.1)

    def test_crs_on_one_side_only_raises(self):
        with pytest.raises(ValueError, match="both have a coordinate system"):
            _create(_points(), boundary=gpd.GeoSeries([BOUNDARY], crs=3857))


class TestInvalid:
    def test_points_without_boundary(self):
        with pytest.raises(ValueError, match="Point input needs a boundary"):
            _create(_points(), boundary=None)

    def test_boundary_with_polygons(self):
        gdf = gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1)])
        with pytest.raises(ValueError, match="boundary is used with point input"):
            _create(gdf)

    def test_mixed_geometries(self):
        gdf = gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1), Point(2, 2)])
        with pytest.raises(ValueError, match="mixes 1 point"):
            _create(gdf)

    def test_boundary_that_is_not_a_polygon(self):
        with pytest.raises(ValueError, match="must be a polygon or multipolygon"):
            _create(_points(), boundary=Point(0, 0))

    def test_pre_scale(self):
        with pytest.raises(ValueError, match="pre_scale"):
            _create(_points(), pre_scale=True)


WORLD = ((139.7, 35.7), (77.2, 28.6), (-46.6, -23.5), (31.2, 30.0), (-74.0, 40.7), (-0.1, 51.5), (151.2, -33.9))
PACIFIC = ((178, -18), (-172, -14), (175, -37), (-176, -30))
ARCTIC = ((0, 75), (90, 70), (180, 80), (-90, 65), (20, 89))


def _earth_share(cells):
    plane = to_plane(gpd.GeoDataFrame(geometry=cells, crs=4326))
    return plane.area.to_numpy() / (4 * np.pi * RADIUS**2)


class TestSphere:
    def test_cells_hold_the_points_closest_by_great_circle(self):
        xy = np.array(WORLD, dtype=float)
        cells = point_cells_on_sphere(xy, box(-180, -90, 180, 90))
        assert _earth_share(cells).sum() == pytest.approx(1)

        def vectors(lon, lat):
            lon, lat = np.radians(lon), np.radians(lat)
            return np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])

        rng = np.random.default_rng(0)
        lon, lat = rng.uniform(-180, 180, 500), np.degrees(np.arcsin(rng.uniform(-1, 1, 500)))
        nearest = np.argmax(vectors(lon, lat) @ vectors(*xy.T).T, axis=1)
        assert all(cells[i].intersects(Point(x, y)) for i, x, y in zip(nearest, lon, lat, strict=True))

    def test_coincident_points_get_their_own_cells(self):
        cells = point_cells_on_sphere(np.array([[10.0, 50.0]] * 3 + [[100.0, 0.0]]), box(-180, -90, 180, 90))
        assert (_earth_share(cells) > 0).all()
        assert _earth_share(cells).sum() == pytest.approx(1)

    @pytest.mark.parametrize("layout", ["packing", "centroid"])
    def test_whole_earth_without_boundary(self, layout):
        gdf = _points(WORLD, crs=4326, value=range(1, 8))
        result = create_symbol_cartogram(
            gdf, "value", layout=layout, projection="sphere", size_normalization="max", show_progress=False
        )
        out = result.to_geodataframe()
        assert result.projection == "sphere"
        assert out.crs == gdf.crs
        # the largest symbol has the area of a mean cell
        assert _earth_share(out.geometry.values).max() == pytest.approx(1 / 7, rel=0.01)

    def test_auto_takes_points_spread_over_the_earth_to_the_sphere(self):
        gdf = _points(WORLD, crs=4326, value=range(1, 8))
        with pytest.warns(UserWarning, match="on the sphere"):
            result = create_symbol_cartogram(gdf, "value", size_normalization="max", show_progress=False)
        assert result.projection == "sphere"

    def test_compact_points_need_a_boundary(self):
        with pytest.warns(UserWarning, match="equal-area"), pytest.raises(ValueError, match="needs a boundary"):
            create_symbol_cartogram(_points(((6, 51), (7, 52)), crs=4326), show_progress=False)

    @pytest.mark.parametrize(
        ("points", "boundary"),
        [(PACIFIC, box(150, -45, 210, 0)), (ARCTIC, box(-180, 60, 180, 90))],
        ids=["antimeridian", "pole"],
    )
    def test_boundary_sets_the_scale(self, points, boundary):
        result = _create(_points(points, crs=4326), boundary=boundary, projection="sphere")
        outline = shapely.union_all(
            [box(150, -45, 180, 0), box(-180, -45, -150, 0)] if boundary.bounds[2] == 210 else [boundary]
        )
        assert len(result.symbols) == len(points)
        total = _earth_share(result.to_geodataframe().geometry.values).sum()
        assert total == pytest.approx(_earth_share([shapely.segmentize(outline, 0.5)]).sum(), rel=0.01)

    def test_projected_points(self):
        gdf = _points(WORLD, crs=4326).to_crs(8857)
        result = create_symbol_cartogram(gdf, projection="sphere", layout="centroid", show_progress=False)
        assert result.to_geodataframe().crs == gdf.crs

    def test_points_outside_the_boundary_are_ignored(self):
        with pytest.warns(UserWarning, match="Ignoring 1 of 3 points"):
            result = _create(
                _points(((6, 51), (7, 52), (100, 0)), crs=4326), boundary=box(5, 50, 8, 53), projection="sphere"
            )
        assert len(result.symbols) == 2

    def test_one_point_on_the_whole_earth_raises(self):
        with pytest.raises(ValueError, match="pass a boundary"):
            create_symbol_cartogram(_points(((6, 51),), crs=4326), projection="sphere", show_progress=False)
