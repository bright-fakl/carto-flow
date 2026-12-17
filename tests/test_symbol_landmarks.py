"""Landmarks in symbol cartograms, and polygon landmarks."""

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, MultiPolygon, Point, box

from carto_flow.geo_utils.landmarks import place_landmarks
from carto_flow.symbol_cartogram import SymbolCartogram, create_symbol_cartogram
from carto_flow.voronoi_cartogram import create_voronoi_cartogram


def regions():
    geometries = [box(0, 0, 10, 10), box(10, 0, 20, 10), box(0, 10, 10, 20), box(10, 10, 20, 20)]
    return gpd.GeoDataFrame({"v": [1.0, 2.0, 3.0, 4.0]}, geometry=geometries)


def cities():
    xy = [(2, 2), (8, 8), (15, 5), (5, 15), (15, 15), (50, 50)]
    return gpd.GeoDataFrame({"name": list("abcdef")}, geometry=[Point(p) for p in xy])


def create(layout="packing", gdf=None, landmarks=None, **kwargs):
    return create_symbol_cartogram(
        regions() if gdf is None else gdf,
        "v",
        layout=layout,
        landmarks={"marks": cities() if landmarks is None else landmarks},
        show_progress=False,
        **kwargs,
    )


def symbol_of(result, i):
    return result.symbols.geometry[result.symbols["original_index"] == i].union_all()


class TestMapping:
    cell = shapely.Point(100, 100).buffer(4)

    def test_polygon_ends_in_the_cell(self):
        (out,) = place_landmarks([box(2, 2, 8, 8)], [box(0, 0, 10, 10)], [self.cell])
        assert out.area > 0
        assert out.difference(self.cell).area < 0.01 * out.area

    def test_polygons_that_tile_the_region_fill_the_cell(self):
        parts = [box(0, 0, 5, 10), box(5, 0, 10, 10)]
        out = place_landmarks(parts, [box(0, 0, 10, 10)], [self.cell])
        assert shapely.union_all(out).area == pytest.approx(self.cell.area, rel=0.08)
        assert out[0].centroid.x < out[1].centroid.x

    def test_polygon_outside_all_regions_stays(self):
        far = box(40, 40, 41, 41)
        (out,) = place_landmarks([far], [box(0, 0, 10, 10)], [self.cell])
        assert out.equals(far)

    def test_part_on_an_island_keeps_its_shape(self):
        island = box(10.2, 4.5, 11.2, 5.5)
        region = MultiPolygon([box(0, 0, 10, 10), island])
        cell = box(0, 0, 40, 40)
        (out,) = place_landmarks([island], [region], [cell])
        factor = 4.0
        assert out.area == pytest.approx(island.area * factor**2)

    def test_part_on_an_island_is_clipped_to_the_cell(self):
        island = box(10.5, 0, 16.5, 6)
        region = MultiPolygon([box(0, 0, 10, 10), island])
        (out,) = place_landmarks([island], [region], [self.cell])
        assert out.area > 0
        assert out.difference(self.cell.buffer(1e-6)).area < 1e-6

    def test_points_and_polygons_keep_their_order(self):
        out = place_landmarks([box(1, 1, 3, 3), Point(5, 5)], [box(0, 0, 10, 10)], [self.cell])
        assert [g.geom_type for g in out] == ["Polygon", "Point"]


class TestSymbols:
    @pytest.mark.parametrize("layout", ["packing", "centroid", "tiles"])
    def test_points_end_in_the_symbol_of_their_region(self, layout):
        result = create(layout)
        for point, region in zip(result.landmarks["marks"].geometry[:5], [0, 0, 1, 2, 3], strict=True):
            assert symbol_of(result, region).buffer(1e-6).contains(point)

    def test_point_outside_all_regions_stays(self):
        assert create().landmarks["marks"].geometry.iloc[5] == Point(50, 50)

    def test_columns_and_index_are_kept(self):
        marks = cities().set_index("name", drop=False)
        result = create(landmarks=marks)
        assert list(result.landmarks["marks"].index) == list("abcdef")
        assert list(result.landmarks["marks"]["name"]) == list("abcdef")

    def test_polygon_landmarks(self):
        marks = gpd.GeoDataFrame(geometry=[box(1, 1, 9, 9), box(11, 11, 19, 19)])
        result = create(landmarks=marks)
        for polygon, region in zip(result.landmarks["marks"].geometry, [0, 3], strict=True):
            assert polygon.difference(symbol_of(result, region)).area < 0.02 * polygon.area

    def test_several_symbols_per_region(self):
        gdf = regions().assign(n=[2, 3, 2, 3])
        result = create_symbol_cartogram(
            gdf, layout="tiles", tile_count="n", landmarks={"marks": cities()}, show_progress=False
        )
        for point, region in zip(result.landmarks["marks"].geometry[:5], [0, 0, 1, 2, 3], strict=True):
            assert symbol_of(result, region).buffer(1e-6).contains(point)

    def test_restyle_moves_the_landmarks(self):
        result = create()
        small = result.restyle(scale=0.3)
        assert not small.landmarks["marks"].geometry.iloc[0].equals(result.landmarks["marks"].geometry.iloc[0])
        assert symbol_of(small, 0).buffer(1e-6).contains(small.landmarks["marks"].geometry.iloc[0])

    def test_rows_without_a_value(self):
        gdf = regions()
        gdf.loc[0, "v"] = None
        with pytest.warns(UserWarning, match="null values"):
            result = create(gdf=gdf)
        assert result.landmarks["marks"].geometry.iloc[0] == Point(2, 2)
        assert symbol_of(result, 0).buffer(1e-6).contains(result.landmarks["marks"].geometry.iloc[2])

    def test_save_and_load(self, tmp_path):
        result = create()
        result.save(tmp_path / "symbols.json")
        loaded = SymbolCartogram.load(tmp_path / "symbols.json")
        assert loaded.landmarks["marks"].geom_equals_exact(result.landmarks["marks"], tolerance=1e-6).all()
        assert loaded.restyle(scale=0.5).landmarks is not None

    def test_without_landmarks(self):
        result = create_symbol_cartogram(regions(), "v", show_progress=False)
        assert result.landmarks is None

    def test_landmarks_are_returned_in_the_crs_of_the_input(self):
        gdf = regions().set_crs(4326)
        with pytest.warns(UserWarning, match="equal-area"):
            result = create(gdf=gdf, landmarks=cities()[:5].set_crs(4326))
        assert result.landmarks["marks"].crs == gdf.crs


class TestInvalid:
    def test_lines(self):
        marks = gpd.GeoDataFrame(geometry=[LineString([(0, 0), (1, 1)])])
        with pytest.raises(ValueError, match="points, polygons or multipolygons"):
            create(landmarks=marks)

    def test_other_crs(self):
        with pytest.raises(ValueError, match="same CRS"):
            create(gdf=regions().set_crs(3035), landmarks=cities()[:5].set_crs(4326))

    def test_sphere(self):
        with pytest.raises(ValueError, match="sphere"):
            create(gdf=regions().set_crs(4326), landmarks=cities().set_crs(4326), projection="sphere")


def test_polygon_landmarks_in_a_voronoi_cartogram():
    marks = gpd.GeoDataFrame(geometry=[box(2, 2, 8, 8)])
    result = create_voronoi_cartogram(regions(), weights="v", landmarks={"marks": marks})
    polygon = result.landmarks["marks"].geometry.iloc[0]
    assert polygon.difference(result.cells[0]).area < 0.02 * polygon.area


class TestRegionsWithSeveralMainParts:
    """A mainland and a large island go to the matching parts of the cell."""

    @staticmethod
    def parts(owner):
        region = shapely.union_all([box(0, 0, 10, 10), box(20, 12, 26, 18)])  # 100 and 36 of area
        cell = shapely.union_all([box(0, 0, 11, 11), box(0, 30, 7, 37)])  # 121 and 49
        return region, cell

    def test_points_go_to_their_part(self):
        from carto_flow.geo_utils.landmarks import place_landmarks

        region, cell = self.parts(None)
        points = np.array([shapely.Point(5, 5), shapely.Point(23, 15)], dtype=object)
        main, island = shapely.get_parts(cell)
        main, island = (main, island) if main.area > island.area else (island, main)
        placed = place_landmarks(points, [region], [cell])
        assert main.contains(placed[0])
        assert island.contains(placed[1])

    def test_polygons_go_to_their_part(self):
        from carto_flow.geo_utils.landmarks import place_landmarks

        region, cell = self.parts(None)
        counties = np.array([box(1, 1, 9, 9), box(21, 13, 25, 17)], dtype=object)
        placed = place_landmarks(counties, [region], [cell])
        main, island = sorted(shapely.get_parts(cell), key=shapely.area, reverse=True)
        assert main.buffer(1e-6).contains(placed[0])
        assert island.buffer(1e-6).contains(placed[1])
        assert placed[1].area > 0.5 * 16  # not squeezed

    def test_one_cell_part_keeps_the_map_to_the_main_part(self):
        from carto_flow.geo_utils.landmarks import place_landmarks

        region, _ = self.parts(None)
        cell = box(0, 0, 11, 11)
        placed = place_landmarks(np.array([shapely.Point(23, 15)], dtype=object), [region], [cell])
        assert cell.buffer(1e-6).contains(placed[0])


def test_landmarks_fall_back_when_the_outline_cannot_be_meshed(monkeypatch):
    """A region outline that the mesh cannot follow gives the position relative to the bounding box."""
    from carto_flow.geo_utils import disk_map

    def too_large(*args, **kwargs):
        raise disk_map._MeshTooLarge

    monkeypatch.setattr(disk_map, "_triangulate", too_large)
    region, cell = box(0, 0, 10, 10), box(100, 100, 120, 130)
    placed = place_landmarks([Point(5, 5), Point(1, 9)], [region], [cell])
    np.testing.assert_allclose([p.coords[0] for p in placed], [(110, 115), (102, 127)])
