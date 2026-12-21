"""Tests for rectangles with an aspect ratio per region: a column, an array or a ratio derived from the geometry."""

import json

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import MultiPolygon, Point, Polygon, box

from carto_flow.symbol_cartogram import (
    CentroidLayout,
    LayoutResult,
    PackingLayout,
    RectangleSymbol,
    Styling,
    TileLayout,
    create_layout,
    create_symbol_cartogram,
)
from carto_flow.symbol_cartogram.layouts._aspect import ASPECT_RANGE, GEOMETRY_ASPECTS, geometry_aspects
from carto_flow.symbol_cartogram.layouts._pairs import symbol_extents

LAYOUTS = [CentroidLayout, PackingLayout]
RULES = ["axis", "axis_min", "line"]


def regions(n=30, seed=1):
    """Boxes of varying shape on a jittered grid, with a value and a ratio column."""
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, 5, (n, 2))
    width, height = rng.uniform(0.5, 2.0, n), rng.uniform(0.5, 2.0, n)
    geoms = [box(x, y, x + w, y + h) for (x, y), w, h in zip(xy, width, height, strict=True)]
    return gpd.GeoDataFrame({"v": rng.uniform(1, 20, n), "r": rng.uniform(0.4, 2.5, n)}, geometry=geoms)


def positions(result):
    return np.array([t.position for t in result.transforms])


def gap(result, aspect, rule="axis"):
    """Smallest distance beyond the reach over all pairs, along the line of the push rule."""
    pos = positions(result)
    half = symbol_extents(result.sizes, "rectangle", aspect)
    diff = np.abs(pos[:, None] - pos[None, :])
    reach = half[:, None] + half[None, :]
    if rule == "line":
        dist = np.linalg.norm(diff, axis=2)
        with np.errstate(divide="ignore", invalid="ignore"):
            touch = np.nanmin(np.where(diff > 0, reach / (diff / dist[..., None]), np.inf), axis=2)
        out = dist - touch
    else:
        out = (diff - reach).max(axis=2)
    np.fill_diagonal(out, np.inf)
    return out.min()


def shapes(cartogram):
    """Width / height and area of every symbol polygon."""
    bounds = shapely.bounds(np.asarray(cartogram.symbols.geometry.values))
    return (bounds[:, 2] - bounds[:, 0]) / (bounds[:, 3] - bounds[:, 1]), shapely.area(
        cartogram.symbols.geometry.values
    )


class TestGeometryAspects:
    def test_geometry_is_the_box_of_the_largest_polygon(self):
        main, island = box(0, 0, 4, 2), box(100, 100, 101, 107)
        region = MultiPolygon([main, island])
        assert geometry_aspects([region], "geometry").tolist() == [2.0]
        # the island has the smaller area but the box of the whole region reaches it
        assert geometry_aspects([region], "bbox").tolist() == [pytest.approx(101 / 107)]

    def test_geometry_is_not_clipped_and_bbox_and_moments_are(self):
        wide = box(0, 0, 10, 1)
        assert geometry_aspects([wide], "geometry").tolist() == [10.0]
        assert geometry_aspects([wide], "bbox").tolist() == [ASPECT_RANGE[1]]
        assert geometry_aspects([wide], "moments").tolist() == [ASPECT_RANGE[1]]
        tall = box(0, 0, 1, 10)
        assert geometry_aspects([tall], "bbox").tolist() == [pytest.approx(1 / 3)]

    def test_moments_of_a_rectangle_are_its_sides_and_ignore_translation(self):
        for ratio in (0.5, 1.0, 2.5):
            far = shapely.affinity.translate(box(0, 0, ratio, 1), 5e6, -3e6)
            assert geometry_aspects([far], "moments")[0] == pytest.approx(ratio)

    def test_moments_follow_the_mass_not_the_box(self):
        # an L shape: a wide bar and a short leg; the box is square, the mass is wider than tall
        bar_and_leg = Polygon([(0, 0), (4, 0), (4, 1), (1, 1), (1, 4), (0, 4)])
        assert geometry_aspects([bar_and_leg], "bbox")[0] == pytest.approx(1.0)
        assert geometry_aspects([bar_and_leg], "moments")[0] == pytest.approx(1.0)  # symmetric L: equal spread
        wide = Polygon([(0, 0), (6, 0), (6, 1), (1, 1), (1, 3), (0, 3)])
        assert geometry_aspects([wide], "moments")[0] > 1.0

    def test_moments_subtract_holes_and_add_parts(self):
        frame = Polygon(box(0, 0, 4, 2).exterior.coords, [box(1, 0.5, 3, 1.5).exterior.coords])
        assert geometry_aspects([frame], "moments")[0] == pytest.approx(2.0)
        two = MultiPolygon([box(0, 0, 1, 1), box(3, 0, 4, 1)])
        assert geometry_aspects([two], "moments")[0] == pytest.approx(3.0)  # clipped; the spread is wider than 3

    @pytest.mark.parametrize("source", GEOMETRY_ASPECTS)
    def test_empty_and_degenerate_regions_have_the_ratio_one(self, source):
        degenerate = [Polygon(), Polygon([(0, 0), (1, 0), (2, 0)]), box(0, 0, 1, 1)]
        assert geometry_aspects(degenerate, source).tolist()[:2] == [1.0, 1.0]

    def test_unknown_name_raises(self):
        with pytest.raises(ValueError, match="Unknown aspect"):
            geometry_aspects([box(0, 0, 1, 1)], "diagonal")


@pytest.mark.parametrize("layout", LAYOUTS)
class TestPerRegionRatios:
    def test_column_and_array_give_the_same_layout(self, layout):
        gdf = regions()
        by_column = create_layout(gdf, "v", aspect="r", layout=layout(shape="rectangle"), show_progress=False)
        by_array = create_layout(
            gdf, "v", aspect=gdf["r"].to_numpy(), layout=layout(shape="rectangle"), show_progress=False
        )
        assert np.array_equal(positions(by_column), positions(by_array))
        assert np.array_equal(by_column.aspects, gdf["r"].to_numpy())

    @pytest.mark.parametrize("rule", RULES)
    def test_no_overlap_and_the_spacing_is_kept(self, layout, rule):
        gdf = regions()
        result = create_layout(
            gdf, "v", aspect="r", layout=layout(shape="rectangle", push_rule=rule, spacing=0.05), show_progress=False
        )
        assert result.converged
        assert gap(result, gdf["r"].to_numpy(), rule) >= 0.04 * result.sizes.mean()

    def test_each_region_has_its_own_rectangle_with_the_area_of_its_value(self, layout):
        gdf = regions()
        cartogram = create_symbol_cartogram(gdf, "v", aspect="r", layout=layout(shape="rectangle"), show_progress=False)
        ratio, area = shapes(cartogram)
        assert np.allclose(ratio, gdf["r"])
        assert np.allclose(area / gdf["v"], (area / gdf["v"]).mean())  # the default size scale is sqrt: area ~ value
        assert [type(cartogram.layout_result.symbol_of(i)) for i in range(3)] == [RectangleSymbol] * 3
        assert cartogram.layout_result.symbol_of(0).aspect == gdf["r"].iloc[0]

    def test_a_constant_column_is_the_number(self, layout):
        gdf = regions()
        gdf["c"] = 1.6
        number = create_layout(gdf, "v", aspect=1.6, layout=layout(shape="rectangle"), show_progress=False)
        column = create_layout(gdf, "v", aspect="c", layout=layout(shape="rectangle"), show_progress=False)
        assert np.array_equal(positions(number), positions(column))
        assert column.aspects is None
        assert column.canonical_symbol.aspect == 1.6
        assert column.serialize() == number.serialize()

    def test_an_array_of_ones_is_the_square(self, layout):
        gdf = regions()
        square = create_layout(gdf, "v", layout=layout(shape="square"), show_progress=False)
        ones = create_layout(gdf, "v", aspect=np.ones(30), layout=layout(shape="square"), show_progress=False)
        rectangle = create_layout(gdf, "v", aspect=np.ones(30), layout=layout(shape="rectangle"), show_progress=False)
        assert np.array_equal(positions(square), positions(ones))
        assert np.array_equal(positions(square), positions(rectangle))

    def test_swapping_the_axes_mirrors_the_layout(self, layout):
        gdf = regions()
        mirrored = gdf.copy()
        mirrored["r"] = 1 / gdf["r"]
        mirrored.geometry = shapely.transform(gdf.geometry.values, lambda xy: xy[:, ::-1])
        options = {"shape": "rectangle"}
        direct = create_layout(gdf, "v", aspect="r", layout=layout(**options), show_progress=False)
        swapped = create_layout(mirrored, "v", aspect="r", layout=layout(**options), show_progress=False)
        tolerance = 1e-6 if layout is CentroidLayout else 0.05 * direct.sizes.mean()
        assert np.allclose(positions(direct), positions(swapped)[:, ::-1], atol=tolerance)

    def test_rows_without_a_value_leave_out_their_ratio(self, layout):
        gdf = regions(12)
        gdf.loc[[2, 5], "v"] = np.nan
        gdf.loc[[2, 5], "r"] = np.nan  # the ratio of a row that is left out may be missing
        with pytest.warns(UserWarning, match="Skipping 2 rows"):
            result = create_layout(gdf, "v", aspect="r", layout=layout(shape="rectangle"), show_progress=False)
        kept = gdf.drop([2, 5])
        assert np.array_equal(result.aspects, kept["r"].to_numpy())
        with pytest.warns(UserWarning, match="Skipping 2 rows"):
            by_array = create_layout(
                gdf, "v", aspect=gdf["r"].to_numpy(), layout=layout(shape="rectangle"), show_progress=False
            )
        assert np.array_equal(by_array.aspects, kept["r"].to_numpy())

    def test_tiles_of_a_region_share_its_ratio(self, layout):
        gdf = regions(8)
        gdf["t"] = [1, 3, 2, 1, 4, 1, 2, 1]
        result = create_layout(gdf, tile_count="t", aspect="r", layout=layout(shape="rectangle"), show_progress=False)
        assert np.array_equal(result.aspects, np.repeat(gdf["r"].to_numpy(), gdf["t"]))
        assert gap(result, result.aspects) > 0

    @pytest.mark.filterwarnings("ignore:group_by was given")
    def test_group_by(self, layout):
        gdf = regions(12)
        gdf["g"] = ["a", "b", "c"] * 4
        result = create_layout(
            gdf, "v", group_by="g", aspect="r", layout=layout(shape="rectangle"), show_progress=False
        )
        assert gap(result, gdf["r"].to_numpy()) > 0

    def test_point_input_takes_a_column_and_an_array(self, layout):
        points = gpd.GeoDataFrame(
            {"n": [1.0, 2, 3, 4], "r": [0.5, 2.0, 1.0, 3.0]},
            geometry=[Point(2, 2), Point(3, 2), Point(2, 3), Point(8, 8)],
        )
        for aspect in ("r", points["r"].to_numpy()):
            result = create_layout(
                points,
                "n",
                aspect=aspect,
                boundary=box(0, 0, 10, 10),
                layout=layout(shape="rectangle"),
                show_progress=False,
            )
            assert np.array_equal(result.aspects, [0.5, 2.0, 1.0, 3.0])
            assert gap(result, result.aspects) > 0

    def test_a_point_outside_the_boundary_leaves_out_its_ratio(self, layout):
        points = gpd.GeoDataFrame(
            {"n": [1.0, 2, 3, 4], "r": [0.5, 2.0, 1.0, 3.0]},
            geometry=[Point(2, 2), Point(30, 30), Point(2, 3), Point(8, 8)],
        )
        result = create_layout(
            points, "n", aspect="r", boundary=box(0, 0, 10, 10), layout=layout(shape="rectangle"), show_progress=False
        )
        assert np.array_equal(result.aspects, [0.5, 1.0, 3.0])

    @pytest.mark.parametrize("source", GEOMETRY_ASPECTS)
    def test_geometry_derived_ratios_raise_for_point_input(self, layout, source):
        points = gpd.GeoDataFrame({"n": [1.0, 2, 3]}, geometry=[Point(2, 2), Point(3, 2), Point(8, 8)])
        with pytest.raises(ValueError, match="point input"):
            create_layout(
                points,
                "n",
                aspect=source,
                boundary=box(0, 0, 10, 10),
                layout=layout(shape="rectangle"),
                show_progress=False,
            )

    @pytest.mark.parametrize("source", GEOMETRY_ASPECTS)
    def test_geometry_derived_ratios_follow_the_regions(self, layout, source):
        gdf = regions(20)
        result = create_layout(gdf, "v", aspect=source, layout=layout(shape="rectangle"), show_progress=False)
        expected = geometry_aspects(list(gdf.geometry), source)
        assert np.array_equal(result.aspects, expected)
        assert result.converged
        assert gap(result, expected) > 0

    def test_symbols_keep_their_ratio_when_styled(self, layout):
        gdf = regions(10)
        result = create_layout(gdf, "v", aspect="r", layout=layout(shape="rectangle"), show_progress=False)
        for fit_mode in ("inside", "area"):
            cartogram = result.style(Styling(symbol="circle", fit_mode=fit_mode))
            assert len(cartogram.symbols) == 10
        plain = result.style()
        ratio, _ = shapes(plain)
        assert np.allclose(ratio, gdf["r"])
        assert len(plain.to_geodataframe(gdf)) == 10


def test_serialization_keeps_the_ratio_of_every_region():
    gdf = regions()
    result = create_layout(gdf, "v", aspect="r", layout=PackingLayout(shape="rectangle"), show_progress=False)
    data = json.loads(json.dumps(result.serialize()))
    assert data["aspects"] == gdf["r"].tolist()
    restored = LayoutResult.from_serialized(data)
    assert np.array_equal(restored.aspects, gdf["r"].to_numpy())
    before, _ = shapes(result.style())
    after, _ = shapes(restored.style())
    assert np.array_equal(before, after)


def test_a_uniform_result_has_no_aspects_and_serializes_as_before():
    result = create_layout(regions(), "v", aspect=1.6, layout=PackingLayout(shape="rectangle"), show_progress=False)
    assert result.aspects is None
    assert "aspects" not in result.serialize()
    assert result.symbol_of(3) is result.canonical_symbol


def test_one_symbol_object_per_ratio():
    result = create_layout(regions(), "v", aspect="r", layout=CentroidLayout(shape="rectangle"), show_progress=False)
    assert result.symbol_of(4) is result.symbol_of(4)


class TestValidation:
    @pytest.mark.parametrize("layout", LAYOUTS)
    @pytest.mark.parametrize(
        "bad",
        [
            [np.nan] + [1.0] * 29,
            [0.0] + [1.0] * 29,
            [-1.0] + [1.0] * 29,
            [np.inf] + [1.0] * 29,
        ],
    )
    def test_ratios_must_be_finite_and_positive(self, layout, bad):
        with pytest.raises(ValueError, match="finite and positive"):
            create_layout(regions(), "v", aspect=bad, layout=layout(shape="rectangle"), show_progress=False)

    def test_unknown_column_and_wrong_length_raise(self):
        with pytest.raises(ValueError, match="neither a column"):
            create_layout(regions(), "v", aspect="nope", layout=PackingLayout(shape="rectangle"), show_progress=False)
        with pytest.raises(ValueError, match="one ratio per row"):
            create_layout(
                regions(), "v", aspect=[1.0, 2.0], layout=PackingLayout(shape="rectangle"), show_progress=False
            )

    @pytest.mark.parametrize("layout", LAYOUTS)
    @pytest.mark.parametrize("aspect", ["r", "geometry", "bbox", "moments"])
    def test_circles_and_squares_have_no_ratios(self, layout, aspect):
        with pytest.raises(ValueError, match="circles have no aspect"):
            create_layout(regions(), "v", aspect=aspect, layout=layout(shape="circle"), show_progress=False)
        with pytest.raises(ValueError, match="shape='square'"):
            create_layout(regions(), "v", aspect=aspect, layout=layout(shape="square"), show_progress=False)

    @pytest.mark.parametrize("layout", LAYOUTS)
    def test_ratios_of_one_are_accepted_for_every_shape(self, layout):
        gdf = regions(8)
        for shape in ("circle", "square", "rectangle"):
            create_layout(gdf, "v", aspect=np.ones(8), layout=layout(shape=shape), show_progress=False)

    def test_layouts_without_an_aspect_raise_for_every_kind(self):
        for aspect in ("r", "geometry", np.full(30, 2.0)):
            with pytest.raises(ValueError, match=r"does not support aspect.*centroid, packing"):
                create_layout(regions(), "v", aspect=aspect, layout="tiles", show_progress=False)
        assert not TileLayout.supports_aspect

    @pytest.mark.parametrize("layout", LAYOUTS)
    @pytest.mark.parametrize("aspect", ["r", "geometry", "bbox", "moments"])
    def test_rectangles_with_ratios_per_region_raise_on_the_sphere(self, layout, aspect):
        world = gpd.GeoDataFrame(
            {"v": [1.0, 2.0], "r": [0.5, 2.0]}, geometry=[box(0, 0, 10, 10), box(100, 20, 110, 30)], crs="EPSG:4326"
        )
        with pytest.raises(ValueError, match="rectangle"):
            create_layout(
                world, "v", aspect=aspect, layout=layout(shape="rectangle"), projection="sphere", show_progress=False
            )
