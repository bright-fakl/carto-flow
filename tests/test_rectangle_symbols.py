"""Tests for rectangle symbols with one aspect ratio in the centroid and packing layouts."""

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import Point, box

from carto_flow.symbol_cartogram import (
    CentroidLayout,
    LayoutResult,
    PackingLayout,
    RectangleSymbol,
    SquareSymbol,
    Styling,
    TileLayout,
    create_layout,
    create_symbol_cartogram,
)
from carto_flow.symbol_cartogram.layouts import aspect_layouts
from carto_flow.symbol_cartogram.layouts._pairs import (
    directions,
    measure,
    pair_reach,
    random_directions,
    symbol_extents,
)

LAYOUTS = [CentroidLayout, PackingLayout]
RULES = ["axis", "axis_min", "line"]


def cluster(n=30, seed=1, swap=False):
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, 4, (n, 2))
    if swap:
        xy = xy[:, ::-1]
    geoms = [box(x, y, x + 1, y + 1) for x, y in xy]
    return gpd.GeoDataFrame({"v": rng.uniform(1, 20, n)}, geometry=geoms)


def positions(result):
    return np.array([t.position for t in result.transforms])


def half_extents(result, aspect):
    return result.sizes[:, None] * np.array([np.sqrt(aspect), 1 / np.sqrt(aspect)])


def gap(result, aspect, rule):
    """Smallest distance beyond the reach, over all pairs, along the line of the push rule."""
    pos, half = positions(result), half_extents(result, aspect)
    diff = np.abs(pos[:, None] - pos[None, :])
    reach = half[:, None] + half[None, :]
    if rule == "line":
        dist = np.linalg.norm(diff, axis=2)
        with np.errstate(divide="ignore", invalid="ignore"):
            touch = np.nanmin(np.where(diff > 0, reach / (diff / dist[..., None]), np.inf), axis=2)
        out = dist - touch
    else:
        out = (diff - reach).max(axis=2)  # separated along some axis if positive
    np.fill_diagonal(out, np.inf)
    return out.min()


class TestPairs:
    def test_rectangle_extents_scale_the_half_side_per_axis(self):
        radii = np.array([1.0, 2.0])
        extents = symbol_extents(radii, "rectangle", 4.0)
        assert np.allclose(extents, [[2.0, 0.5], [4.0, 1.0]])
        assert np.allclose(extents[:, 0] * extents[:, 1], radii**2)

    def test_aspect_one_is_the_square(self):
        radii = np.array([1.0, 2.0, 0.5])
        assert np.array_equal(symbol_extents(radii, "rectangle", 1.0), symbol_extents(radii, "square"))

    def test_rectangle_without_aspect_is_the_square(self):
        radii = np.ones(2)
        assert np.array_equal(symbol_extents(radii, "rectangle"), symbol_extents(radii, "square"))

    def test_axis_rules_choose_their_axis(self):
        reach = np.array([[4.0, 1.0]])
        diff = np.array([[2.5, 0.5]])  # offset relative to the reach: x (0.625 > 0.5); penetration: y (0.5 < 1.5)
        dist, touch = measure(diff, reach, 0.0, rule="axis")
        assert (dist[0], touch[0]) == (2.5, 4.0)
        assert directions(diff, dist, reach, 0.0, rule="axis").tolist() == [[1.0, 0.0]]
        dist, touch = measure(diff, reach, 0.0, rule="axis_min")
        assert (dist[0], touch[0]) == (0.5, 1.0)
        assert directions(diff, dist, reach, 0.0, rule="axis_min").tolist() == [[0.0, 1.0]]

    @pytest.mark.parametrize("offset", [(3.0, 1.0), (-2.0, 0.5), (0.0, 1.5), (1.0, 0.0), (-0.3, -1.4)])
    def test_line_touch_distance_is_where_the_boxes_meet(self, offset):
        reach, spacing = np.array([[4.0, 1.0]]), 0.2
        diff = np.array([offset])
        dist, touch = measure(diff, reach, spacing, rule="line")
        unit = diff / dist[:, None]
        # moving the second box along the line to distance touch + spacing puts it on the boundary of the grown box
        point = unit * (touch + spacing)[:, None]
        assert np.max(np.abs(point) / (reach + spacing)) == pytest.approx(1.0)
        assert directions(diff, dist, reach, spacing, rule="line") == pytest.approx(unit)

    def test_line_rule_of_coincident_centers_is_finite(self):
        reach = np.array([[4.0, 1.0]])
        dist, touch = measure(np.zeros((1, 2)), reach, 0.1, rule="line")
        assert dist[0] == 0 and 0 < touch[0] <= reach.min()
        rng = np.random.default_rng(0)
        out = random_directions(np.repeat(reach, 50, axis=0), 2, 0.1, rng, "line")
        assert np.allclose(np.linalg.norm(out, axis=1), 1.0)
        assert (np.count_nonzero(out, axis=1) == 2).all()
        out = random_directions(np.repeat(reach, 50, axis=0), 2, 0.1, rng, "axis")
        assert (np.count_nonzero(out, axis=1) == 1).all()

    def test_circles_ignore_the_rule(self):
        reach = np.array([3.0])
        diff = np.array([[3.0, 4.0]])
        for rule in RULES:
            dist, touch = measure(diff, reach, 0.1, rule=rule)
            assert (dist[0], touch[0]) == (5.0, 3.0)

    def test_pair_reach_of_rectangles_is_per_axis(self):
        extents = symbol_extents(np.array([1.0, 1.0]), "rectangle", 4.0)
        assert pair_reach(extents, np.array([0]), np.array([1])).tolist() == [[4.0, 1.0]]


class TestSymbol:
    def test_unit_polygon_has_area_one_and_the_ratio(self):
        for aspect in (0.25, 1.0, 1.6):
            polygon = RectangleSymbol(aspect).unit_polygon()
            x0, y0, x1, y1 = polygon.bounds
            assert polygon.area == pytest.approx(1.0)
            assert (x1 - x0) / (y1 - y0) == pytest.approx(aspect)

    def test_aspect_one_is_the_unit_square(self):
        assert RectangleSymbol(1.0).unit_polygon().equals(SquareSymbol().unit_polygon())

    @pytest.mark.parametrize("aspect", [0, -1, np.nan, np.inf])
    def test_invalid_aspect_raises(self, aspect):
        with pytest.raises(ValueError, match="aspect"):
            RectangleSymbol(aspect)

    def test_radii_follow_the_polygon(self):
        symbol = RectangleSymbol(4.0)
        assert symbol.inscribed_radius == pytest.approx(0.25)
        assert symbol.bounding_radius == pytest.approx(np.hypot(1.0, 0.25))


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("aspect", [0.4, 1.6])
class TestRectangleLayouts:
    def test_symbols_do_not_overlap_and_keep_the_spacing(self, layout, rule, aspect):
        gdf = cluster()
        spacing = 0.1
        cartogram = create_symbol_cartogram(
            gdf,
            "v",
            aspect=aspect,
            layout=layout(shape="rectangle", push_rule=rule, spacing=spacing),
            styling=Styling(symbol=RectangleSymbol(aspect)),
            show_progress=False,
        )
        result = cartogram.layout_result
        assert isinstance(result.canonical_symbol, RectangleSymbol)
        assert result.canonical_symbol.aspect == aspect
        geoms = np.asarray(cartogram.symbols.geometry.values, dtype=object)
        first, second = shapely.STRtree(geoms).query(geoms, predicate="intersects")
        keep = first < second
        overlap = sum(
            shapely.intersection(geoms[i], geoms[j]).area for i, j in zip(first[keep], second[keep], strict=False)
        )
        assert overlap < 1e-3 * shapely.area(geoms).mean()
        assert gap(result, aspect, rule) >= (spacing - 0.01) * result.sizes.mean()

    def test_area_is_proportional_to_the_value_and_equals_the_circle_area(self, layout, rule, aspect):
        gdf = cluster()
        rect = create_symbol_cartogram(
            gdf,
            "v",
            aspect=aspect,
            layout=layout(shape="rectangle", push_rule=rule),
            styling=Styling(symbol=RectangleSymbol(aspect)),
            show_progress=False,
        )
        square = create_symbol_cartogram(
            gdf, "v", layout=layout(shape="square"), styling=Styling(symbol="square"), show_progress=False
        )
        area = shapely.area(np.asarray(rect.symbols.geometry.values, dtype=object))
        ratio = area / gdf["v"].to_numpy()
        assert ratio.max() / ratio.min() == pytest.approx(1.0, abs=1e-6)
        assert area.sum() == pytest.approx(
            shapely.area(np.asarray(square.symbols.geometry.values, dtype=object)).sum(), rel=1e-9
        )


@pytest.mark.parametrize(
    ("layout", "rule", "tolerance"),
    [
        (CentroidLayout, "axis", 1e-4),
        (CentroidLayout, "axis_min", 1e-4),
        (CentroidLayout, "line", 1e-4),
        # the packing layout amplifies rounding differences; with the line rule by a lot
        (PackingLayout, "axis", 0.02),
        (PackingLayout, "axis_min", 0.02),
    ],
)
@pytest.mark.parametrize("aspect", [0.4, 1.6])
def test_swapping_the_axes_mirrors_the_layout(layout, rule, tolerance, aspect):
    options = {"shape": "rectangle", "push_rule": rule}
    direct = create_layout(cluster(), "v", aspect=aspect, layout=layout(**options), show_progress=False)
    mirrored = create_layout(cluster(swap=True), "v", aspect=1 / aspect, layout=layout(**options), show_progress=False)
    assert np.abs(positions(direct)[:, ::-1] - positions(mirrored)).max() < tolerance * direct.sizes.mean()


@pytest.mark.parametrize("rule", RULES)
def test_the_mirror_is_exact_at_aspect_one(rule):
    direct = create_layout(
        cluster(), "v", aspect=1.0, layout=PackingLayout(shape="rectangle", push_rule=rule), show_progress=False
    )
    mirrored = create_layout(
        cluster(swap=True),
        "v",
        aspect=1.0,
        layout=PackingLayout(shape="rectangle", push_rule=rule),
        show_progress=False,
    )
    assert np.array_equal(positions(direct)[:, ::-1], positions(mirrored))


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("rule", RULES)
def test_a_square_is_the_rectangle_with_aspect_one(layout, rule):
    squares = create_layout(cluster(), "v", layout=layout(shape="square", push_rule=rule), show_progress=False)
    for aspect in (1.0, 1, None):  # the default of a rectangle is 1
        rects = create_layout(
            cluster(), "v", aspect=aspect, layout=layout(shape="rectangle", push_rule=rule), show_progress=False
        )
        assert np.array_equal(positions(squares), positions(rects))
        assert np.array_equal(squares.sizes, rects.sizes)
        assert rects.canonical_symbol.unit_polygon().equals(squares.canonical_symbol.unit_polygon())


@pytest.mark.parametrize("layout", LAYOUTS)
def test_the_push_rule_of_circles_changes_nothing(layout):
    results = [
        positions(create_layout(cluster(), "v", layout=layout(push_rule=rule), show_progress=False)) for rule in RULES
    ]
    assert np.array_equal(results[0], results[1]) and np.array_equal(results[0], results[2])


@pytest.mark.parametrize("layout", LAYOUTS)
def test_the_rules_give_different_layouts(layout):
    results = [
        positions(
            create_layout(
                cluster(), "v", aspect=2.0, layout=layout(shape="rectangle", push_rule=rule), show_progress=False
            )
        )
        for rule in RULES
    ]
    assert not np.allclose(results[0], results[1]) and not np.allclose(results[0], results[2])


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.filterwarnings("ignore:group_by was given")
def test_group_by_and_tile_count_work_with_rectangles(layout):
    gdf = cluster()
    gdf["g"] = ["a", "b", "c"] * 10
    result = create_layout(gdf, "v", group_by="g", aspect=1.6, layout=layout(shape="rectangle"), show_progress=False)
    assert gap(result, 1.6, "axis") > 0
    gdf["t"] = [1, 2, 3] * 10
    result = create_layout(gdf, tile_count="t", aspect=1.6, layout=layout(shape="rectangle"), show_progress=False)
    assert gap(result, 1.6, "axis") > 0


@pytest.mark.parametrize("layout", LAYOUTS)
def test_point_input_with_a_rectangle(layout):
    points = gpd.GeoDataFrame({"n": [1.0, 2, 3, 4]}, geometry=[Point(2, 2), Point(3, 2), Point(2, 3), Point(8, 8)])
    result = create_layout(
        points,
        "n",
        aspect=2.0,
        boundary=box(0, 0, 10, 10),
        layout=layout(shape="rectangle"),
        show_progress=False,
    )
    assert isinstance(result.canonical_symbol, RectangleSymbol)
    assert gap(result, 2.0, "axis") > 0


def test_serialization_keeps_the_aspect():
    result = create_layout(cluster(), "v", aspect=1.6, layout=PackingLayout(shape="rectangle"), show_progress=False)
    restored = LayoutResult.from_serialized(result.serialize())
    assert isinstance(restored.canonical_symbol, RectangleSymbol)
    assert restored.canonical_symbol.aspect == 1.6


class TestValidation:
    def test_layouts_declare_the_aspect(self):
        assert aspect_layouts() == ["centroid", "packing"]
        assert not TileLayout.supports_aspect

    @pytest.mark.parametrize("layout", LAYOUTS)
    def test_a_rectangle_without_aspect_is_a_square(self, layout):
        result = create_layout(cluster(), "v", layout=layout(shape="rectangle"), show_progress=False)
        assert result.canonical_symbol.aspect == 1.0

    @pytest.mark.parametrize("layout", LAYOUTS)
    def test_a_square_keeps_its_symbol_and_serialized_name(self, layout):
        result = create_layout(cluster(), "v", aspect=1, layout=layout(shape="square"), show_progress=False)
        assert type(result.canonical_symbol) is SquareSymbol
        data = result.serialize()
        assert data["canonical_symbol"] == {"class": "SquareSymbol", "params": {}}
        assert type(LayoutResult.from_serialized(data).canonical_symbol) is SquareSymbol

    @pytest.mark.parametrize("layout", LAYOUTS)
    def test_aspect_one_is_accepted_for_every_shape(self, layout):
        for shape in ("circle", "square", "rectangle"):
            create_layout(cluster(n=8), "v", aspect=1.0, layout=layout(shape=shape), show_progress=False)

    @pytest.mark.parametrize("layout", LAYOUTS)
    def test_square_with_another_aspect_points_to_rectangle(self, layout):
        with pytest.raises(ValueError, match="shape='rectangle'"):
            create_layout(cluster(), "v", aspect=2.0, layout=layout(shape="square"), show_progress=False)

    @pytest.mark.parametrize("layout", LAYOUTS)
    def test_circle_with_another_aspect_raises(self, layout):
        with pytest.raises(ValueError, match="circles have no aspect"):
            create_layout(cluster(), "v", aspect=2.0, layout=layout(shape="circle"), show_progress=False)

    def test_aspect_one_is_accepted_by_a_layout_without_an_aspect(self):
        create_layout(cluster(n=8), "v", aspect=1, layout="flow_density", show_progress=False)

    @pytest.mark.parametrize("layout", ["tiles", "flow_density"])
    def test_layouts_without_an_aspect_raise(self, layout):
        with pytest.raises(ValueError, match=r"does not support aspect.*centroid, packing"):
            create_layout(cluster(), "v", aspect=2.0, layout=layout, show_progress=False)

    @pytest.mark.parametrize(
        ("aspect", "error"),
        [
            (0, ValueError),
            (-2.0, ValueError),
            (np.nan, ValueError),
            (np.inf, ValueError),
            (True, TypeError),
            ("wide", ValueError),
            ([1.0, 2.0], ValueError),
            (["wide"] * 30, TypeError),
        ],
    )
    def test_invalid_aspects_raise(self, aspect, error):
        with pytest.raises(error, match="aspect"):
            create_layout(cluster(), "v", aspect=aspect, layout=PackingLayout(shape="rectangle"), show_progress=False)

    def test_numpy_numbers_are_accepted(self):
        result = create_layout(
            cluster(), "v", aspect=np.float32(2.0), layout=CentroidLayout(shape="rectangle"), show_progress=False
        )
        assert result.canonical_symbol.aspect == 2.0

    @pytest.mark.parametrize("layout", LAYOUTS)
    def test_invalid_options_raise(self, layout):
        with pytest.raises(ValueError, match="push_rule"):
            layout(push_rule="diagonal")
        with pytest.raises(ValueError, match="shape"):
            layout(shape="ellipse")

    @pytest.mark.parametrize("layout", LAYOUTS)
    def test_rectangles_raise_on_the_sphere(self, layout):
        world = gpd.GeoDataFrame(
            {"v": [1.0, 2.0]}, geometry=[box(0, 0, 10, 10), box(100, 20, 110, 30)], crs="EPSG:4326"
        )
        with pytest.raises(ValueError, match="rectangle"):
            create_layout(
                world, "v", aspect=2.0, layout=layout(shape="rectangle"), projection="sphere", show_progress=False
            )
