"""Nested cartograms: groups and the members of each group."""

import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from shapely.geometry import box

from carto_flow import Compact, Explode, Level, create_nested_cartogram
from carto_flow.geo_utils import densify_coverage
from carto_flow.nested_cartogram.api import _as_coverage


def members():
    """Four groups in the quadrants of a square, nine members each."""
    rows = []
    for gx, gy, name in [(0, 0, "a"), (1, 0, "b"), (0, 1, "c"), (1, 1, "d")]:
        for i in range(3):
            for j in range(3):
                x, y = 30 * gx + 10 * i, 30 * gy + 10 * j
                rows.append({
                    "group": name,
                    "pop": 1.0 + i + j,
                    "jobs": 3.0 - i + j,
                    "geometry": box(x, y, x + 10, y + 10),
                })
    return gpd.GeoDataFrame(rows, index=[f"m{i}" for i in range(len(rows))])


def levels(outer_size="pop", inner_size="pop", **outer):
    return [Level("voronoi", by="group", size=outer_size, **outer), Level("voronoi", size=inner_size)]


def create(steps=None, gdf=None, **kwargs):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Member areas show")
        return create_nested_cartogram(
            members() if gdf is None else gdf, levels() if steps is None else steps, **kwargs
        )


def shares(values):
    return np.asarray(values) / np.sum(values)


@pytest.fixture(scope="module")
def result():
    return create()


class TestResult:
    def test_members_keep_rows_index_and_columns(self, result):
        gdf = members()
        assert list(result.members.index) == list(gdf.index)
        assert list(result.members.columns) == ["group", "pop", "jobs", "area_error_pct", "geometry"]

    def test_one_row_per_group(self, result):
        assert list(result.groups) == ["group"]
        groups = result.groups["group"]
        assert list(groups.index) == list("abcd")
        assert list(groups["pop"]) == [members().query("group == @k")["pop"].sum() for k in "abcd"]

    def test_members_lie_in_their_group(self, result):
        groups = result.groups["group"].geometry
        for geometry, key in zip(result.members.geometry, result.members["group"], strict=True):
            assert geometry.difference(groups[key].buffer(1e-6)).area < 1e-6 * geometry.area

    def test_member_areas(self, result):
        assert result.members["area_error_pct"].abs().max() < 5

    def test_group_areas(self, result):
        assert result.groups["group"]["area_error_pct"].abs().max() < 5

    def test_steps(self, result):
        assert [type(r.step) for r in result.steps] == [Level, Level]
        assert sorted(result.steps[1].result) == list("abcd")

    def test_row_order_of_the_input_is_kept(self):
        gdf = members().sample(frac=1, random_state=3)
        assert list(create(gdf=gdf).members.index) == list(gdf.index)

    def test_plot(self, result):
        import matplotlib

        matplotlib.use("Agg")
        assert result.plot() is not None
        assert result.plot(column="pop") is not None


class TestSizes:
    def test_equal_groups(self):
        areas = create(levels(outer_size=None)).groups["group"].area
        np.testing.assert_allclose(shares(areas), 0.25, rtol=0.05)

    def test_equal_members(self):
        out = create(levels(inner_size=None)).members
        for _, part in out.groupby("group"):
            np.testing.assert_allclose(shares(part.area), 1 / 9, rtol=0.1)

    def test_members_split_by_another_column(self):
        with pytest.warns(UserWarning, match="split in proportion to 'jobs'"):
            out = create_nested_cartogram(members(), levels(inner_size="jobs")).members
        for _, part in out.groupby("group"):
            np.testing.assert_allclose(shares(part.area), shares(part["jobs"]), rtol=0.05)

    def test_no_warning_for_the_same_column(self):
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="Member areas show")
            create_nested_cartogram(members(), levels())

    @pytest.mark.parametrize("as_index", [False, True])
    def test_group_sizes_from_a_table(self, as_index):
        table = pd.DataFrame({"group": list("dcba"), "gdp": [4.0, 3.0, 2.0, 1.0]})
        table = table.set_index("group") if as_index else table
        groups = create(levels(outer_size="gdp", data=table)).groups["group"]
        np.testing.assert_allclose(shares(groups.area), [0.1, 0.2, 0.3, 0.4], rtol=0.05)


class TestStages:
    def test_explode_at_the_end(self):
        out = create([*levels(), Explode(gap=5)])
        groups = list(out.groups["group"].geometry)
        gaps = [a.distance(b) for i, a in enumerate(groups) for b in groups[i + 1 :]]
        assert min(gaps) > 4
        for geometry, key in zip(out.members.geometry, out.members["group"], strict=True):
            assert geometry.difference(out.groups["group"].geometry[key].buffer(1e-6)).area < 1e-6 * geometry.area

    def test_explode_between_the_levels(self):
        outer, inner = levels()
        out = create([outer, Explode(gap=5), inner])
        assert out.members["area_error_pct"].abs().max() < 5
        for geometry, key in zip(out.members.geometry, out.members["group"], strict=True):
            assert geometry.difference(out.groups["group"].geometry[key].buffer(1e-6)).area < 1e-6 * geometry.area

    def test_explode_before_the_levels(self):
        out = create([Explode(gap=5), *levels()])
        assert out.members["area_error_pct"].abs().max() < 5

    def test_compact_between_the_levels(self, result):
        outer, inner = levels()
        out = create([outer, Compact(0.3), inner])
        np.testing.assert_allclose(out.groups["group"].area, result.groups["group"].area, rtol=0.02)
        assert out.members["area_error_pct"].abs().max() < 5

    def test_compact_at_the_end(self, result):
        out = create([*levels(), Compact(0.2)])
        np.testing.assert_allclose(out.members.area, result.members.area, rtol=0.05)
        unions = [shapely.union_all(part.geometry.values) for _, part in out.members.groupby("group")]
        np.testing.assert_allclose(out.groups["group"].area, [u.area for u in unions], rtol=1e-6)

    def test_compact_before_the_levels(self):
        out = create([Compact(0.2), *levels()])
        assert out.members["area_error_pct"].abs().max() < 5

    def test_overlapping_groups_are_separated(self, monkeypatch):
        import carto_flow.nested_cartogram.api as api
        from carto_flow.nested_cartogram import _methods

        original = _methods.voronoi

        def grown(gdf, level, weights, **kwargs):
            run = original(gdf, level, weights, **kwargs)
            if level.by is not None:
                run.cells = np.array([shapely.affinity.scale(c, 1.3, 1.3) for c in run.cells], dtype=object)
            return run

        monkeypatch.setattr(_methods, "voronoi", grown)
        out = create()
        assert isinstance(out.steps[-1].step, Explode)
        assert not api._overlapping(np.asarray(out.groups["group"].geometry.values))
        off = create([*levels(), Explode(gap=False)])
        assert api._overlapping(np.asarray(off.groups["group"].geometry.values))

    def test_noding_gives_neighbors_shared_vertices(self):
        cells = np.array([box(0, 0, 10, 10), box(10, 0, 20, 4), box(10, 4, 20, 10)], dtype=object)
        assert not shapely.coverage_is_valid(cells)
        noded = _as_coverage(cells)
        assert shapely.coverage_is_valid(noded)
        np.testing.assert_allclose(shapely.area(noded), shapely.area(cells))


def group_level(**kwargs):
    return Level("voronoi", by="group", size="pop", **kwargs)


class TestGroupLevelOnly:
    def test_members_are_mapped_into_their_groups(self):
        out = create([group_level()])
        groups = out.groups["group"]
        assert groups["area_error_pct"].abs().max() < 5
        assert list(out.members.index) == list(members().index)
        assert "area_error_pct" not in out.members
        assert len(out.steps) == 1
        for key, part in out.members.groupby("group"):
            union = shapely.union_all(part.geometry.values)
            assert union.symmetric_difference(groups.geometry[key]).area < 0.1 * groups.geometry[key].area

    def test_explode(self):
        out = create([group_level(), Explode(gap=5)])
        groups = out.groups["group"].geometry
        for geometry, key in zip(out.members.geometry, out.members["group"], strict=True):
            assert geometry.difference(groups[key].buffer(1e-6)).area < 1e-6 * geometry.area
        shapes = list(groups)
        assert min(a.distance(b) for i, a in enumerate(shapes) for b in shapes[i + 1 :]) > 4

    @pytest.mark.parametrize("before", [False, True])
    def test_compact(self, before):
        steps = [Compact(0.3), group_level()] if before else [group_level(), Compact(0.3)]
        out = create(steps)
        assert out.groups["group"]["area_error_pct"].abs().max() < 5
        assert (out.members.area > 0).all()

    def test_plot(self):
        import matplotlib

        matplotlib.use("Agg")
        assert create([group_level()]).plot() is not None


class TestMemberLevelOnly:
    def test_areas_without_groups(self):
        out = create([Level("voronoi", size="pop")])
        assert out.groups == {}
        np.testing.assert_allclose(shares(out.members.area), shares(out.members["pop"]), rtol=0.05)
        assert out.members["area_error_pct"].abs().max() < 5

    def test_no_group_column_needed(self):
        out = create([Level("voronoi")], gdf=members().drop(columns="group"))
        np.testing.assert_allclose(shares(out.members.area), 1 / 36, rtol=0.1)

    @pytest.mark.parametrize("premorph", [None, False, True])
    def test_premorph(self, premorph):
        out = create([Level("voronoi", size="pop", premorph=premorph)])
        assert (out.steps[0].result.premorph is not None) == bool(premorph)

    def test_explode_moves_every_row(self):
        plain = create([Level("voronoi", size="pop")])
        out = create([Level("voronoi", size="pop"), Explode(gap=2)])
        np.testing.assert_allclose(out.members.area, plain.members.area)
        shapes = list(out.members.geometry)
        assert min(a.distance(b) for i, a in enumerate(shapes) for b in shapes[i + 1 :]) > 1

    @pytest.mark.parametrize("before", [False, True])
    def test_compact(self, before):
        level = Level("voronoi", size="pop")
        out = create([Compact(0.2), level] if before else [level, Compact(0.2)])
        assert out.members["area_error_pct"].abs().max() < 5

    def test_one_step(self):
        with pytest.raises(ValueError, match="one_step applies to two levels"):
            create([Level("voronoi")], one_step=True)

    def test_plot_and_repr(self):
        import matplotlib

        matplotlib.use("Agg")
        out = create([Level("voronoi", size="pop")])
        assert out.plot() is not None
        assert repr(out) == "NestedCartogram(voronoi, 36 members)"


class TestPremorph:
    def test_on_by_default(self, result):
        assert result.steps[0].result.premorph is not None

    def test_off(self):
        out = create(levels(premorph=False))
        assert out.steps[0].result.premorph is None
        assert out.members["area_error_pct"].abs().max() < 5

    def test_inner_level_raises(self):
        with pytest.raises(ValueError, match="premorph belongs on the outer Level"):
            create([Level("voronoi", by="group"), Level("voronoi", premorph=True)])


@pytest.mark.parametrize(("left_edge", "right_edge"), [(4e-4, 6e-4), (6e-4, 4e-4)], ids=["gap", "overlap"])
def test_noding_borders_that_differ_by_rounding(left_edge, right_edge):
    """The two sides of a border round to different grid lines, which leaves a hair-thin gap or overlap."""
    m = 500_000
    cells = np.array(
        [
            box(0, 0, m + left_edge, m),
            box(m + right_edge, 0, 2 * m, 4e5),
            box(m + right_edge, 4e5, 2 * m, m),
            box(0, -1e5, 2 * m, 0),
            box(0, m, 2 * m, m + 1e5),
        ],
        dtype=object,
    )
    noded = _as_coverage(cells)
    assert shapely.coverage_is_valid(noded)
    union = shapely.union_all(noded)
    assert union.geom_type == "Polygon"
    assert not union.interiors
    np.testing.assert_allclose(shapely.area(noded), shapely.area(cells), rtol=1e-6)


class TestRelaxationFallback:
    def test_run_that_misses_its_areas_is_repeated_with_less_relaxation(self, monkeypatch):
        import carto_flow.voronoi_cartogram as voronoi

        original = voronoi.create_voronoi_cartogram
        seen = []

        def unstable(gdf, **kwargs):
            run = original(gdf, **kwargs)
            seen.append(kwargs["options"].n_iter)
            if kwargs["options"].n_iter > 5:
                run.metrics["mean_area_error_pct"] = 500.0
            return run

        monkeypatch.setattr(voronoi, "create_voronoi_cartogram", unstable)
        create()
        assert seen == [30, 5] * 5


class TestCoordinateSystems:
    def test_results_are_in_the_crs_of_the_input(self):
        gdf = members()
        gdf["geometry"] = gdf.geometry.scale(0.1, 0.1, origin=(0, 0)).translate(4, 48)
        gdf = gdf.set_crs(4326)
        with pytest.warns(UserWarning, match="equal-area"):
            out = create(gdf=gdf)
        assert out.members.crs == gdf.crs
        assert out.groups["group"].crs == gdf.crs


class TestInvalid:
    @pytest.mark.parametrize(
        ("steps", "message"),
        [
            ([Compact(0.3)], "one or two levels; steps contains 0"),
            ([*levels(), Level("voronoi")], "one or two levels; steps contains 3"),
            ([Level("treemap", by="group")], "'treemap' is not a group level"),
            ([Level("voronoi"), Level("voronoi")], "names them with by"),
            ([Level("voronoi", by="group"), Level("voronoi", by="group")], "names them with by"),
            ([Level("voronoi", by="group"), Level("treemap")], "'treemap' is not a member level"),
            (
                [Level("circles", by="group"), Compact(0.3), Level("voronoi")],
                "Compact between the levels needs regions",
            ),
            (
                [Level("voronoi", by="group"), Level("voronoi"), Level("tiles")],
                "one or two levels",
            ),
            (
                [Level("voronoi", by="group"), Level("tiles"), Compact(0.3)],
                "Compact after the last level needs regions",
            ),
            ([Level("circles", by="group", premorph=True), Level("voronoi")], "premorph are options of the voronoi"),
            ([Level("voronoi", by="state"), Level("voronoi")], "'state' \\(by\\) not found"),
            (levels(outer_size="gdp"), "'gdp' \\(size of the groups\\) not found"),
            (levels(inner_size="gdp"), "'gdp' \\(size of the members\\) not found"),
            (levels(outer_size="gdp", data=pd.DataFrame({"group": ["a"], "gdp": [1.0]})), "no row for 3 groups"),
        ],
    )
    def test_raises(self, steps, message):
        with pytest.raises(ValueError, match=message):
            create(steps)

    def test_one_step(self):
        with pytest.raises(ValueError, match="not available in one step"):
            create(one_step=True)

    def test_not_a_step(self):
        with pytest.raises(TypeError, match="got str"):
            create(["voronoi"])

    def test_missing_group(self):
        gdf = members()
        gdf.iloc[0, 0] = None
        with pytest.raises(ValueError, match="no value in 1 rows"):
            create(gdf=gdf)

    @pytest.mark.parametrize("value", [0.0, -1.0, np.nan])
    def test_size_that_is_not_positive(self, value):
        gdf = members()
        gdf.iloc[0, 1] = value
        with pytest.raises(ValueError, match="must be positive"):
            create(gdf=gdf)

    def test_data_without_size(self):
        with pytest.raises(ValueError, match="needs both by and size"):
            Level("voronoi", by="group", data=pd.DataFrame())

    @pytest.mark.parametrize("gap", [-1.0, float("nan")])
    def test_gap(self, gap):
        with pytest.raises(ValueError, match="gap must be 0 or more"):
            Explode(gap=gap)

    def test_strength(self):
        with pytest.raises(ValueError, match="strength must be"):
            Compact(0)


GROUP_TYPES = ["voronoi", "circles", "tiles", "flow"]
MEMBER_TYPES = ["voronoi", "circles", "tiles", "noncontiguous", "flow"]
AREA_TYPES = {"voronoi", "flow"}


class TestTypes:
    """Every group type with every member type."""

    @staticmethod
    def run(group, member, *stages, **member_args):
        steps = [Level(group, by="group", size="pop"), Level(member, size="pop", **member_args), *stages]
        data = densify_coverage(members(), max_segment_length=1.0)  # a flow cartogram needs vertices to move
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return create_nested_cartogram(data, steps)

    @pytest.mark.parametrize("member", MEMBER_TYPES)
    @pytest.mark.parametrize("group", GROUP_TYPES)
    def test_pair(self, group, member):
        out = self.run(group, member)
        assert list(out.members.index) == list(members().index)
        assert list(out.groups["group"].index) == list("abcd")
        assert (out.groups["group"].area > 0).all()
        assert (out.members.area > 0).all()
        assert ("area_error_pct" in out.members) == (member in AREA_TYPES)
        assert ("area_error_pct" in out.groups["group"]) == (group in AREA_TYPES)
        assert [r.step.method for r in out.steps[:2]] == [group, member]

    @pytest.mark.parametrize("group", GROUP_TYPES)
    def test_members_that_fill_their_group_stay_in_it(self, group):
        out = self.run(group, "voronoi")
        shapes = out.groups["group"].geometry
        for geometry, key in zip(out.members.geometry, out.members["group"], strict=True):
            assert geometry.difference(shapes[key].buffer(1e-6 * np.sqrt(shapes[key].area))).area < 1e-3 * geometry.area

    @pytest.mark.parametrize("member", ["voronoi", "flow"])
    def test_member_areas_follow_the_sizes(self, member):
        out = self.run("voronoi", member)
        assert out.members["area_error_pct"].abs().max() < (1 if member == "voronoi" else 20)  # flow: its own tolerance
        for _, part in out.members.groupby("group"):
            np.testing.assert_allclose(shares(part.area), shares(part["pop"]), atol=0.05)

    def test_noncontiguous_members_are_scaled_copies(self):
        out = self.run("voronoi", "noncontiguous")
        assert (out.members.area <= members().area.max() * 1.0001).all()

    def test_one_scale_for_all_circles(self):
        out = self.run("voronoi", "circles")
        radius2 = out.members.area / members()["pop"]
        np.testing.assert_allclose(radius2, radius2.mean(), rtol=0.05)

    @pytest.mark.parametrize("group", ["circles", "tiles"])
    def test_explode_between_the_levels(self, group):
        steps = [Level(group, by="group", size="pop"), Explode(gap=3), Level("voronoi", size="pop")]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = create_nested_cartogram(members(), steps)
        shapes = list(out.groups["group"].geometry)
        assert min(a.distance(b) for i, a in enumerate(shapes) for b in shapes[i + 1 :]) > 2
        assert out.members["area_error_pct"].abs().max() < 5

    @pytest.mark.parametrize("group", ["voronoi", "flow"])
    def test_compact_between_the_levels(self, group):
        steps = [Level(group, by="group", size="pop"), Compact(0.3), Level("flow", size="pop")]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = create_nested_cartogram(members(), steps)
        assert (out.members.area > 0).all()
        assert out.members["area_error_pct"].abs().max() < 15

    @pytest.mark.parametrize("group", GROUP_TYPES)
    def test_group_level_only(self, group):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = create_nested_cartogram(members(), [Level(group, by="group", size="pop")])
        assert (out.members.area > 0).all()
        assert "area_error_pct" not in out.members

    @pytest.mark.parametrize("member", MEMBER_TYPES)
    def test_member_level_only(self, member):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = create_nested_cartogram(members(), [Level(member, size="pop")])
        assert out.groups == {}
        assert (out.members.area > 0).all()

    def test_options_of_the_type(self):
        out = self.run("voronoi", "noncontiguous", options={"reference": "largest", "max_scale": None})
        assert (out.members.area > 0).all()

    def test_hierarchy_is_not_tied_to_names(self):
        gdf = members().rename(columns={"group": "continent", "pop": "gdp"})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = create_nested_cartogram(
                gdf, [Level("circles", by="continent", size="gdp"), Level("voronoi", size="gdp")]
            )
        assert list(out.groups) == ["continent"]
        assert out.members["area_error_pct"].abs().max() < 5
