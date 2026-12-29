"""Topology repair of Voronoi cartograms: groups stay whole, and group_by acts by itself."""

import warnings

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import box

from carto_flow import geo_utils
from carto_flow.geo_utils.contiguity import (
    cell_neighbors,
    group_pieces,
    repair_adjacency,
    repair_compactness,
    repair_contiguity,
    split_further,
)
from carto_flow.voronoi_cartogram import (
    TopologyRepair,
    VoronoiCartogram,
    VoronoiOptions,
    create_voronoi_cartogram,
    make_groups_contiguous,
)
from carto_flow.voronoi_cartogram.contiguity import _repair_orientation


def _squares(nx: int, ny: int) -> list:
    return [box(x, y, x + 1, y + 1) for y in range(ny) for x in range(nx)]


def _extra_pieces(slot_of, groups, cells) -> int:
    """Pieces beyond the first, over all groups, when item d holds cell slot_of[d]."""
    label = np.empty(len(cells), dtype=np.intp)
    label[slot_of] = groups
    return sum(len(p) - 1 for p in group_pieces(label, cell_neighbors(cells)))


@pytest.fixture
def halves():
    """4 x 4 cells, the left half in group 0 and the right half in group 1, with shuffled input neighbors."""
    cells = _squares(4, 4)
    groups = [x // 2 for y in range(4) for x in range(4)]
    order = np.random.default_rng(0).permutation(16)
    pairs = [(int(order[i]), int(order[j])) for i in range(16) for j in cell_neighbors(cells)[i] if i < j]
    return cells, groups, pairs, order


def test_neighbor_step_does_not_split_groups(halves):
    cells, groups, pairs, _ = halves
    slot_of = repair_adjacency(cells, pairs, max_passes=20, groups=groups)
    assert (slot_of != np.arange(16)).any()
    assert _extra_pieces(slot_of, groups, cells) == 0


def test_direction_step_does_not_split_groups(halves):
    cells, groups, pairs, order = halves
    positions = np.array([cells[s].centroid.coords[0] for s in np.argsort(order)])
    slot_of = _repair_orientation(cells, positions, pairs, np.arange(16, dtype=np.intp), max_passes=20, groups=groups)
    assert _extra_pieces(slot_of, groups, cells) == 0


def _pieces_and_strays(label, nbrs):
    return [(len(p), sum(len(piece) for piece in p[1:])) for p in group_pieces(label, nbrs)]


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("swaps", [0, 6, 64])
def test_compactness_step_splits_no_group_further(seed, swaps):
    # four blocks of cells, then a few or all cells exchanged, so that groups start whole, split or scattered
    cells = _squares(8, 8)
    groups = [x // 4 + 2 * (y // 4) for y in range(8) for x in range(8)]
    rng = np.random.default_rng(seed)
    held = np.arange(64)
    for _ in range(swaps):
        i, j = rng.choice(64, 2, replace=False)
        held[[i, j]] = held[[j, i]]
    cells = [cells[i] for i in held]
    slot_of = repair_compactness(cells, groups, max_passes=20)
    assert sorted(slot_of) == list(range(64))
    label = np.empty(64, dtype=np.intp)
    label[slot_of] = groups
    before = np.array(groups, dtype=np.intp)
    nbrs = cell_neighbors(cells)
    for (pieces, stray), (had, had_stray) in zip(
        _pieces_and_strays(label, nbrs), _pieces_and_strays(before, nbrs), strict=True
    ):
        assert pieces <= had
        assert stray <= had_stray


def test_compactness_step_shortens_an_arm():
    # group 0 is an L along two sides of the map, 6 cells one way and 3 the other
    cells = _squares(6, 6)
    groups = [0 if x == 0 or (y == 0 and x < 3) else 1 for y in range(6) for x in range(6)]
    slot_of = repair_compactness(cells, groups)
    held = np.array([cells[slot_of[d]].centroid.coords[0] for d in range(36) if groups[d] == 0])
    assert np.ptp(held, axis=0).max() < 4
    assert _extra_pieces(slot_of, groups, cells) == 0


@pytest.mark.parametrize("seed", range(3))
def test_group_repair_joins_scattered_groups(seed):
    cells = _squares(8, 8)
    groups = [x // 4 + 2 * (y // 4) for y in range(8) for x in range(8)]
    held = [cells[i] for i in np.random.default_rng(seed).permutation(64)]
    slot_of, remaining = repair_contiguity(held, groups, geometries=cells)
    assert remaining == []
    assert sorted(slot_of) == list(range(64))
    assert _extra_pieces(slot_of, groups, held) == 0


def test_group_repair_keeps_pieces_of_the_input():
    # group 0 is in two pieces in the input, and the cells hold it that way
    cells = _squares(5, 1)
    groups = [0, 1, 1, 1, 0]
    slot_of, remaining = repair_contiguity(cells, groups, geometries=cells)
    assert (slot_of == np.arange(5)).all()
    assert [group for group, _ in remaining] == []


def test_an_island_of_the_input_does_not_excuse_another_split():
    # group 0: a block of two and a single region in the input, held as three separate cells
    geometries = _squares(5, 1)
    groups = [0, 0, 1, 1, 0]
    held = [geometries[i] for i in (0, 2, 1, 3, 4)]
    slot_of, remaining = repair_contiguity(held, groups, geometries=geometries)
    assert remaining == []
    assert _extra_pieces(slot_of, groups, held) <= 1


@pytest.mark.parametrize(
    ("pieces", "input_pieces", "further"),
    [
        ([5], [3, 2], False),
        ([3, 2], [3, 2], False),
        ([4, 1], [3, 1, 1], False),
        ([2, 2, 1], [4, 1], True),
        ([3, 2], [4, 1], True),
    ],
)
def test_split_further_than_the_input(pieces, input_pieces, further):
    assert split_further([[0] * n for n in pieces], [[0] * n for n in input_pieces]) is further


def test_group_repair_reports_what_it_cannot_join():
    # one group whose two cells lie on separate islands
    cells = [box(0, 0, 1, 1), box(5, 0, 6, 1)]
    slot_of, remaining = repair_contiguity(cells, ["a", "a"], geometries=[box(0, 0, 1, 1), box(1, 0, 2, 1)])
    assert (slot_of == [0, 1]).all()
    assert remaining == [("a", [1])]


@pytest.fixture(scope="module")
def regions():
    """6 x 6 squares in four blocks, with values that move the cells around."""
    values = np.random.default_rng(3).lognormal(0.0, 1.0, 36)
    groups = [x // 3 + 2 * (y // 3) for y in range(6) for x in range(6)]
    return gpd.GeoDataFrame({"g": groups, "w": values}, geometry=_squares(6, 6), crs="EPSG:3857")


def test_group_by_keeps_equal_area_groups_whole(regions):
    shuffled = regions.assign(g=np.random.default_rng(0).permutation(regions.g))
    off = create_voronoi_cartogram(shuffled, group_by="g", options=VoronoiOptions(fix_topology=False))
    on = create_voronoi_cartogram(shuffled, group_by="g")
    inputs = len(off.analyze_topology(group_by="g").discontiguous_groups)
    assert len(on.analyze_topology(group_by="g").discontiguous_groups) <= inputs
    assert sorted(c.area for c in on.cells) == pytest.approx(sorted(c.area for c in off.cells))
    assert on.metrics["max_area_error_pct"] < 1.0


def test_repair_is_recorded_in_the_history(regions):
    shuffled = regions.assign(g=np.random.default_rng(0).permutation(regions.g))
    result = create_voronoi_cartogram(shuffled, group_by="g", options=VoronoiOptions(record_history=True))
    assert np.array_equal(result.history.snapshots[-1].positions, result.positions)


def test_group_by_pulls_weighted_groups_together(regions):
    default = create_voronoi_cartogram(regions, weights="w", group_by="g")
    spring = create_voronoi_cartogram(
        regions, weights="w", group_by="g", options=VoronoiOptions(intra_group_spring=0.5)
    )
    off = create_voronoi_cartogram(regions, weights="w", group_by="g", options=VoronoiOptions(intra_group_spring=0))
    plain = create_voronoi_cartogram(regions, weights="w")
    assert np.array_equal(default.positions, spring.positions)
    assert np.array_equal(off.positions, plain.positions)
    assert not np.array_equal(default.positions, plain.positions)


@pytest.mark.parametrize("fix_topology", [True, TopologyRepair()])
def test_weighted_maps_refuse_repair(regions, fix_topology):
    with pytest.raises(ValueError, match="cannot be used with weights"):
        create_voronoi_cartogram(regions, weights="w", options=VoronoiOptions(fix_topology=fix_topology))
    result = create_voronoi_cartogram(regions, weights="w")
    with pytest.raises(ValueError, match="weighted cartogram"):
        result.repair_topology("g")


def test_removed_settings_raise(regions):
    with pytest.raises(TypeError, match="no longer takes every"):
        TopologyRepair(every=5)
    with pytest.raises(TypeError, match="no longer takes every"):
        TopologyRepair(5)
    with pytest.raises(TypeError, match="no number of iterations"):
        VoronoiOptions(fix_topology=5)
    with pytest.raises(TypeError, match="no longer takes max_passes"):
        make_groups_contiguous(regions, "g", max_passes=3)
    with pytest.raises(TypeError, match="no longer takes adjacency"):
        repair_contiguity(None, ["a"], adjacency=[set()])
    with pytest.raises(AttributeError, match=r"removed in carto-flow 3\.0\.0"):
        _ = geo_utils.repair_group_assignment


@pytest.mark.parametrize(
    ("saved", "loaded"), [(5, True), ({"every": 5, "max_passes": 3}, TopologyRepair(max_passes=3))]
)
def test_load_saved_repair_interval(regions, tmp_path, monkeypatch, saved, loaded):
    from carto_flow import _result_io

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        result = create_voronoi_cartogram(regions, options=VoronoiOptions(n_iter=3))
    result.save(tmp_path / "result")
    read = _result_io.read

    def old_file(path, kind):
        data = read(path, kind)
        data["options"]["fix_topology"] = dict(saved) if isinstance(saved, dict) else saved
        return data

    monkeypatch.setattr(_result_io, "read", old_file)
    assert VoronoiCartogram.load(tmp_path / "result").options.fix_topology == loaded


def test_compactness_step_runs_by_default_with_groups_only(regions):
    result = create_voronoi_cartogram(regions, options=VoronoiOptions(n_iter=3))
    assert "compactness" in result.repair_topology("g").stages_run
    assert "compactness" not in result.repair_topology("g", compactness=False).stages_run
    assert "compactness" not in result.repair_topology().stages_run


def test_bouncing_points_settle():
    # the group spring and the relaxation push a coastal point back and forth
    from carto_flow import data

    districts = data.load_us_census(level="congressional_district", population=True)
    result = create_voronoi_cartogram(districts, weights="Population", group_by="State Name", premorph=True)
    assert result.metrics["stop_reason"] == "settled"
