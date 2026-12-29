"""The warning about regions with a target below a grid cell that are off at the end of a run."""

import warnings

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import box

from carto_flow.flow_cartogram import (
    CartogramWorkflow,
    LadderSpec,
    MorphOptions,
    MorphStatus,
    create_flow_cartogram,
)
from carto_flow.flow_cartogram.resolution import warn_small_targets
from carto_flow.flow_cartogram.stall import StallMonitor
from carto_flow.geo_utils import densify_coverage
from carto_flow.voronoi_cartogram import VoronoiOptions, create_voronoi_cartogram

pytestmark = pytest.mark.filterwarnings("ignore:Grid resolution", "ignore:Vertex density", "ignore:Input geometries")

MATCH = "Small targets"


def _squares(tiny: float) -> gpd.GeoDataFrame:
    geoms = [box(i, j, i + 1, j + 1) for i in range(4) for j in range(4)]
    values = np.ones(16)
    values[5] = tiny
    return gpd.GeoDataFrame({"v": values}, geometry=geoms, crs="EPSG:3857")


def _run(tiny: float, options: MorphOptions) -> tuple[CartogramWorkflow, list[str]]:
    workflow = CartogramWorkflow(_squares(tiny), "v", options=options)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        workflow.morph()
    return workflow, [str(w.message) for w in record if MATCH in str(w.message)]


def test_off_region_below_one_cell_warns() -> None:
    workflow, messages = _run(1e-4, MorphOptions(grid=64, n_iter=100, show_progress=False))
    assert workflow.last.status != MorphStatus.CONVERGED
    assert len(messages) == 1
    assert "1 region with a target below one grid cell" in messages[0]
    assert 'grid="auto"' in messages[0]


def test_converged_run_does_not_warn() -> None:
    workflow, messages = _run(0.5, MorphOptions(grid=64, show_progress=False))
    assert workflow.last.status == MorphStatus.CONVERGED
    assert not messages


def test_zero_value_is_not_counted() -> None:
    _, messages = _run(0.0, MorphOptions(grid=64, n_iter=3, show_progress=False))
    assert not messages


def test_ladder_warns_once_without_suggesting_auto() -> None:
    options = MorphOptions(grid=LadderSpec(min_resolution=32, levels=2), n_iter=100, show_progress=False)
    workflow, messages = _run(1e-4, options)
    assert workflow.last.status != MorphStatus.CONVERGED
    assert len(messages) == 1
    assert "auto" not in messages[0]


def test_morph_multiresolution_does_not_suggest_auto() -> None:
    workflow = CartogramWorkflow(_squares(1e-4), "v", options=MorphOptions(n_iter=100, show_progress=False))
    with pytest.warns(UserWarning, match=MATCH) as record:
        workflow.morph_multiresolution(min_resolution=32, levels=2)
    messages = [str(w.message) for w in record if MATCH in str(w.message)]
    assert len(messages) == 1
    assert "auto" not in messages[0]


def _pair(side: float) -> gpd.GeoDataFrame:
    """Two adjacent squares of weights 1 and 2: an input that is tiny on the globe."""
    gdf = gpd.GeoDataFrame(
        {"v": [1.0, 2.0]}, geometry=[box(0, 0, side, side), box(side, 0, 2 * side, side)], crs="EPSG:3857"
    )
    return densify_coverage(gdf, max_segment_length=side / 10)


@pytest.mark.parametrize("side", [10.0, 1000.0])
def test_small_input_on_the_sphere_names_a_flat_projection_once(side: float) -> None:
    with pytest.warns(UserWarning, match=MATCH) as record:
        result = create_flow_cartogram(_pair(side), "v", options=MorphOptions(show_progress=False), projection="sphere")
    assert result.status != MorphStatus.CONVERGED
    (message,) = [str(w.message) for w in record if MATCH in str(w.message)]
    assert "2 regions" in message
    assert "Grid resolution warning" in message
    assert "finer grid" not in message
    (before,) = [str(w.message) for w in record if "Grid resolution:" in str(w.message)]
    assert "no grid up to 2048 does; for this local input a flat projection" in before
    assert "grid=" not in before


def test_no_finer_grid_is_advised_when_none_up_to_the_maximum_resolves_the_target() -> None:
    _, messages = _run(1e-6, MorphOptions(grid=64, n_iter=20, show_progress=False))
    (message,) = messages
    assert "Grid resolution warning" in message
    assert "finer grid" not in message


def test_voronoi_premorph_of_a_small_input_on_the_sphere_warns() -> None:
    options = VoronoiOptions(n_iter=2, show_progress=False)
    with pytest.warns(UserWarning, match=MATCH):
        create_voronoi_cartogram(_pair(1000.0), weights="v", premorph=True, options=options, projection="sphere")


@pytest.mark.parametrize(
    ("target", "error", "abs_tol"),
    [(2.0, 1.0, 0.0), (0.5, 0.05, 0.0), (0.0, 1.0, 0.0), (0.5, 1.0, 1.0)],
    ids=["above one cell", "within max_tol", "zero target", "within area tolerance"],
)
def test_not_counted(target: float, error: float, abs_tol: float) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_small_targets([error], [target], 1.0, 0.1, abs_tol, "Use a finer grid.", 2)


def test_advice_names_auto_where_no_grid_resolves_the_target() -> None:
    _, messages = _run(1e-9, MorphOptions(grid=64, n_iter=20, show_progress=False))
    assert 'grid="auto" can bring' in messages[0]


def _stall_message(options: MorphOptions, gdf=None, **kwargs) -> str:
    workflow = CartogramWorkflow(_squares(1e-4) if gdf is None else gdf, "v", options=options, **kwargs)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        workflow.morph()
    assert workflow.last.status == MorphStatus.STALLED
    (message,) = [str(w.message) for w in record if "The morph stalled" in str(w.message)]
    return message


@pytest.mark.parametrize(
    ("grid", "named"), [(64, True), (LadderSpec(min_resolution=32, levels=2), False), (2048, False)]
)
def test_stall_warning_names_auto_for_a_single_coarse_grid(grid, named, monkeypatch) -> None:
    monkeypatch.setattr(StallMonitor, "update", lambda self, *args: True)
    message = _stall_message(MorphOptions(grid=grid, show_progress=False))
    assert ('grid="auto"' in message) == named


def test_stall_warning_does_not_name_auto_on_the_sphere(monkeypatch) -> None:
    monkeypatch.setattr(StallMonitor, "update", lambda self, *args: True)
    message = _stall_message(MorphOptions(grid=64, show_progress=False), _pair(1e6), projection="sphere")
    assert 'grid="auto"' not in message
