"""The warning about regions with a target below a grid cell that are off at the end of a run."""

import warnings

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import box

from carto_flow.flow_cartogram import CartogramWorkflow, LadderSpec, MorphOptions, MorphStatus
from carto_flow.flow_cartogram.resolution import warn_small_targets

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


@pytest.mark.parametrize(
    ("target", "error", "abs_tol"),
    [(2.0, 1.0, 0.0), (0.5, 0.05, 0.0), (0.0, 1.0, 0.0), (0.5, 1.0, 1.0)],
    ids=["above one cell", "within max_tol", "zero target", "within area tolerance"],
)
def test_not_counted(target: float, error: float, abs_tol: float) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_small_targets([error], [target], 1.0, 0.1, abs_tol, True, 2)
