"""Results hold the map: states, exports, saving, continuing and animating them."""

import json
import pickle
import warnings

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import numpy as np
import pytest
import shapely
from shapely.geometry import box

from carto_flow.flow_cartogram import Cartogram, CartogramWorkflow, MorphOptions, create_flow_cartogram
from carto_flow.flow_cartogram.animation import (
    animate_geometry_keyframes,
    animate_morph_history,
    animate_workflow,
    morph_timeline,
)

pytestmark = pytest.mark.filterwarnings("ignore:The morph stalled", "ignore:Grid resolution")

OPTIONS = MorphOptions(n_iter=60, grid=64, show_progress=False)


def _quiet(function, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return function(*args, **kwargs)


def _caps() -> gpd.GeoDataFrame:
    """Four regions, one around the north pole."""
    cap = box(-180, 60, 180, 90)
    south = [box(-180, -60, -60, 60), box(-60, -60, 60, 60), box(60, -60, 180, 60)]
    geometries = shapely.segmentize([cap, *south], 2)
    return gpd.GeoDataFrame({"a": [6.0, 1.0, 2.0, 1.0], "b": [1.0, 4.0, 1.0, 2.0]}, geometry=geometries, crs=4326)


def _squares() -> gpd.GeoDataFrame:
    squares = [box(i, j, i + 1, j + 1) for i in range(3) for j in range(3)]
    geometries = shapely.transform(shapely.segmentize(np.array(squares), 0.25), lambda c: c * 1e5)
    return gpd.GeoDataFrame({"v": np.arange(1.0, 10.0) ** 2}, geometry=geometries, crs="EPSG:3035")


def _draw(animation) -> None:
    for frame in range(animation._save_count):
        animation._func(frame)
    matplotlib.pyplot.close(animation._fig)


@pytest.fixture(scope="module", params=["plane", "sphere"])
def workflow(request) -> CartogramWorkflow:
    if request.param == "plane":
        out = _quiet(CartogramWorkflow, _squares(), "v")
    else:
        out = _quiet(CartogramWorkflow, _caps(), "a", projection="sphere")
    _quiet(out.morph, OPTIONS.copy_with(validity="repair-crossings", snapshot_every=20))
    _quiet(out.morph, n_iter=30)
    return out


def test_save_and_load_keep_the_state_exactly(workflow, tmp_path):
    result = workflow.last
    result.save(tmp_path / "result.json")
    loaded = Cartogram.load(tmp_path / "result.json")
    for name in ("points", "added_from", "added_to", "added_at", "ring_areas", "x0", "outline"):
        np.testing.assert_array_equal(getattr(loaded.best._state, name), getattr(result.best._state, name))
    np.testing.assert_array_equal(loaded.best._state.layout.vertex, result.best._state.layout.vertex)
    assert np.all(shapely.equals_exact(loaded.best.geometry, result.best.geometry))
    exported = _quiet(result.to_geodataframe).geometry.values
    assert np.all(shapely.equals_exact(_quiet(loaded.to_geodataframe).geometry.values, exported))


def test_continuing_after_loading_equals_continuing(workflow):
    loaded = pickle.loads(pickle.dumps(workflow))  # noqa: S301
    one = _quiet(workflow.morph, n_iter=20)
    other = _quiet(loaded.morph, n_iter=20)
    np.testing.assert_array_equal(one.best._state.points, other.best._state.points)
    workflow.pop()


def test_workflow_states_blend(workflow):
    _draw(animate_workflow(workflow, duration=1, fps=4))
    _draw(animate_geometry_keyframes([workflow[0], workflow[1], workflow[2]], duration=1, fps=4))
    _draw(animate_morph_history(workflow[1], duration=1, fps=4))
    keyframes, times = morph_timeline(workflow[1])
    _draw(animate_geometry_keyframes(keyframes, keyframe_times=times, duration=1, fps=4))


def test_file_of_2x_with_polygons_loads(tmp_path):
    result = _quiet(create_flow_cartogram, _squares(), "v", options=OPTIONS)
    result.save(tmp_path / "result.json")
    data = json.loads((tmp_path / "result.json").read_text())
    del data["state"]
    data["latest_geometries"] = [g.__geo_interface__ for g in result.best.geometry]
    (tmp_path / "old.json").write_text(json.dumps(data))
    loaded = Cartogram.load(tmp_path / "old.json")
    assert np.all(shapely.equals_exact(loaded.to_geodataframe().geometry.values, result.best.geometry))


def test_exports_on_the_sphere():
    result = _quiet(create_flow_cartogram, _caps(), "a", options=OPTIONS, projection="sphere")
    state = result.best._state
    plain = _quiet(result.to_geodataframe)
    fine = result.to_geodataframe(line_tolerance=100.0)
    assert plain.geometry.is_valid.all()
    # the points of the state, plus those of the cuts
    assert shapely.get_num_coordinates(plain.geometry).sum() <= len(state.layout.vertex) + 20
    assert shapely.get_num_coordinates(fine.geometry).sum() > shapely.get_num_coordinates(plain.geometry).sum()
    assert fine.crs == plain.crs == "EPSG:4326"


def test_export_warns_when_an_area_differs(monkeypatch):
    result = _quiet(create_flow_cartogram, _caps(), "a", options=OPTIONS, projection="sphere")
    monkeypatch.setattr("carto_flow.flow_cartogram.cartogram._AREA_WARNING", 1e-12)
    with pytest.warns(UserWarning, match="more than 1 %.*line_tolerance"):
        result.to_geodataframe()


def test_line_tolerance_needs_the_sphere():
    result = _quiet(create_flow_cartogram, _squares(), "v", options=OPTIONS)
    with pytest.raises(ValueError, match="line_tolerance"):
        result.to_geodataframe(line_tolerance=100.0)


def test_separate_sphere_runs():
    """Keyframes of separate runs: the cartograms blend; their exports are not paired by index."""
    gdf = _caps()
    a = _quiet(create_flow_cartogram, gdf, "a", options=OPTIONS, projection="sphere")
    b = _quiet(create_flow_cartogram, gdf, "b", options=OPTIONS, projection="sphere")
    _draw(animate_geometry_keyframes([a, b], duration=1, fps=4))
    frames = [_quiet(a.to_geodataframe), _quiet(b.to_geodataframe, line_tolerance=100.0)]
    with pytest.raises(ValueError, match="same vertices"):
        _draw(animate_geometry_keyframes(frames, duration=1, fps=4))


@pytest.mark.parametrize("projection", ["auto", "sphere"])
def test_input_table_and_cartogram_as_keyframes(projection):
    """The table of the input has fewer points than the result; it is read again as the run read it."""
    gdf = _caps()
    result = _quiet(create_flow_cartogram, gdf, "a", options=OPTIONS, projection=projection)
    _draw(animate_geometry_keyframes([gdf, result], duration=1, fps=4, facecolor=None))


def test_points_added_on_reading_projected_input_are_marked():
    gdf = _squares()
    gdf.geometry = shapely.simplify(gdf.geometry.values, 1.0)  # sides of 100 km
    workflow = _quiet(CartogramWorkflow, gdf, "v", projection="sphere")
    state = workflow.original.best._state
    added = state.added_from >= 0
    assert added.sum() > 0
    assert np.all((state.added_at[added] > 0) & (state.added_at[added] < 1))
    assert np.all(state.added_from[state.added_from[added]] < 0)
