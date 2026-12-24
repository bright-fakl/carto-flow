"""A sphere morph whose rings degrade beyond what can be represented returns its best iterate."""

import warnings

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import Point, box

from carto_flow.data import load_world
from carto_flow.flow_cartogram import Cartogram, CartogramWorkflow, MorphOptions, MorphStatus, create_flow_cartogram
from carto_flow.flow_cartogram.sphere_rings import DegradedRingError, SphereRings
from carto_flow.symbol_cartogram.layouts.tiles._premorph import morph_pieces
from carto_flow.voronoi_cartogram.api import _premorph as voronoi_premorph


def _asia() -> gpd.GeoDataFrame:
    world = load_world()
    return world[(world.continent == "Asia") & (world.gdp_md_est > 0)].reset_index(drop=True)


def _options(**overrides) -> MorphOptions:
    settings: dict = {"grid": 16, "stall_patience": None, "n_iter": 3000, "show_progress": False}
    return MorphOptions(**(settings | overrides))


def _morph(gdf, **kwargs) -> Cartogram:
    kwargs.setdefault("options", _options())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return create_flow_cartogram(gdf, "gdp_md_est", projection="sphere", **kwargs)


def _fail_after(monkeypatch, iterations: int, error: BaseException) -> None:
    """Raise *error* in the displacement of the regions that follows *iterations* completed ones."""
    original, calls = SphereRings.displace, {}

    def displace(rings, *args):
        calls[id(rings)] = calls.get(id(rings), 0) + 1
        if calls[id(rings)] > iterations:
            raise error
        original(rings, *args)

    monkeypatch.setattr(SphereRings, "displace", displace)


def test_degraded_ring_ends_the_run_with_the_best_iterate(tmp_path):
    with pytest.warns(UserWarning, match=r"failed in iteration \d+: .* enclose both poles") as caught:
        result = create_flow_cartogram(_asia(), "gdp_md_est", options=_options(), projection="sphere")
    assert result.status == MorphStatus.FAILED
    assert 0 < result.best_iteration <= result.niterations < 3000
    message = next(str(w.message) for w in caught if "failed in iteration" in str(w.message))
    errors = result.get_errors()
    assert f"iteration {result.niterations + 1}:" in message
    assert f"that, {result.best_iteration} (mean area error {errors.mean_error_pct:.3g} %" in message
    assert f"max {errors.max_error_pct:.3g} %" in message
    assert "stall_patience" in message
    # the returned geometries are those of the best iterate, as a run that ends there returns them
    expected = _morph(_asia(), options=_options(n_iter=result.best_iteration))
    geometry = result.to_geodataframe().geometry
    assert shapely.equals_exact(geometry.values, expected.to_geodataframe().geometry.values, 1e-9).all()
    np.testing.assert_allclose(errors.log_errors, expected.get_errors().log_errors)

    result.save(tmp_path / "failed.json")
    assert Cartogram.load(tmp_path / "failed.json").status == MorphStatus.FAILED


def test_failed_run_restores_points_and_can_be_continued(monkeypatch):
    asia = _asia()
    landmarks = {
        "points": gpd.GeoDataFrame(geometry=[Point(100, 30), Point(50, 30)], crs="EPSG:4326"),
        "areas": gpd.GeoDataFrame(geometry=[box(80, 20, 90, 30)], crs="EPSG:4326"),
    }
    options = _options(n_iter=20)
    expected = _morph(asia, options=options, landmarks=landmarks)
    _fail_after(monkeypatch, expected.best_iteration + 3, DegradedRingError("degraded"))
    workflow = CartogramWorkflow(asia, "gdp_md_est", landmarks, options=_options(), projection="sphere")
    with pytest.warns(UserWarning, match="failed in iteration"):
        result = workflow.morph()
    assert result.status == MorphStatus.FAILED
    assert result.niterations == expected.best_iteration + 3
    assert result.best_iteration == expected.best_iteration
    for name, frame in result.get_landmarks().items():
        other = expected.get_landmarks()[name]
        assert shapely.equals_exact(frame.geometry.values, other.geometry.values, 1e-9).all(), name

    monkeypatch.undo()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert workflow.morph(n_iter=2).niterations == 2


def test_degraded_ring_without_an_earlier_iterate_raises(monkeypatch):
    _fail_after(monkeypatch, 0, DegradedRingError("degraded"))
    with pytest.raises(DegradedRingError):
        _morph(_asia())


@pytest.mark.parametrize("error", [ValueError("other"), MemoryError(), KeyboardInterrupt()])
def test_other_errors_are_not_caught(monkeypatch, error):
    _fail_after(monkeypatch, 3, error)
    with pytest.raises(type(error)):
        _morph(_asia())


def test_pre_morphs_continue_from_a_failed_run(monkeypatch):
    asia = _asia()
    _fail_after(monkeypatch, 3, DegradedRingError("degraded"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        morph, geometries = voronoi_premorph(asia, "gdp_md_est", _options(), sphere=True)
    assert morph.status == MorphStatus.FAILED
    assert len(geometries) == len(asia)
    assert any("premorph flow cartogram failed" in str(w.message) for w in caught)

    _fail_after(monkeypatch, 3, DegradedRingError("degraded"))
    pieces = [box(0, 0, 1e6, 1e6), box(1e6, 0, 2e6, 1e6)]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        shapes, morphed = morph_pieces(pieces, np.array([1, 9]), _options(), False, sphere=True)
    assert morphed and len(shapes) == 2
    assert any("the morph failed and these are its best shapes" in str(w.message) for w in caught)


def test_restoring_rings_restores_the_area_followed_with_them():
    """A state is restored with its areas: set as coordinates, they would be compared with the current ones."""
    rings = SphereRings([box(0, 0, 1e6, 1e6)])
    state, area = rings.state(), rings.compute_areas()
    rings.whole = rings.whole + 1
    rings.restore(state)
    np.testing.assert_array_equal(rings.compute_areas(), area)
    np.testing.assert_array_equal(rings.whole, [0])
