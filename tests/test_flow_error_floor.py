"""The error floor is a fraction of the mean target area, not of a grid cell."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import box

from carto_flow import data
from carto_flow.flow_cartogram import CartogramWorkflow, MorphOptions, MorphStatus, create_flow_cartogram
from carto_flow.flow_cartogram.errors import floor_areas


@pytest.fixture(scope="module")
def districts():
    return data.load_us_census(population=True, level="congressional_district").reset_index(drop=True)


@pytest.fixture(scope="module")
def states():
    return data.load_us_census(population=True).reset_index(drop=True)


class TestOption:
    def test_default_is_a_thousandth_of_the_mean_target_area(self):
        assert MorphOptions().error_floor == 1e-3

    @pytest.mark.parametrize("value", [-0.1, 1.0, "x", True, None])
    def test_invalid_value_is_rejected(self, value):
        with pytest.raises(ValueError, match="error_floor"):
            MorphOptions(error_floor=value)

    def test_zero_is_allowed(self):
        assert MorphOptions(error_floor=0.0).error_floor == 0.0


class TestGridIndependence:
    def test_initial_errors_do_not_depend_on_the_grid(self, districts):
        """The same geometry and targets give the same reported error on every grid (issue 87)."""
        results = [
            CartogramWorkflow(
                districts, "Population", options=MorphOptions(grid=n, show_progress=False)
            ).original.get_errors()
            for n in (64, 128, 256, 512)
        ]
        means = [e.mean_error_pct for e in results]
        assert max(means) == pytest.approx(min(means), rel=1e-12)
        np.testing.assert_allclose(results[0].log_errors, results[-1].log_errors, rtol=1e-12)

    def test_the_floor_follows_the_option(self, districts):
        small = CartogramWorkflow(districts, "Population", options=MorphOptions(error_floor=1e-6, show_progress=False))
        large = CartogramWorkflow(districts, "Population", options=MorphOptions(error_floor=0.05, show_progress=False))
        assert large.original.get_errors().mean_error_pct < small.original.get_errors().mean_error_pct

    def test_a_zero_valued_region_has_a_finite_error(self, states):
        gdf = states.copy()
        gdf.loc[0, "Population"] = 0.0
        errors = CartogramWorkflow(gdf, "Population", options=MorphOptions(show_progress=False)).original.get_errors()
        assert np.isfinite(errors.mean_error_pct) and np.isfinite(errors.max_error_pct)

    def test_no_floor_gives_an_infinite_error_for_a_zero_value(self, states):
        gdf = states.copy()
        gdf.loc[0, "Population"] = 0.0
        with np.errstate(divide="ignore"):
            errors = CartogramWorkflow(
                gdf, "Population", options=MorphOptions(error_floor=0.0, show_progress=False)
            ).original.get_errors()
        assert np.isinf(errors.max_error_pct)


class TestMorphUnchangedForNormalRegions:
    def test_states_converge_in_the_same_iterations(self, states):
        """No state is below the floor, so the run is the one the one-cell floor gave."""
        result = create_flow_cartogram(states, "Population", options=MorphOptions(show_progress=False))
        assert result.status == MorphStatus.CONVERGED
        assert result.niterations == 112


def _squares(tiny: float) -> gpd.GeoDataFrame:
    """A 3 x 3 coverage and a separate square of weight *tiny*."""
    cells = [box(x * 10, y * 10, (x + 1) * 10, (y + 1) * 10) for y in range(3) for x in range(3)]
    return gpd.GeoDataFrame({"value": [1.0] * 9 + [tiny]}, geometry=[*cells, box(45, 10, 55, 20)])


class TestTinyPositiveWeight:
    """A region with a positive value has a floor of at most a quarter of its target (issue 361)."""

    def test_floor_areas(self):
        targets = np.array([0.0, 1e-6, 0.2, 3.0])
        floor = 0.1 * targets.mean()
        np.testing.assert_array_equal(floor_areas(targets, 0.1), [floor, 0.25e-6, 0.05, floor])
        np.testing.assert_array_equal(floor_areas(targets, 0.0), np.zeros(4))

    def test_unmorphed_error_is_the_true_error(self):
        gdf = _squares(1e-5)
        workflow = CartogramWorkflow(gdf, "value", options=MorphOptions(show_progress=False))
        target = gdf.area.sum() * 1e-5 / gdf["value"].sum()
        assert workflow.original.get_errors().log_errors[-1] == pytest.approx(np.log2(100.0 / target))

    def test_separate_region_reaches_its_target(self):
        gdf = _squares(1e-4)
        options = MorphOptions(grid=128, component_scaling="flow", show_progress=False)
        result = create_flow_cartogram(gdf, "value", options=options)
        target = gdf.area.sum() * 1e-4 / gdf["value"].sum()
        assert result.status == MorphStatus.CONVERGED
        assert result.to_geodataframe().area.iloc[-1] == pytest.approx(target, rel=options.max_tol)
