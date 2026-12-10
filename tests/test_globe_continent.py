"""Every cartogram type of one continent can be computed, converted to longitude and latitude and drawn."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from carto_flow import (
    MorphOptions,
    compact_coverage,
    create_flow_cartogram,
    create_symbol_cartogram,
    partition_geometries,
    plot_globe,
)
from carto_flow.data import load_world
from carto_flow.geo_utils import equal_area_crs, geodesic_area, to_lonlat
from carto_flow.noncontiguous_cartogram import create_noncontiguous_cartogram
from carto_flow.proportional_cartogram import generate_dot_density
from carto_flow.voronoi_cartogram import create_voronoi_cartogram


@pytest.fixture(scope="module")
def region():
    """Southern Africa, in the equal-area projection centered on it."""
    world = load_world()
    names = ["South Africa", "Namibia", "Botswana", "Zimbabwe", "Mozambique", "Lesotho", "eSwatini", "Zambia", "Angola"]
    countries = world[world["name"].isin(names)].reset_index(drop=True)
    assert len(countries) >= 8
    return countries.to_crs(equal_area_crs("laea", data=countries))


@pytest.mark.parametrize(
    "build",
    [
        lambda g: create_flow_cartogram(g, "pop_est", options=MorphOptions(grid=128, show_progress=False)),
        lambda g: create_noncontiguous_cartogram(g, "pop_est"),
        lambda g: create_voronoi_cartogram(g, weights="pop_est"),
        lambda g: create_symbol_cartogram(g, "pop_est"),
        lambda g: create_symbol_cartogram(g, "pop_est", layout="tiles"),
        lambda g: partition_geometries(g.assign(share=0.4), "share").set_geometry("geometry_share"),
        lambda g: generate_dot_density(g, "pop_est", n_dots=200, seed=0),
        lambda g: compact_coverage(g),
    ],
    ids=["flow", "noncontiguous", "voronoi", "symbols", "tiles", "partitions", "dots", "compaction"],
)
@pytest.mark.filterwarnings("ignore::UserWarning", "ignore::RuntimeWarning")
def test_continent_result_converts_and_draws(region, build):
    result = build(region)
    frame = result.to_geodataframe() if hasattr(result, "to_geodataframe") else result
    if not frame.geom_type.isin(["Point", "MultiPoint"]).all():
        np.testing.assert_allclose(geodesic_area(to_lonlat(frame)), frame.area, rtol=2e-3)
    drawn = plot_globe(result)
    assert drawn.collections
    assert abs(drawn.view[0] - 25) < 10 and abs(drawn.view[1] + 22) < 10
    plt.close("all")


def test_center_of_the_data():
    world = load_world()
    australia = world[world["name"] == "Australia"]
    for data in (australia, australia.to_crs("+proj=eqearth")):
        crs = equal_area_crs("laea", data=data)
        projected = australia.to_crs(crs)
        assert np.abs(projected.total_bounds).max() < 2.7e6


def test_center_arguments():
    world = load_world()
    with pytest.raises(ValueError, match="cannot be combined"):
        equal_area_crs("laea", data=world, lon_0=10)
    with pytest.raises(ValueError, match="cannot be combined"):
        equal_area_crs(data=world)
    with pytest.raises(ValueError, match="coordinate system"):
        equal_area_crs("laea", data=world.geometry.set_crs(None, allow_override=True))
