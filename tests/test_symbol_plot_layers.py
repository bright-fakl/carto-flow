"""Every layer of ``plot_adjacency`` and ``plot_displacement`` follows the ``projection`` argument."""

import matplotlib

matplotlib.use("Agg")

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pytest
import shapely
from shapely.geometry import box

from carto_flow import create_symbol_cartogram
from carto_flow.symbol_cartogram.visualization import plot_adjacency, plot_displacement

ORTHO = "+proj=ortho +lat_0=40 +lon_0=-105"
PROJECTIONS = ["auto", None, "EPSG:3857", "+proj=eqearth +lon_0=150", ORTHO]
BOXES = [(x, y, x + 5, y + 5) for x in (-110, -105) for y in (35, 40)]


def _regions(boxes, crs="EPSG:4326"):
    geometry = gpd.GeoSeries([box(*b) for b in boxes], crs="EPSG:4326").segmentize(1)
    frame = gpd.GeoDataFrame({"value": np.arange(1.0, len(boxes) + 1)}, geometry=geometry)
    return frame.set_crs(None, allow_override=True) if crs is None else frame.to_crs(crs)


@pytest.fixture(scope="module", params=["geographic", "projected", "no crs", "sphere"])
def case(request):
    crs = {"projected": "EPSG:5070", "no crs": None}.get(request.param, "EPSG:4326")
    gdf = _regions(BOXES, crs)
    options = {"projection": "sphere"} if request.param == "sphere" else {}
    return gdf, create_symbol_cartogram(gdf, "value", show_progress=False, **options)


def _centers(result, projection):
    """The middle of every symbol as plot() draws it."""
    ax = result.plot(projection=projection).ax
    centers = np.array([p.get_extents().bounds for p in ax.collections[0].get_paths()])
    plt.close("all")
    return centers[:, :2] + centers[:, 2:] / 2, centers[:, 2:].max()


@pytest.mark.parametrize("show_symbols", [True, False])
@pytest.mark.parametrize("projection", PROJECTIONS)
def test_links_nodes_and_arrows_are_at_the_symbols(case, projection, show_symbols):
    _, result = case
    centers, width = _centers(result, projection)
    tolerance = 0.05 * width

    links = plot_adjacency(result, projection=projection, show_symbols=show_symbols)
    np.testing.assert_allclose(links.nodes.get_offsets(), centers, atol=tolerance)
    for (i, j), segment in zip(links.edge_pairs, links.edges.get_segments(), strict=True):
        np.testing.assert_allclose(segment[[0, -1]], centers[[i, j]], atol=tolerance)

    arrows = plot_displacement(result, projection=projection, show_symbols=show_symbols).arrows
    tips = np.column_stack([arrows.X + arrows.U, arrows.Y + arrows.V])
    np.testing.assert_allclose(tips, centers, atol=tolerance)
    plt.close("all")


@pytest.mark.parametrize("projection", PROJECTIONS)
def test_original_geometries_and_positions_follow_projection(case, projection):
    gdf, result = case
    # where plot() draws source_gdf: converted if the result and the frame have a coordinate system
    view = result._view_target(projection)
    expected = gdf if view is None or gdf.crs == view else gdf.to_crs(view)

    plot = plot_adjacency(
        result, original_gdf=gdf, show_original=True, use_original_positions=True, projection=projection
    )
    outlines = np.vstack([p.vertices for c in plot.original_collections for p in c.get_paths()])
    bounds = np.concatenate([outlines.min(axis=0), outlines.max(axis=0)])
    size = np.ptp(expected.total_bounds[[0, 2]])
    np.testing.assert_allclose(bounds, expected.total_bounds, atol=0.02 * size)
    for node, region in zip(plot.nodes.get_offsets(), expected.geometry, strict=True):
        assert region.buffer(0.02 * size).contains(shapely.Point(node))

    arrows = plot_displacement(result, projection=projection).arrows
    for start, region in zip(np.column_stack([arrows.X, arrows.Y]), expected.geometry, strict=True):
        assert region.buffer(0.02 * size).contains(shapely.Point(start))
    plt.close("all")


@pytest.mark.parametrize("projection", ["auto", None])
def test_link_and_arrow_across_the_edge_of_the_map(projection):
    gdf = _regions([(170, -10, 180, 10), (-180, -10, -170, 10)])
    result = create_symbol_cartogram(gdf, "value", projection="sphere", show_progress=False)
    plot = plot_adjacency(result, projection=projection)
    (segment,) = plot.edges.get_paths()
    x = segment.vertices[:, 0]
    width = 360.0 if projection is None else 3.45e7  # of the whole map
    # two parts, each at one edge of the map
    assert np.isnan(x).sum() == 1
    steps = np.abs(np.diff(x))
    assert np.nanmax(steps) < 0.02 * width
    assert np.nanmin(x) < -0.4 * width
    assert np.nanmax(x) > 0.4 * width

    arrows = plot_displacement(result, projection=projection).arrows
    assert np.abs(arrows.U).max() < 0.1 * width
    plt.close("all")


@pytest.mark.parametrize("function", [plot_adjacency, plot_displacement])
def test_raises_when_nothing_has_a_position(function):
    result = create_symbol_cartogram(_regions(BOXES), "value", show_progress=False)
    with pytest.raises(ValueError, match="No position to draw"):
        function(result, projection="+proj=ortho +lon_0=75", show_symbols=False)
    plt.close("all")
