"""TileLayout on unusual inputs: zero or NaN values, errors, displacement plots, pre_scale, group level, progress."""

from __future__ import annotations

import geopandas as gpd
import matplotlib
import numpy as np
import pytest
from shapely.geometry import box

from carto_flow.symbol_cartogram import TileLayout, create_symbol_cartogram, plot_displacement

matplotlib.use("Agg")


def _gdf(**columns) -> gpd.GeoDataFrame:
    geoms = [box(i, j, i + 1, j + 1) for j in range(3) for i in range(3)]
    return gpd.GeoDataFrame(columns or {"v": np.arange(1.0, 10.0)}, geometry=geoms)


def _run(gdf, layout=None, **kwargs):
    kwargs.setdefault("show_progress", False)
    return create_symbol_cartogram(gdf, layout=layout or TileLayout(), **kwargs)


def _per_region(result, n: int) -> np.ndarray:
    return np.bincount(result.layout_result.source_indices, minlength=n)


def test_zero_counts_get_no_tiles():
    counts = [0, 2, 3, 0, 2, 3, 0, 2, 3]
    result = _run(_gdf(n=counts), tile_count="n")
    np.testing.assert_array_equal(_per_region(result, 9), counts)
    assert len(result.symbols) == sum(counts)


def test_all_zero_tile_count_raises_a_clear_error():
    with pytest.raises(ValueError, match="zero in every row; at least one tile is needed"):
        _run(_gdf(n=[0] * 9), tile_count="n")


def test_nan_tile_count_names_the_cause():
    with pytest.raises(ValueError, match="Column 'n' contains 1 NaN value"):
        _run(_gdf(n=[1, 2, np.nan, 1, 1, 1, 1, 1, 1]), tile_count="n")


@pytest.mark.parametrize("with_counts", [False, True])
def test_nan_size_row_is_skipped(with_counts):
    size = [1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
    counts = [1, 2, 1, 3, 1, 2, 1, 1, 1]
    gdf = _gdf(v=size, n=counts)
    with pytest.warns(UserWarning, match="Skipping 1 rows with null values"):
        result = _run(gdf, size="v", **({"tile_count": "n"} if with_counts else {}))
    valid = result.layout_result.valid_mask
    assert valid.sum() == 8
    assert not valid[2]
    expected = sum(counts) - counts[2] if with_counts else 8
    assert len(result.symbols) == expected
    assert result.get_displacement_vectors().shape == (expected, 2)
    assert len(result.to_geodataframe()) == expected


@pytest.mark.parametrize("with_counts", [False, True])
def test_plot_displacement_and_vectors(with_counts):
    import matplotlib.pyplot as plt

    result = _run(_gdf(n=[1, 2, 1, 3, 1, 2, 1, 1, 1]), **({"tile_count": "n"} if with_counts else {}))
    plot = plot_displacement(result)
    assert plot.ax is not None
    assert result.get_displacement_vectors().shape == (len(result.symbols), 2)
    plt.close("all")


def test_pre_scale_keeps_the_symbols():
    gdf = gpd.GeoDataFrame(
        {"v": [1.0, 2.0, 3.0, 4.0]},
        geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1), box(0, 1, 1, 2), box(6, 0, 7, 1)],
    )
    plain = _run(gdf)
    scaled = _run(gdf, pre_scale=True)
    assert len(scaled.symbols) == len(plain.symbols) == 4
    assert scaled.symbols["original_index"].tolist() == [0, 1, 2, 3]


def test_group_level_export():
    gdf = _gdf(g=["a", "a", "b", "b", "b", "c", "c", "c", "c"])
    result = _run(gdf, group_by="g")
    assert len(result.to_geodataframe(level="group")) == 3

    counted = _run(_gdf(n=[1, 2, 1, 3, 1, 2, 1, 1, 1]), tile_count="n")
    assert len(counted.to_geodataframe(level="group")) == 9


def test_progress_messages(capsys):
    _run(_gdf(), show_progress=True)
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("[tiles]")]
    assert len(lines) == 3
    assert "pre-morph" not in "".join(lines)

    _run(_gdf(), show_progress=False)
    assert "[tiles]" not in capsys.readouterr().out


def test_progress_messages_with_pre_morph(capsys):
    _run(_gdf(), layout=TileLayout(pre_morph=True), show_progress=True)
    out = capsys.readouterr().out
    assert "[tiles] pre-morph" in out
    assert out.index("[tiles] pre-morph") < out.index("[tiles] assigning")
