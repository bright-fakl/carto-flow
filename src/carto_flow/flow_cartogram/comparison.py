"""
Comparison utilities for cartogram results.

Utilities for comparing original and morphed geometries.

Classes
-------
ComparisonResult
    Dataclass containing comparison metrics.

Functions
---------
compare_results
    Compare two morphing results statistically.
compute_displacement_vectors
    Compute centroid displacement vectors.

Examples
--------
>>> from carto_flow.flow_cartogram import create_flow_cartogram
>>> from carto_flow.flow_cartogram.comparison import compare_results
>>>
>>> # Compare original to morphed
>>> result = create_flow_cartogram(gdf, 'population')
>>> comparison = compare_results(gdf, result)
>>> print(f"Mean displacement: {comparison.mean_displacement:.2f}")
Mean displacement: ...
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from .cartogram import Cartogram

__all__ = [
    "ComparisonResult",
    "compare_results",
    "compute_centroid_shifts",
    "compute_displacement_vectors",
]


@dataclass
class ComparisonResult:
    """Result of comparing original geometries to morphed geometries.

    Attributes
    ----------
    centroid_shifts : np.ndarray
        Array of (dx, dy) shifts for each geometry's centroid.
        Positive dx means the centroid moved right (east).
        Positive dy means the centroid moved up (north).
    mean_displacement : float
        Mean displacement distance across all geometries.
    max_displacement : float
        Maximum displacement distance.
    area_changes : np.ndarray
        Relative area change for each geometry (morphed_area / original_area).
        Values > 1 indicate the geometry grew; values < 1 indicate shrinkage.
    mean_area_change : float
        Mean relative area change across all geometries.

    Examples
    --------
    >>> comparison = compare_results(gdf, result)
    >>> print(f"Mean displacement: {comparison.mean_displacement:.2f}")
    Mean displacement: ...
    >>> df = comparison.to_dataframe()
    >>> _ = df.sort_values('displacement', ascending=False).head(10)
    """

    centroid_shifts: np.ndarray
    mean_displacement: float
    max_displacement: float
    area_changes: np.ndarray
    mean_area_change: float

    def to_dataframe(self) -> pd.DataFrame:
        """Convert per-geometry metrics to a DataFrame.

        Returns
        -------
        pd.DataFrame
            DataFrame with columns:
            - dx: X-component of centroid shift
            - dy: Y-component of centroid shift
            - displacement: Euclidean distance moved
            - area_change: Relative area change (morphed/original)

        Examples
        --------
        >>> df = comparison.to_dataframe()
        >>> # Find geometries that moved the most
        >>> _ = df.nlargest(5, 'displacement')
        >>> # Find geometries that grew the most
        >>> _ = df.nlargest(5, 'area_change')

        Join with original GeoDataFrame to see which regions changed:

        >>> comparison = compare_results(gdf, result)
        >>> df = comparison.to_dataframe()
        >>> # Join metrics with original data (same row order)
        >>> gdf_with_metrics = gdf.join(df)
        >>> # Now filter/sort by any column
        >>> _ = gdf_with_metrics.nlargest(5, 'displacement')[['name', 'population', 'displacement']]
        """
        displacements = np.sqrt(self.centroid_shifts[:, 0] ** 2 + self.centroid_shifts[:, 1] ** 2)
        return pd.DataFrame({
            "dx": self.centroid_shifts[:, 0],
            "dy": self.centroid_shifts[:, 1],
            "displacement": displacements,
            "area_change": self.area_changes,
        })


def compare_results(
    original: Any,
    morphed: "Cartogram",
) -> ComparisonResult:
    """Compare original geometries to a morphing result.

    Parameters
    ----------
    original : GeoDataFrame or Cartogram
        Original geometries (GeoDataFrame) or a Cartogram to compare against
    morphed : Cartogram
        Cartogram result containing transformed geometries. Shifts and area changes are measured in the coordinates of
        its computation (``morphed.projection``); a GeoDataFrame given as *original* is converted to them.

    Returns
    -------
    ComparisonResult
        Statistical comparison of the two geometry sets

    Examples
    --------
    Compare original GeoDataFrame to morphed result:

    >>> result = create_flow_cartogram(gdf, 'population')
    >>> comparison = compare_results(gdf, result)
    >>> print(f"Mean displacement: {comparison.mean_displacement:.2f}")
    Mean displacement: ...

    Compare two different morphing results:

    >>> result1 = create_flow_cartogram(gdf, 'population', options=MorphOptions.preset_fast())
    >>> result2 = create_flow_cartogram(gdf, 'population', options=MorphOptions.preset_high_quality())
    >>> comparison = compare_results(result1, result2)
    """
    # Extract geometries from either GeoDataFrame or Cartogram
    gdf1 = (
        original._computed_geometry() if hasattr(original, "_computed_geometry") else morphed._computed_frame(original)
    )
    gdf2 = morphed._computed_geometry()

    # Compute centroid shifts
    shifts = compute_centroid_shifts(gdf1, gdf2)
    distances = np.sqrt(shifts[:, 0] ** 2 + shifts[:, 1] ** 2)

    # Compute area changes (handle both GeoDataFrame and list of geometries)
    geoms1 = gdf1.geometry if hasattr(gdf1, "geometry") else gdf1
    geoms2 = gdf2.geometry if hasattr(gdf2, "geometry") else gdf2
    areas1 = np.array([g.area for g in geoms1])
    areas2 = np.array([g.area for g in geoms2])
    area_changes = np.where(areas1 > 0, areas2 / areas1, 1.0)

    return ComparisonResult(
        centroid_shifts=shifts,
        mean_displacement=float(np.mean(distances)),
        max_displacement=float(np.max(distances)),
        area_changes=area_changes,
        mean_area_change=float(np.mean(area_changes)),
    )


def compute_displacement_vectors(
    original: Any,
    morphed: "Cartogram",
) -> np.ndarray:
    """Compute displacement vectors between original and morphed centroids.

    Parameters
    ----------
    original : GeoDataFrame
        Original GeoDataFrame before morphing
    morphed : Cartogram
        Cartogram result containing transformed geometries

    Returns
    -------
    np.ndarray
        Array of shape (n_geometries, 2) containing (dx, dy) displacement vectors

    Examples
    --------
    >>> vectors = compute_displacement_vectors(gdf, result)
    >>> for i, (dx, dy) in enumerate(vectors[:2]):
    ...     print(f"Geometry {i}: moved ({dx:.2f}, {dy:.2f})")
    Geometry ...: moved (..., ...)
    Geometry ...: moved (..., ...)
    """
    return compute_centroid_shifts(original, morphed.get_geometry())


def compute_centroid_shifts(
    geom1: Any,
    geom2: Any,
) -> np.ndarray:
    """Compute centroid shifts between two geometry collections.

    Parameters
    ----------
    geom1 : GeoDataFrame or geometry array
        First set of geometries
    geom2 : GeoDataFrame or geometry array
        Second set of geometries

    Returns
    -------
    np.ndarray
        Array of shape (n_geometries, 2) containing (dx, dy) shifts
    """
    # Extract geometry lists
    geoms1 = geom1.geometry if hasattr(geom1, "geometry") else geom1
    geoms2 = geom2.geometry if hasattr(geom2, "geometry") else geom2

    # Compute centroids
    centroids1 = np.array([[g.centroid.x, g.centroid.y] for g in geoms1])
    centroids2 = np.array([[g.centroid.x, g.centroid.y] for g in geoms2])

    # Compute shifts
    return centroids2 - centroids1
