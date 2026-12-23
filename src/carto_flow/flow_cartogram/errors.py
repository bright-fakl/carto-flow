"""
Error metrics for morphing computation.

Classes
-------
MorphErrors
    Structured error metrics from morphing computation.

Functions
---------
compute_error_metrics
    Compute error metrics based on log2 ratio of current to target areas.
lagging_error, effective_log_errors, count_unresolved
    The errors the convergence test sees when regions within an absolute area tolerance are excused, and the regions
    that are excused although their relative error exceeds the tolerance.
"""

from dataclasses import dataclass

import numpy as np

__all__ = [
    "MorphErrors",
    "compute_error_metrics",
    "count_unresolved",
    "effective_log_errors",
    "lagging_error",
]


@dataclass
class MorphErrors:
    """Structured error metrics from morphing computation.

    Attributes
    ----------
    log_errors : np.ndarray
        Array of log2 area errors for each geometry.
        Computed as log2(current_area / target_area).
        Positive values indicate oversized regions, negative values indicate
        undersized regions. This representation is symmetric: a value of +1
        means 2x too large, -1 means 2x too small.
    mean_log_error : float
        Mean of absolute log2 errors across all geometries.
    max_log_error : float
        Maximum of absolute log2 errors across all geometries.
    errors_pct : np.ndarray
        Approximate percentage error for each geometry.
        Computed as sign(log_error) * (2^|log_error| - 1) * 100.
    mean_error_pct : float
        Mean approximate percentage error across all geometries.
    max_error_pct : float
        Maximum approximate percentage error across all geometries.
    """

    log_errors: np.ndarray
    mean_log_error: float
    max_log_error: float
    errors_pct: np.ndarray
    mean_error_pct: float
    max_error_pct: float

    def __repr__(self) -> str:
        """Concise string representation for terminal display."""
        return f"MorphErrors(mean_log={self.mean_log_error:.4f}, max_log={self.max_log_error:.4f}, mean_pct={self.mean_error_pct:.1f}%, max_pct={self.max_error_pct:.1f}%)"


def floor_areas(target_areas: np.ndarray, error_floor: float) -> np.ndarray:
    """Floor area of each region for the errors, see ``MorphOptions.error_floor``.

    ``error_floor * mean(target_areas)``, and at most a quarter of the target of a region with a positive target.
    """
    floor = error_floor * float(np.mean(target_areas))
    return np.where(target_areas > 0, np.minimum(floor, 0.25 * target_areas), floor)


def compute_error_metrics(
    current_areas: np.ndarray, target_areas: np.ndarray, eps: float | np.ndarray = 0.0
) -> MorphErrors:
    """Compute error metrics based on log2 ratio of current to target areas.

    Parameters
    ----------
    current_areas : np.ndarray
        Current areas of geometries
    target_areas : np.ndarray
        Target areas
    eps : float or np.ndarray, optional
        Floor applied to both current and target areas before taking the
        log2 ratio, one value or one per geometry. Areas at or below this value are treated as equal to it,
        so a zero (or near-zero) area no longer produces an infinite error.
        Defaults to 0.0, which leaves the ratio unclamped.

    Returns
    -------
    MorphErrors
        Structured error metrics object containing all error fields.
    """
    log_errors = np.log2(np.maximum(current_areas, eps) / np.maximum(target_areas, eps))
    max_log_error = float(np.max(np.abs(log_errors)))
    mean_log_error = float(np.mean(np.abs(log_errors)))

    errors_pct = np.sign(log_errors) * (2 ** np.abs(log_errors) - 1) * 100
    max_error_pct = float((2**max_log_error - 1) * 100)
    mean_error_pct = float((2**mean_log_error - 1) * 100)

    return MorphErrors(
        log_errors=log_errors,
        mean_log_error=mean_log_error,
        max_log_error=max_log_error,
        errors_pct=errors_pct,
        mean_error_pct=mean_error_pct,
        max_error_pct=max_error_pct,
    )


def effective_log_errors(
    log_errors: np.ndarray, current_areas: np.ndarray, target_areas: np.ndarray, abs_tol: float
) -> np.ndarray:
    """Log2 errors with the regions within the absolute area tolerance set to zero.

    A region is within the tolerance when ``|current - target| <= abs_tol`` (in the units of the areas). With
    ``abs_tol`` 0 the errors are returned unchanged.
    """
    if abs_tol <= 0:
        return log_errors
    return np.where(np.abs(current_areas - target_areas) <= abs_tol, 0.0, log_errors)


def count_unresolved(
    log_errors: np.ndarray, current_areas: np.ndarray, target_areas: np.ndarray, abs_tol: float, log2_max_tol: float
) -> int:
    """Number of regions within the absolute area tolerance whose relative error is not below the tolerance."""
    if abs_tol <= 0:
        return 0
    excused = np.abs(current_areas - target_areas) <= abs_tol
    return int(np.count_nonzero(excused & (np.abs(log_errors) >= log2_max_tol)))


def lagging_error(log_errors: np.ndarray, log2_max_tol: float, log2_mean_tol: float) -> float:
    """Total log2 error above the tolerances, the measure of how far a run is from converging.

    The sum over the regions of the absolute log2 error in excess of ``log2_max_tol``, plus, when the mean error
    exceeds ``log2_mean_tol``, the excess of the mean times the number of regions. It is 0 when the convergence test
    passes, is smooth in the errors (a region crossing the tolerance changes it by a small amount), and does not depend
    on one region the way the max does.
    """
    errors = np.abs(log_errors)
    mean_excess = max(0.0, float(errors.mean()) - log2_mean_tol)
    return float(np.maximum(errors - log2_max_tol, 0.0).sum() + len(errors) * mean_excess)
