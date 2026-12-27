"""When the relaxation of a flat-map Voronoi cartogram stops."""

import numpy as np

# Iteration limit of ``VoronoiOptions(n_iter=None)``
DEFAULT_MAX_ITERATIONS = 2000
# The points have settled when the largest step of an iteration stays below this
# share of the square root of the mean cell area for SETTLED_ITERATIONS iterations.
SETTLED_STEP = 3e-3
SETTLED_ITERATIONS = 10
# The run has stalled when the median over STALL_WINDOW iterations of the largest
# step has not fallen by STALL_GAIN for STALL_PATIENCE windows in a row.
STALL_WINDOW = 100
STALL_PATIENCE = 3
STALL_GAIN = 0.9


class ConvergenceMonitor:
    """Tells from the largest step of every iteration whether the points still settle."""

    def __init__(self, cell_radius: float) -> None:
        self._limit = SETTLED_STEP * cell_radius
        self._below = 0
        self._window: list[float] = []
        self._best = np.inf
        self._without_gain = 0

    def update(self, largest_step: float) -> str | None:
        """``"settled"``, ``"stalled"`` or ``None`` to go on."""
        self._below = self._below + 1 if largest_step <= self._limit else 0
        if self._below >= SETTLED_ITERATIONS:
            return "settled"
        self._window.append(largest_step)
        if len(self._window) == STALL_WINDOW:
            median = float(np.median(self._window))
            self._window.clear()
            self._without_gain = 0 if median < STALL_GAIN * self._best else self._without_gain + 1
            self._best = min(self._best, median)
            if self._without_gain >= STALL_PATIENCE:
                return "stalled"
        return None
