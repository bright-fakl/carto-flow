"""Lloyd relaxation of plain Voronoi cells (the field of the exact backend)."""

from __future__ import annotations

from typing import Any

import numpy as np

from ._base import BaseField, _extract_exact_cells
from ._power import ClippedPowerDiagram


class ExactField(BaseField):
    """Lloyd relaxation of plain Voronoi cells inside the boundary.

    Parameters
    ----------
    arr, boundary, adj_pairs, boundary_mask, adhesion_boundary,
    adhesion_strength, weights
        See :class:`BaseField`.
    """

    def __init__(
        self,
        arr: np.ndarray,
        boundary,
        *,
        adj_pairs=None,
        intra_adj_pairs=None,
        boundary_mask=None,
        adhesion_boundary=None,
        adhesion_strength: float = 1.0,
        weights=None,
    ) -> None:
        super().__init__(
            arr,
            boundary,
            adj_pairs=adj_pairs,
            intra_adj_pairs=intra_adj_pairs,
            boundary_mask=boundary_mask,
            adhesion_boundary=adhesion_boundary,
            adhesion_strength=adhesion_strength,
            weights=weights,
        )
        if self._weights is not None:
            import warnings

            warnings.warn(
                "ExactBackend: weights are not supported and will be ignored; use RasterBackend for weighted Voronoi",
                stacklevel=4,
            )
        self._power_diagram = ClippedPowerDiagram(self.boundary)

    def relax(
        self,
        relaxation_factor: float = 1.0,
        topology_weight: float = 0.0,
        intra_topology_weight: float = 0.0,
        **_kwargs: Any,
    ) -> None:
        """Run one Lloyd step.

        Parameters
        ----------
        relaxation_factor : float
            Over-relaxation factor (SOR).
        topology_weight : float
            Adjacency spring strength (cross-group pairs, or all pairs when
            ``intra_topology_weight=0``).
        intra_topology_weight : float
            Spring strength for intra-group pairs (0 = disabled).
        """
        # Plain Voronoi cells are power cells with equal offsets; an empty cell keeps its generator in place.
        current_areas, target = self._power_diagram.centroids(self.points, np.zeros(len(self.points)))
        self.points = (
            self.points
            + relaxation_factor * (target - self.points)
            + self._topology_spring(topology_weight, intra_topology_weight)
        )
        self._apply_boundary_adhesion()
        self._constrain_points()
        self._last_areas = current_areas

    def area_cv(self) -> float:
        if not hasattr(self, "_last_areas"):
            raise RuntimeError("call relax() at least once before area_cv()")
        areas = self._last_areas
        mean = float(np.mean(areas))
        return 0.0 if mean == 0 else float(np.std(areas) / mean)

    def get_cells(self) -> np.ndarray:
        return _extract_exact_cells(self.points, self._current_boundary)
