"""Voronoi cartogram via Lloyd relaxation / CVT.

Distributes geometry centroids so that each point claims an equal-area
(or proportionally weighted) Voronoi cell within the outer union boundary.

Main entry points
-----------------
create_voronoi_cartogram
    Voronoi cartogram of a GeoDataFrame; returns a :class:`VoronoiCartogram`.
    ``weights`` and ``area_control`` set the cell areas, ``boundary`` and
    ``elasticity`` the outline of the map, ``projection`` the coordinates.

Other classes
-------------
VoronoiCartogram
    Result object with final positions, clipped cells, convergence metrics,
    and ``to_geodataframe()`` / ``plot()`` methods.
VoronoiOptions
    Run-control options (iterations, stopping criteria, history recording,
    springs, anchor, grid of the elastic outline).
TopologyRepair
    Fine-grained control over the periodic topology permutation pipeline.
"""

from typing import NoReturn

from . import animation, visualization
from .api import create_voronoi_cartogram
from .contiguity import make_groups_contiguous
from .history import VoronoiSnapshot
from .options import TopologyRepair, VoronoiOptions
from .result import TopologyAnalysis, TopologyRepairReport, VoronoiCartogram
from .visualization import (
    plot_cartogram,
    plot_comparison,
    plot_convergence,
    plot_displacement,
    plot_topology,
    plot_topology_repair,
)

__all__ = [
    "TopologyAnalysis",
    "TopologyRepair",
    "TopologyRepairReport",
    "VoronoiCartogram",
    "VoronoiOptions",
    "VoronoiSnapshot",
    "animation",
    "create_voronoi_cartogram",
    "make_groups_contiguous",
    "plot_cartogram",
    "plot_comparison",
    "plot_convergence",
    "plot_displacement",
    "plot_topology",
    "plot_topology_repair",
    "visualization",
]

# Names removed in 3.0.0; each maps to what to use in its place.
_REMOVED_NAMES = {
    "RasterBackend": "cells have equal or weighted areas by default",
    "ExactBackend": "use create_voronoi_cartogram(area_control=False)",
    "SphereBackend": "use create_voronoi_cartogram(projection='sphere')",
    "ElasticBoundary": "use create_voronoi_cartogram(elasticity=...)",
    "AdhesiveBoundary": "there is no replacement",
    "RelaxationSchedule": "there is no replacement",
    "BaseField": "there is no replacement",
    "RasterField": "there is no replacement",
    "ExactField": "there is no replacement",
    "geodesic": "land distance (distance_mode='geodesic') has no replacement",
    "geodesic_label_active": "land distance (distance_mode='geodesic') has no replacement",
}


def __getattr__(name: str) -> NoReturn:
    if name in _REMOVED_NAMES:
        raise ImportError(
            f"{name} was removed in carto-flow 3.0.0; {_REMOVED_NAMES[name]}. See the 3.0 migration guide."
        )
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
