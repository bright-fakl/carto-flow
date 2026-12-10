"""Layout subpackage: all layout classes and registry."""

from .base import (
    Layout,
    _apply_kwargs_to_options,
    check_group_by_support,
    get_layout,
    group_by_layouts,
    register_layout,
)
from .centroid import CentroidLayout, CentroidLayoutOptions, CentroidMetrics
from .data_prep import LayoutData, compute_symbol_sizes, prepare_layout_data
from .flow import FlowDensityHistory, FlowDensityLayout, FlowDensityLayoutOptions, FlowDensityMetrics
from .layout_result import AlgorithmMetrics, LayoutResult, SimulationHistory, TileLayoutResult, Transform
from .packing import (
    PackingAdvancedOptions,
    PackingHistory,
    PackingLayout,
    PackingLayoutOptions,
    PackingMetrics,
)
from .sphere import SphereLayout, SphereLayoutOptions
from .tiles import TileLayout, TileLayoutOptions, TileMetrics

__all__ = [
    "AlgorithmMetrics",
    "CentroidLayout",
    "CentroidLayoutOptions",
    "CentroidMetrics",
    "FlowDensityHistory",
    "FlowDensityLayout",
    "FlowDensityLayoutOptions",
    "FlowDensityMetrics",
    "Layout",
    "LayoutData",
    "LayoutResult",
    "PackingAdvancedOptions",
    "PackingHistory",
    "PackingLayout",
    "PackingLayoutOptions",
    "PackingMetrics",
    "SimulationHistory",
    "SphereLayout",
    "SphereLayoutOptions",
    "TileLayout",
    "TileLayoutOptions",
    "TileLayoutResult",
    "TileMetrics",
    "Transform",
    "_apply_kwargs_to_options",
    "check_group_by_support",
    "compute_symbol_sizes",
    "get_layout",
    "group_by_layouts",
    "prepare_layout_data",
    "register_layout",
]

register_layout("centroid", CentroidLayout)
register_layout("flow_density", FlowDensityLayout)
register_layout("packing", PackingLayout)
register_layout("tiles", TileLayout)


def __getattr__(name: str):
    from .base import removed_name

    removed_name(name, globals())
