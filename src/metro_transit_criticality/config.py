"""Project configuration defaults.

These defaults mirror the values used in the original notebooks.
"""

from __future__ import annotations

from dataclasses import dataclass

@dataclass
class Cfg:
    out_html: str = "figure_edge_skeleton_unified.html"
    tiles: str = "CartoDB positron"

    edge_cum_freq_share: float = 0.85
    min_undir_freq: int = 10
    max_freq_edges: int = 8000

    min_plot_component_size: int = 25

    min_component_mass: int = 0 # <-- set to 0 to disable mass filtering

    add_time_connectors: bool = True

    # styling
    edge_opacity: float = 0.55
    connector_opacity: float = 0.30
    connector_dash: str = "6,10"
    connector_weight_mult: float = 1.25
    connector_min_weight: float = 1.2

    # shapes (optional)
    draw_along_shapes: bool = True
    fallback_to_straight: bool = True
    anchor_to_stops: bool = True
    topk_nearest: int = 10
    max_seg_points: int = 180
    dist_pad: float = 5.0

    # shape segment sanity checks (meters, using shape_dist_traveled scale)
    max_len_mult: float = 8.0
    max_len_add: float = 250.0
    min_len_mult: float = 0.15

    # optional: downsample shape points when caching (1 = keep all)
    shape_point_stride: int = 1
    weekday_only: bool = True
    verbose_shapes: bool = True
