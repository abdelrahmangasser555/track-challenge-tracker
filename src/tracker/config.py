from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Literal


BgMethod = Literal["running_avg", "mog2", "frame_diff"]
SmoothMethod = Literal["gaussian", "median", "none"]
SmoothOrder = Literal["before_bg", "after_bg"]
ColorSpace = Literal["hsv", "rgb", "lab"]
HistMetric = Literal["bhattacharyya", "correlation", "intersection"]
AssociationMethod = Literal["hungarian", "greedy"]
GateOrder = Literal["centroid_first", "histogram_first"]


@dataclass
class TrackerConfig:
    target_fps: float = 10.0

    bg_method: BgMethod = "running_avg"
    bg_learning_rate: float = 0.02
    frame_diff_threshold: int = 25
    mog2_var_threshold: int = 16
    mog2_detect_shadows: bool = False
    fg_threshold: int = 25

    smooth_method: SmoothMethod = "gaussian"
    smooth_order: SmoothOrder = "before_bg"
    gaussian_kernel: int = 5
    median_kernel: int = 5

    min_blob_area: int = 400
    morph_open_kernel: int = 3
    morph_close_kernel: int = 5

    color_space: ColorSpace = "hsv"
    hist_bins: int = 16
    hist_metric: HistMetric = "bhattacharyya"
    use_histogram: bool = True

    association_method: AssociationMethod = "hungarian"
    gate_order: GateOrder = "centroid_first"
    match_distance_threshold: float = 100.0
    hist_distance_threshold: float = 0.65
    max_cost: float = 1e6

    centroid_weight: float = 0.5
    histogram_weight: float = 0.5

    confirm_frames: int = 2
    max_missed_frames: int = 8
    retire_tracks: bool = True

    video_width: int = 640
    video_height: int = 360

    def clone(self, **overrides) -> TrackerConfig:
        data = {f.name: getattr(self, f.name) for f in fields(self)}
        data.update(overrides)
        return TrackerConfig(**data)

    @classmethod
    def from_dict(cls, data: dict) -> TrackerConfig:
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in valid})