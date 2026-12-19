from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import TrackerConfig
from .detector import Detection


def color_for_id(track_id: int) -> Tuple[int, int, int]:
    """BGR color from a fixed palette."""
    palette = [
        (0, 215, 255),
        (255, 105, 180),
        (50, 205, 50),
        (255, 144, 30),
        (238, 130, 238),
        (0, 165, 255),
        (147, 20, 255),
        (128, 128, 0),
        (0, 128, 255),
        (203, 192, 255),
    ]
    return palette[track_id % len(palette)]


@dataclass
class Track:
    track_id: int
    bbox: Tuple[int, int, int, int]
    centroid: Tuple[float, float]
    histogram: Optional[np.ndarray]
    hits: int = 1
    streak: int = 1
    misses: int = 0
    state: str = "tentative"  # tentative | confirmed
    age: int = 1


@dataclass
class ManagerState:
    tracks: List[Track] = field(default_factory=list)
    next_id: int = 1
    id_switches: int = 0
    unique_objects: int = 0
    frames_with_detection: int = 0
    total_frames: int = 0
    _last_gt_map: Dict[int, int] = field(default_factory=dict)


class TrackManager:
    def __init__(self, config: TrackerConfig) -> None:
        self.config = config
        self.state = ManagerState()

    def reset(self) -> None:
        self.state = ManagerState()

    @property
    def confirmed_tracks(self) -> List[Track]:
        return [t for t in self.state.tracks if t.state == "confirmed"]

    @property
    def active_tracks(self) -> List[Track]:
        if self.config.retire_tracks:
            return [t for t in self.state.tracks if t.misses == 0 or t.state == "confirmed"]
        return list(self.state.tracks)

    def frame_coverage_pct(self) -> float:
        if self.state.total_frames == 0:
            return 0.0
        return 100.0 * self.state.frames_with_detection / self.state.total_frames

    def begin_frame(self, has_detection: bool) -> None:
        self.state.total_frames += 1
        if has_detection:
            self.state.frames_with_detection += 1

    def update(
        self,
        matches: List[Tuple[int, int]],
        unmatched_tracks: List[int],
        unmatched_detections: List[int],
        detections: List[Detection],
        det_histograms: List[Optional[np.ndarray]],
    ) -> None:
        tracks = self.state.tracks

        for ti, di in matches:
            tr = tracks[ti]
            det = detections[di]
            tr.bbox = det.bbox
            tr.centroid = det.centroid
            tr.histogram = det_histograms[di]
            tr.hits += 1
            tr.streak += 1
            tr.misses = 0
            tr.age += 1
            if tr.state == "tentative" and tr.streak >= self.config.confirm_frames:
                tr.state = "confirmed"

        for ti in unmatched_tracks:
            tr = tracks[ti]
            tr.misses += 1
            tr.streak = 0
            tr.age += 1

        for di in unmatched_detections:
            det = detections[di]
            tid = self.state.next_id
            self.state.next_id += 1
            self.state.unique_objects += 1
            tracks.append(
                Track(
                    track_id=tid,
                    bbox=det.bbox,
                    centroid=det.centroid,
                    histogram=det_histograms[di],
                    hits=1,
                    streak=1,
                    misses=0,
                    state="tentative",
                    age=1,
                )
            )

        if self.config.retire_tracks:
            self.state.tracks = [
                t
                for t in tracks
                if not (t.state == "tentative" and t.misses > 0)
                and not (t.misses > self.config.max_missed_frames)
            ]
        else:
            self.state.tracks = tracks

    def register_id_switch_from_mapping(self, det_idx_to_gt_id: Dict[int, int], prev_map: Dict[int, int]) -> None:
        """Optional helper for evaluation — not used in live pipeline."""
        for det_i, gt_id in det_idx_to_gt_id.items():
            if det_i in prev_map and prev_map[det_i] != gt_id:
                self.state.id_switches += 1