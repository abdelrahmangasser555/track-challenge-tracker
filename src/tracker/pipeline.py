from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import cv2
import numpy as np

from .association import DataAssociator
from .config import TrackerConfig
from .detector import MotionDetector
from .manager import Track, TrackManager, color_for_id
from .representation import HistogramRepresenter


@dataclass
class FrameResult:
    frame_index: int
    elapsed_sec: float
    processing_fps: float
    objects_in_view: int
    unique_objects: int
    frame_coverage_pct: float
    id_switches: int
    annotated_frame: np.ndarray
    steps: Dict[str, np.ndarray]
    tracks: List[Track] = field(default_factory=list)
    detections_count: int = 0


class TrackerPipeline:
    def __init__(self, config: Optional[TrackerConfig] = None) -> None:
        self.config = config or TrackerConfig()
        self.detector = MotionDetector(self.config)
        self.representer = HistogramRepresenter(self.config)
        self.associator = DataAssociator(self.config)
        self.manager = TrackManager(self.config)
        self._frame_index = 0
        self._start_time: Optional[float] = None
        self._last_process_time: Optional[float] = None
        self._ema_fps: float = 0.0

    def reset(self) -> None:
        self.detector.reset()
        self.manager.reset()
        self._frame_index = 0
        self._start_time = None
        self._last_process_time = None
        self._ema_fps = 0.0

    def update_config(self, config: TrackerConfig) -> None:
        self.config = config
        self.detector.config = config
        self.representer.config = config
        self.associator.config = config
        self.manager.config = config

    def _annotate(self, frame: np.ndarray, tracks: List[Track]) -> np.ndarray:
        out = frame.copy()
        for tr in tracks:
            if tr.state != "confirmed":
                continue
            x, y, w, h = tr.bbox
            color = color_for_id(tr.track_id)
            cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
            label = f"ID {tr.track_id}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(out, (x, y - th - 6), (x + tw + 4, y), color, -1)
            cv2.putText(
                out,
                label,
                (x + 2, y - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                1,
                cv2.LINE_AA,
            )
        return out

    def _mask_to_bgr(self, mask: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

    def process_frame(self, frame_bgr: np.ndarray) -> FrameResult:
        if self._start_time is None:
            self._start_time = time.perf_counter()
        t0 = time.perf_counter()

        det_out = self.detector.process(frame_bgr)
        detections = det_out.detections

        det_hists = []
        for det in detections:
            h = self.representer.compute(frame_bgr, det.bbox, det.mask)
            det_hists.append(h)

        self.manager.begin_frame(len(detections) > 0)

        track_list = self.manager.active_tracks
        track_hists = [t.histogram for t in track_list]

        assoc = self.associator.associate(track_list, detections, track_hists, det_hists)
        self.manager.update(
            assoc.matches,
            assoc.unmatched_tracks,
            assoc.unmatched_detections,
            detections,
            det_hists,
        )

        confirmed = self.manager.confirmed_tracks

        dt = time.perf_counter() - t0
        if dt > 1e-9:
            inst_fps = 1.0 / dt
            self._ema_fps = inst_fps if self._ema_fps == 0 else 0.8 * self._ema_fps + 0.2 * inst_fps

        elapsed = time.perf_counter() - (self._start_time or t0)
        annotated = self._annotate(frame_bgr, confirmed)

        steps = {
            "1_raw": det_out.raw,
            "2_smoothed": det_out.smoothed,
            "3_fg_mask": self._mask_to_bgr(det_out.fg_mask),
            "4_clean_mask": self._mask_to_bgr(det_out.clean_mask),
            "5_tracked": annotated,
        }

        result = FrameResult(
            frame_index=self._frame_index,
            elapsed_sec=elapsed,
            processing_fps=self._ema_fps,
            objects_in_view=len(confirmed),
            unique_objects=self.manager.state.unique_objects,
            frame_coverage_pct=self.manager.frame_coverage_pct(),
            id_switches=self.manager.state.id_switches,
            annotated_frame=annotated,
            steps=steps,
            tracks=list(confirmed),
            detections_count=len(detections),
        )
        self._frame_index += 1
        self._last_process_time = time.perf_counter()
        return result