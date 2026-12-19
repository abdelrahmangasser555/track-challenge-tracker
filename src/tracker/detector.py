from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

from .config import TrackerConfig

BBox = Tuple[int, int, int, int]
Centroid = Tuple[float, float]


@dataclass
class Detection:
    bbox: BBox
    centroid: Centroid
    mask: np.ndarray
    area: int


@dataclass
class DetectorOutput:
    detections: List[Detection]
    raw: np.ndarray
    smoothed: np.ndarray
    fg_mask: np.ndarray
    clean_mask: np.ndarray


class MotionDetector:
    def __init__(self, config: TrackerConfig) -> None:
        self.config = config
        self._bg_model: np.ndarray | None = None
        self._prev_gray: np.ndarray | None = None
        self._mog2 = cv2.createBackgroundSubtractorMOG2(
            history=200,
            varThreshold=config.mog2_var_threshold,
            detectShadows=config.mog2_detect_shadows,
        )

    def reset(self) -> None:
        self._bg_model = None
        self._prev_gray = None
        self._mog2 = cv2.createBackgroundSubtractorMOG2(
            history=200,
            varThreshold=self.config.mog2_var_threshold,
            detectShadows=self.config.mog2_detect_shadows,
        )

    def _smooth(self, frame: np.ndarray) -> np.ndarray:
        sm = self.config.smooth_method
        if sm == "none":
            return frame
        k = self.config.gaussian_kernel if sm == "gaussian" else self.config.median_kernel
        k = max(3, k | 1)
        if sm == "gaussian":
            return cv2.GaussianBlur(frame, (k, k), 0)
        return cv2.medianBlur(frame, k)

    def _foreground_mask(self, frame_bgr: np.ndarray, gray: np.ndarray) -> np.ndarray:
        cfg = self.config
        if cfg.bg_method == "mog2":
            fg = self._mog2.apply(frame_bgr)
            _, fg = cv2.threshold(fg, cfg.fg_threshold, 255, cv2.THRESH_BINARY)
            return fg
        if cfg.bg_method == "frame_diff":
            if self._prev_gray is None:
                self._prev_gray = gray.copy()
                return np.zeros_like(gray)
            diff = cv2.absdiff(gray, self._prev_gray)
            self._prev_gray = gray.copy()
            _, fg = cv2.threshold(diff, cfg.frame_diff_threshold, 255, cv2.THRESH_BINARY)
            return fg
        # running_avg
        if self._bg_model is None:
            self._bg_model = gray.astype(np.float32)
            return np.zeros_like(gray)
        cv2.accumulateWeighted(gray, self._bg_model, cfg.bg_learning_rate)
        diff = cv2.absdiff(gray, cv2.convertScaleAbs(self._bg_model))
        _, fg = cv2.threshold(diff, cfg.fg_threshold, 255, cv2.THRESH_BINARY)
        return fg

    def process(self, frame_bgr: np.ndarray) -> DetectorOutput:
        raw = frame_bgr.copy()
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        if self.config.smooth_order == "before_bg":
            smoothed_bgr = self._smooth(frame_bgr)
            gray_work = cv2.cvtColor(smoothed_bgr, cv2.COLOR_BGR2GRAY)
        else:
            smoothed_bgr = frame_bgr
            gray_work = gray

        fg_mask = self._foreground_mask(smoothed_bgr if self.config.bg_method == "mog2" else frame_bgr, gray_work)

        if self.config.smooth_order == "after_bg":
            smoothed_bgr = self._smooth(frame_bgr)
            # Recompute fg on smoothed grayscale for stability when smoothing after bg
            gray_s = cv2.cvtColor(smoothed_bgr, cv2.COLOR_BGR2GRAY)
            fg_mask = self._foreground_mask(smoothed_bgr if self.config.bg_method == "mog2" else frame_bgr, gray_s)

        if self.config.smooth_method != "none" and self.config.smooth_order == "before_bg":
            smoothed_vis = smoothed_bgr
        elif self.config.smooth_method != "none":
            smoothed_vis = smoothed_bgr
        else:
            smoothed_vis = frame_bgr

        ko = max(3, self.config.morph_open_kernel | 1)
        kc = max(3, self.config.morph_close_kernel | 1)
        kernel_o = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ko, ko))
        kernel_c = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc))
        clean = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel_o)
        clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel_c)

        detections: List[Detection] = []
        n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(clean, connectivity=8)
        for i in range(1, n_labels):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < self.config.min_blob_area:
                continue
            x, y, w, h = (
                int(stats[i, cv2.CC_STAT_LEFT]),
                int(stats[i, cv2.CC_STAT_TOP]),
                int(stats[i, cv2.CC_STAT_WIDTH]),
                int(stats[i, cv2.CC_STAT_HEIGHT]),
            )
            cx, cy = float(centroids[i, 0]), float(centroids[i, 1])
            blob_mask = (labels == i).astype(np.uint8) * 255
            detections.append(
                Detection(bbox=(x, y, w, h), centroid=(cx, cy), mask=blob_mask, area=area)
            )

        return DetectorOutput(
            detections=detections,
            raw=raw,
            smoothed=smoothed_vis,
            fg_mask=fg_mask,
            clean_mask=clean,
        )