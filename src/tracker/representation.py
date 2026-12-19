from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from .config import TrackerConfig


def convert_color_space(frame_bgr: np.ndarray, space: str) -> np.ndarray:
    if space == "rgb":
        return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    if space == "lab":
        return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)


class HistogramRepresenter:
    def __init__(self, config: TrackerConfig) -> None:
        self.config = config

    def compute(self, frame_bgr: np.ndarray, bbox: tuple[int, int, int, int], mask: Optional[np.ndarray] = None) -> np.ndarray:
        x, y, w, h = bbox
        h_img, w_img = frame_bgr.shape[:2]
        x2, y2 = min(w_img, x + w), min(h_img, y + h)
        x, y = max(0, x), max(0, y)
        if x2 <= x or y2 <= y:
            bins = self.config.hist_bins
            return np.zeros((bins, bins, bins), dtype=np.float32)

        roi = frame_bgr[y:y2, x:x2]
        converted = convert_color_space(roi, self.config.color_space)
        bins = self.config.hist_bins
        ranges = [0, 256, 0, 256, 0, 256]
        if mask is not None:
            m = mask[y:y2, x:x2]
            hist = cv2.calcHist([converted], [0, 1, 2], m, [bins, bins, bins], ranges)
        else:
            hist = cv2.calcHist([converted], [0, 1, 2], None, [bins, bins, bins], ranges)
        hist = hist.astype(np.float32)
        s = float(hist.sum())
        if s > 1e-9:
            hist /= s
        return hist