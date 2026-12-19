from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .config import TrackerConfig
from .detector import Detection

TrackLike = object


def centroid_distance(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def histogram_distance(h1: np.ndarray, h2: np.ndarray, metric: str) -> float:
    if metric == "bhattacharyya":
        return float(cv2_compare_hist(h1, h2, "bhattacharyya"))
    if metric == "correlation":
        return float(1.0 - (cv2_compare_hist(h1, h2, "correlation") + 1.0) / 2.0)
    # intersection: higher is better; map to distance
    inter = cv2_compare_hist(h1, h2, "intersection")
    return float(1.0 - inter)


def cv2_compare_hist(h1: np.ndarray, h2: np.ndarray, metric: str) -> float:
    import cv2

    codes = {
        "bhattacharyya": cv2.HISTCMP_BHATTACHARYYA,
        "correlation": cv2.HISTCMP_CORREL,
        "intersection": cv2.HISTCMP_INTERSECT,
    }
    return float(cv2.compareHist(h1, h2, codes[metric]))


@dataclass
class AssociationResult:
    matches: List[Tuple[int, int]]
    unmatched_tracks: List[int]
    unmatched_detections: List[int]


class DataAssociator:
    def __init__(self, config: TrackerConfig) -> None:
        self.config = config

    def _pair_allowed(
        self,
        track_centroid: Tuple[float, float],
        det_centroid: Tuple[float, float],
        track_hist: Optional[np.ndarray],
        det_hist: Optional[np.ndarray],
    ) -> Tuple[bool, float, float]:
        cd = centroid_distance(track_centroid, det_centroid)
        hd = 0.0
        if self.config.use_histogram and track_hist is not None and det_hist is not None:
            hd = histogram_distance(track_hist, det_hist, self.config.hist_metric)

        gate_c = cd <= self.config.match_distance_threshold
        gate_h = (not self.config.use_histogram) or hd <= self.config.hist_distance_threshold

        if self.config.gate_order == "centroid_first":
            if not gate_c:
                return False, cd, hd
            if self.config.use_histogram and not gate_h:
                return False, cd, hd
        else:
            if self.config.use_histogram and not gate_h:
                return False, cd, hd
            if not gate_c:
                return False, cd, hd
        return True, cd, hd

    def _cost(
        self,
        cd: float,
        hd: float,
        allowed: bool,
    ) -> float:
        if not allowed:
            return self.config.max_cost
        nc = min(cd / max(self.config.match_distance_threshold, 1e-6), 1.0)
        if self.config.use_histogram:
            nh = min(hd / max(self.config.hist_distance_threshold, 1e-6), 1.0)
            return (
                self.config.centroid_weight * nc + self.config.histogram_weight * nh
            )
        return nc

    def associate(
        self,
        tracks: Sequence[TrackLike],
        detections: Sequence[Detection],
        track_hists: Sequence[Optional[np.ndarray]],
        det_hists: Sequence[Optional[np.ndarray]],
    ) -> AssociationResult:
        n_t, n_d = len(tracks), len(detections)
        if n_t == 0:
            return AssociationResult([], [], list(range(n_d)))
        if n_d == 0:
            return AssociationResult([], list(range(n_t)), [])

        cost = np.full((n_t, n_d), self.config.max_cost, dtype=np.float64)
        for i, tr in enumerate(tracks):
            tcx, tcy = tr.centroid  # type: ignore[attr-defined]
            for j, det in enumerate(detections):
                allowed, cd, hd = self._pair_allowed(
                    (tcx, tcy), det.centroid, track_hists[i], det_hists[j]
                )
                cost[i, j] = self._cost(cd, hd, allowed)

        matches: List[Tuple[int, int]] = []
        if self.config.association_method == "greedy":
            used_t, used_d = set(), set()
            pairs = []
            for i in range(n_t):
                for j in range(n_d):
                    if cost[i, j] < self.config.max_cost:
                        pairs.append((cost[i, j], i, j))
            pairs.sort(key=lambda x: x[0])
            for _, i, j in pairs:
                if i in used_t or j in used_d:
                    continue
                used_t.add(i)
                used_d.add(j)
                matches.append((i, j))
            unmatched_tracks = [i for i in range(n_t) if i not in used_t]
            unmatched_detections = [j for j in range(n_d) if j not in used_d]
        else:
            row_ind, col_ind = linear_sum_assignment(cost)
            for i, j in zip(row_ind, col_ind):
                if cost[i, j] < self.config.max_cost:
                    matches.append((int(i), int(j)))
            matched_t = {i for i, _ in matches}
            matched_d = {j for _, j in matches}
            unmatched_tracks = [i for i in range(n_t) if i not in matched_t]
            unmatched_detections = [j for j in range(n_d) if j not in matched_d]

        return AssociationResult(matches, unmatched_tracks, unmatched_detections)