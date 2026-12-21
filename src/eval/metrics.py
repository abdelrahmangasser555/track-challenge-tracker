from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

FrameCallback = Optional[Callable[[int, int, "np.ndarray"], None]]

import numpy as np

from src.tracker.config import TrackerConfig
from src.tracker.pipeline import TrackerPipeline

BBox = Tuple[int, int, int, int]


@dataclass
class ScenarioMetrics:
    detection_coverage: float
    id_consistency: float
    track_completeness: float
    tracking_score: float
    id_switches: int = 0
    gt_transitions: int = 0
    per_object_completeness: Dict[int, float] = field(default_factory=dict)


def load_ground_truth(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def iou(box_a: BBox, box_b: BBox) -> float:
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _bbox_from_gt(obj: dict) -> BBox:
    b = obj["bbox"]
    return (int(b[0]), int(b[1]), int(b[2]), int(b[3]))


def match_boxes(
    gt_objs: List[dict], pred_boxes: List[BBox], iou_thresh: float = 0.3
) -> List[Tuple[int, int]]:
    """Greedy match GT to predictions by IoU."""
    pairs = []
    for gi, go in enumerate(gt_objs):
        gb = _bbox_from_gt(go)
        for pi, pb in enumerate(pred_boxes):
            pairs.append((iou(gb, pb), gi, pi))
    pairs.sort(key=lambda x: -x[0])
    used_g, used_p = set(), set()
    matches = []
    for score, gi, pi in pairs:
        if score < iou_thresh:
            break
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        matches.append((gi, pi))
    return matches


def run_pipeline_on_video(
    video_path: Path,
    config: TrackerConfig,
    on_frame: FrameCallback = None,
    preview_stride: int = 2,
) -> Tuple[int, Dict[int, List[Tuple[int, int, BBox]]]]:
    """Returns frame count and per-frame predictions; optional callback for live preview."""
    import cv2

    pipe = TrackerPipeline(config)
    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    frame_idx = 0
    predictions: Dict[int, List[Tuple[int, BBox]]] = {}

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        result = pipe.process_frame(frame)
        preds = [(t.track_id, t.bbox) for t in result.tracks]
        predictions[frame_idx] = preds
        if on_frame and frame_idx % max(1, preview_stride) == 0:
            rgb = cv2.cvtColor(result.annotated_frame, cv2.COLOR_BGR2RGB)
            on_frame(frame_idx, total_frames or frame_idx + 1, rgb)
        frame_idx += 1
    cap.release()
    return frame_idx, predictions


def evaluate_scenario(
    video_path: Path,
    annotation_path: Path,
    config: Optional[TrackerConfig] = None,
    iou_thresh: float = 0.3,
    on_frame: FrameCallback = None,
) -> ScenarioMetrics:
    cfg = config or TrackerConfig()
    gt = load_ground_truth(annotation_path)
    _, predictions = run_pipeline_on_video(video_path, cfg, on_frame=on_frame)

    frame_keys = sorted(int(k) for k in gt["frames"].keys())

  # Detection coverage: fraction of GT boxes (on annotated frames) matched
    total_gt_boxes = 0
    matched_gt_boxes = 0

    # For ID consistency: map gt_id -> pred_id per annotated frame
    gt_to_pred_history: Dict[int, List[Tuple[int, int]]] = {}  # gt_id -> [(frame, pred_id)]
    id_switches = 0
    gt_transitions = 0

    # Track completeness per gt_id
    gt_lifetime: Dict[int, set] = {}
    gt_consistent: Dict[int, int] = {}
    dominant_pred: Dict[int, Dict[int, int]] = {}

    for fk in frame_keys:
        gt_objs = gt["frames"][str(fk)]
        pred_list = predictions.get(fk, [])
        pred_boxes = [p[1] for p in pred_list]
        pred_ids = [p[0] for p in pred_list]
        matches = match_boxes(gt_objs, pred_boxes, iou_thresh)

        for go in gt_objs:
            gid = int(go["id"])
            gt_lifetime.setdefault(gid, set()).add(fk)

        total_gt_boxes += len(gt_objs)
        matched_gt_boxes += len(matches)

        for gi, pi in matches:
            go = gt_objs[gi]
            gid = int(go["id"])
            pid = pred_ids[pi]
            gt_to_pred_history.setdefault(gid, []).append((fk, pid))
            dominant_pred.setdefault(gid, {})
            dominant_pred[gid][pid] = dominant_pred[gid].get(pid, 0) + 1

    detection_coverage = matched_gt_boxes / total_gt_boxes if total_gt_boxes else 0.0

    # ID switches between consecutive annotated frames for same gt_id
    for gid, history in gt_to_pred_history.items():
        history.sort(key=lambda x: x[0])
        for k in range(1, len(history)):
            gt_transitions += 1
            if history[k][1] != history[k - 1][1]:
                id_switches += 1

    id_consistency = 1.0 - (id_switches / gt_transitions) if gt_transitions else 1.0
    id_consistency = float(np.clip(id_consistency, 0.0, 1.0))

    per_object = {}
    for gid, frames_set in gt_lifetime.items():
        life = len(frames_set)
        if life == 0:
            per_object[gid] = 0.0
            continue
        counts = dominant_pred.get(gid, {})
        if not counts:
            per_object[gid] = 0.0
            continue
        best_pid, best_n = max(counts.items(), key=lambda x: x[1])
        per_object[gid] = best_n / life

    track_completeness = float(np.mean(list(per_object.values()))) if per_object else 0.0
    tracking_score = (detection_coverage + id_consistency + track_completeness) / 3.0

    return ScenarioMetrics(
        detection_coverage=detection_coverage,
        id_consistency=id_consistency,
        track_completeness=track_completeness,
        tracking_score=tracking_score,
        id_switches=id_switches,
        gt_transitions=gt_transitions,
        per_object_completeness=per_object,
    )