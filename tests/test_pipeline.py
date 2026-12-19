from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.eval.metrics import evaluate_scenario, iou, load_ground_truth, match_boxes
from src.tracker.config import TrackerConfig
from src.tracker.detector import MotionDetector
from src.tracker.pipeline import TrackerPipeline

ROOT = Path(__file__).resolve().parents[1]


def test_config_clone():
    cfg = TrackerConfig()
    cfg2 = cfg.clone(target_fps=5, bg_method="mog2")
    assert cfg2.target_fps == 5
    assert cfg2.bg_method == "mog2"
    assert cfg.target_fps == 10


def test_detector_finds_motion_blob():
    cfg = TrackerConfig(min_blob_area=100)
    det = MotionDetector(cfg)
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    for _ in range(5):
        det.process(frame)
    frame2 = frame.copy()
    cv2.rectangle(frame2, (200, 150), (280, 230), (0, 0, 255), -1)
    out = det.process(frame2)
    assert len(out.detections) >= 1


def test_pipeline_on_synthetic_frames():
    pipe = TrackerPipeline(TrackerConfig())
    bg = np.zeros((360, 640, 3), dtype=np.uint8)
    for i in range(30):
        f = bg.copy()
        x = 100 + i * 4
        cv2.circle(f, (x, 180), 25, (40, 180, 40), -1)
        r = pipe.process_frame(f)
        assert r.frame_index == i
    assert r.unique_objects >= 1


def test_iou_and_matching():
    a = (0, 0, 100, 100)
    b = (50, 50, 100, 100)
    assert iou(a, b) > 0.1
    gt = [{"id": 1, "bbox": [0, 0, 100, 100]}]
    matches = match_boxes(gt, [a], 0.3)
    assert len(matches) == 1


@pytest.mark.skipif(
    not (ROOT / "data" / "scenarios" / "scenario_01.mp4").exists(),
    reason="scenarios not generated",
)
def test_evaluate_scenario_01():
    m = evaluate_scenario(
        ROOT / "data" / "scenarios" / "scenario_01.mp4",
        ROOT / "data" / "annotations" / "scenario_01.json",
        TrackerConfig(),
    )
    assert 0 <= m.tracking_score <= 1.0
    assert m.detection_coverage > 0.2


def test_ground_truth_sparse_format():
    ann = ROOT / "data" / "annotations" / "scenario_01.json"
    if not ann.exists():
        pytest.skip("annotations missing")
    gt = load_ground_truth(ann)
    assert "frames" in gt
    assert "0" in gt["frames"]