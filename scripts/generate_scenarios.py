#!/usr/bin/env python3
"""Generate six synthetic scenario clips and sparse ground-truth annotations."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_VID = ROOT / "data" / "scenarios"
OUT_ANN = ROOT / "data" / "annotations"

W, H = 640, 360
FPS = 10
N_FRAMES = 200
ANNOT_EVERY = 10


@dataclass
class SimObject:
    obj_id: int
    color_bgr: Tuple[int, int, int]
    radius: int = 28

    def bbox_at(self, cx: float, cy: float) -> Tuple[int, int, int, int]:
        r = self.radius
        return (int(cx - r), int(cy - r), 2 * r, 2 * r)

    def draw(self, frame: np.ndarray, cx: float, cy: float, blur: int = 0) -> None:
        cv2.circle(frame, (int(cx), int(cy)), self.radius, self.color_bgr, -1, lineType=cv2.LINE_AA)
        if blur > 0:
            k = blur | 1
            x0 = max(0, int(cx) - self.radius - k)
            y0 = max(0, int(cy) - self.radius - k)
            x1 = min(W, int(cx) + self.radius + k)
            y1 = min(H, int(cy) + self.radius + k)
            if y1 > y0 and x1 > x0:
                patch = frame[y0:y1, x0:x1]
                frame[y0:y1, x0:x1] = cv2.GaussianBlur(patch, (k, k), 0)


def static_background(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    bg = np.zeros((H, W, 3), dtype=np.uint8)
    for _ in range(40):
        c = tuple(int(x) for x in rng.integers(30, 90, size=3))
        x, y = rng.integers(0, W), rng.integers(0, H)
        cv2.circle(bg, (int(x), int(y)), int(rng.integers(20, 80)), c, -1)
    bg = cv2.GaussianBlur(bg, (21, 21), 0)
    return bg


def write_video(name: str, frames: List[np.ndarray]) -> Path:
    OUT_VID.mkdir(parents=True, exist_ok=True)
    path = OUT_VID / f"{name}.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, FPS, (W, H))
    for f in frames:
        writer.write(f)
    writer.release()
  # Re-encode smaller if needed — mp4v at low res is usually fine
    return path


def save_annotations(name: str, gt_frames: Dict[int, List[dict]]) -> Path:
    OUT_ANN.mkdir(parents=True, exist_ok=True)
    sparse = {str(k): v for k, v in gt_frames.items() if k % ANNOT_EVERY == 0}
    payload = {
        "scenario": name,
        "fps": FPS,
        "width": W,
        "height": H,
        "annot_every": ANNOT_EVERY,
        "frames": sparse,
    }
    path = OUT_ANN / f"{name}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return path


def simulate(
    name: str,
    step_fn: Callable[[int, np.ndarray, List[SimObject], Dict[int, Tuple[float, float]]], None],
    objects: List[SimObject],
) -> None:
    bg = static_background(hash(name) % 10000)
    positions: Dict[int, Tuple[float, float]] = {}
    frames: List[np.ndarray] = []
    gt_all: Dict[int, List[dict]] = {}

    for t in range(N_FRAMES):
        frame = bg.copy()
        step_fn(t, frame, objects, positions)
        ann = []
        for obj in objects:
            if obj.obj_id not in positions:
                continue
            cx, cy = positions[obj.obj_id]
            obj.draw(frame, cx, cy, blur=getattr(obj, "motion_blur", 0))
            x, y, bw, bh = obj.bbox_at(cx, cy)
            ann.append({"id": obj.obj_id, "bbox": [x, y, bw, bh]})
        frames.append(frame)
        gt_all[t] = ann

    vpath = write_video(name, frames)
    apath = save_annotations(name, gt_all)
    size_kb = vpath.stat().st_size / 1024
    print(f"Wrote {vpath} ({size_kb:.1f} KB) and {apath}")


def scenario_01() -> None:
    objs = [
        SimObject(1, (40, 80, 220)),
        SimObject(2, (50, 200, 50)),
    ]

    def step(t, frame, objects, pos):
        if t == 0:
            pos[1] = (120.0, H / 2)
            pos[2] = (W - 120.0, H / 2)
        pos[1] = (120 + t * 1.2, H / 2 + 10 * math.sin(t / 15))
        pos[2] = (W - 120 - t * 1.1, H / 2 - 8 * math.cos(t / 18))

    simulate("scenario_01", step, objs)


def scenario_02() -> None:
    objs = [
        SimObject(1, (42, 82, 218)),
        SimObject(2, (44, 84, 216)),
        SimObject(3, (46, 86, 214)),
    ]

    def step(t, frame, objects, pos):
        if t == 0:
            for i, o in enumerate(objs):
                pos[o.obj_id] = (150 + i * 130, 100 + i * 30)
        for i, o in enumerate(objs):
            cx, cy = pos[o.obj_id]
            pos[o.obj_id] = (cx + 0.9 + 0.1 * i, cy + 0.5 * math.sin(t / 12 + i))

    simulate("scenario_02", step, objs)


def scenario_03() -> None:
    objs = [
        SimObject(1, (30, 120, 255)),
        SimObject(2, (255, 120, 30)),
    ]

    def step(t, frame, objects, pos):
        if t == 0:
            pos[1] = (80.0, 80.0)
            pos[2] = (W - 80.0, H - 80.0)
        pos[1] = (80 + t * 1.5, 80 + t * 1.5)
        pos[2] = (W - 80 - t * 1.5, H - 80 - t * 1.5)

    simulate("scenario_03", step, objs)


def scenario_04() -> None:
    objs = [
        SimObject(1, (200, 100, 255)),
        SimObject(2, (100, 255, 100)),
    ]
    brightness = 1.0

    def step(t, frame, objects, pos):
        nonlocal brightness
        if t == 0:
            pos[1] = (160.0, H / 2)
            pos[2] = (W - 160.0, H / 2)
        if 80 <= t <= 140:
            brightness = 0.35
        else:
            brightness = 1.0
        frame[:] = np.clip(frame.astype(np.float32) * brightness, 0, 255).astype(np.uint8)
        pos[1] = (160 + t * 1.0, H / 2)
        pos[2] = (W - 160 - t * 1.0, H / 2)

    simulate("scenario_04", step, objs)


def scenario_05() -> None:
    objs = [
        SimObject(1, (80, 180, 255)),
        SimObject(2, (255, 180, 80)),
    ]

    def step(t, frame, objects, pos):
        if t == 0:
            pos[1] = (W / 2, H / 2)
        if 1 in pos:
            cx, cy = pos[1]
            pos[1] = (cx + 2.5, cy)
            if cx > W + 40:
                del pos[1]
        if t == 90:
            pos[2] = (-40.0, H / 2)
        if 2 in pos:
            cx, cy = pos[2]
            pos[2] = (cx + 2.2, cy)

    simulate("scenario_05", step, objs)


def scenario_06() -> None:
    o1 = SimObject(1, (60, 60, 255))
    o1.motion_blur = 9  # type: ignore[attr-defined]
    objs = [o1, SimObject(2, (255, 255, 80))]

    def step(t, frame, objects, pos):
        if t == 0:
            pos[1] = (60.0, H / 2)
            pos[2] = (W - 100.0, H - 60.0)
        if 1 in pos:
            pos[1] = (60 + t * 3.8, H / 2 + 40 * math.sin(t / 6))
        pos[2] = (pos[2][0] - 1.0, pos[2][1] + 0.3 * math.sin(t / 8))

    simulate("scenario_06", step, objs)


def main() -> None:
    scenario_01()
    scenario_02()
    scenario_03()
    scenario_04()
    scenario_05()
    scenario_06()
    print("Done generating all scenarios.")


if __name__ == "__main__":
    main()