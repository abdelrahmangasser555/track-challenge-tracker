#!/usr/bin/env python3
"""
Record a 20–30 s webcam clip and optionally export a sparse-annotation template.

Usage:
  python scripts/record_and_label.py --output data/scenarios/my_clip.mp4 --seconds 25
  python scripts/record_and_label.py --init-annotations data/annotations/my_clip.json --frames 200

Labeling: edit the JSON `frames` dict — keys are frame indices (every 10th recommended),
each value is a list of {"id": int, "bbox": [x, y, w, h]}.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2


def record(output: Path, seconds: float, fps: int, camera: int, width: int, height: int) -> None:
    cap = cv2.VideoCapture(camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    output.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output), fourcc, fps, (width, height))
    n_target = int(seconds * fps)
    print(f"Recording {n_target} frames at {fps} FPS → {output}")
    for i in range(n_target):
        ok, frame = cap.read()
        if not ok:
            break
        if frame.shape[1] != width or frame.shape[0] != height:
            frame = cv2.resize(frame, (width, height))
        writer.write(frame)
        if i % fps == 0:
            print(f"  frame {i}/{n_target}")
    writer.release()
    cap.release()
    print("Done.")


def init_annotations(path: Path, name: str, frames: int, every: int, width: int, height: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sparse = {str(i): [] for i in range(0, frames, every)}
    payload = {
        "scenario": name,
        "fps": 10,
        "width": width,
        "height": height,
        "annot_every": every,
        "frames": sparse,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Wrote annotation template {path}")


def main() -> None:
    p = argparse.ArgumentParser(description="Webcam clip recorder + annotation template")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--output", type=Path, help="Output MP4 path")
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--fps", type=int, default=10)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=360)
    p.add_argument("--init-annotations", type=Path, help="Write empty sparse GT JSON")
    p.add_argument("--frames", type=int, default=200)
    p.add_argument("--every", type=int, default=10)
    args = p.parse_args()

    if args.output:
        record(args.output, args.seconds, args.fps, args.camera, args.width, args.height)
    if args.init_annotations:
        name = args.init_annotations.stem
        init_annotations(args.init_annotations, name, args.frames, args.every, args.width, args.height)
    if not args.output and not args.init_annotations:
        p.print_help()


if __name__ == "__main__":
    main()