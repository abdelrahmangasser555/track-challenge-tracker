"""Streamlit live dashboard for the classical multi-object tracker."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from src.tracker.config import TrackerConfig
from src.tracker.pipeline import TrackerPipeline

ROOT = Path(__file__).resolve().parent
SCENARIOS = sorted((ROOT / "data" / "scenarios").glob("scenario_*.mp4"))


def frame_rgb(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def build_config_from_sidebar():
    cfg = TrackerConfig()
    with st.sidebar:
        st.header("Configuration")
        cfg.target_fps = st.slider("Target FPS", 1, 30, int(cfg.target_fps))
        cfg.bg_method = st.selectbox("Background method", ["running_avg", "mog2", "frame_diff"], index=0)
        cfg.smooth_method = st.selectbox("Smoothing", ["gaussian", "median", "none"], index=0)
        cfg.smooth_order = st.selectbox("Smooth order", ["before_bg", "after_bg"], index=0)
        cfg.color_space = st.selectbox("Color space", ["hsv", "rgb", "lab"], index=0)
        cfg.hist_metric = st.selectbox(
            "Histogram metric", ["bhattacharyya", "correlation", "intersection"], index=0
        )
        cfg.association_method = st.selectbox("Association", ["hungarian", "greedy"], index=0)
        cfg.gate_order = st.selectbox("Gate order", ["centroid_first", "histogram_first"], index=0)
        cfg.min_blob_area = st.slider("Min blob area", 100, 2000, cfg.min_blob_area, 50)
        cfg.match_distance_threshold = st.slider(
            "Match distance (px)", 20.0, 300.0, cfg.match_distance_threshold, 5.0
        )
        cfg.hist_distance_threshold = st.slider(
            "Hist distance thresh", 0.1, 1.0, cfg.hist_distance_threshold, 0.05
        )
        cfg.max_missed_frames = st.slider("Max missed frames", 1, 30, cfg.max_missed_frames)
        cfg.hist_bins = st.slider("Histogram bins", 4, 64, cfg.hist_bins, 4)
        cfg.use_histogram = st.checkbox("Use histogram matching", value=cfg.use_histogram)
        cfg.retire_tracks = st.checkbox("Retire lost tracks", value=cfg.retire_tracks)
        show_steps = st.checkbox("Show pipeline steps", value=True)
    return cfg, show_steps


def main() -> None:
    st.set_page_config(page_title="Track Challenge Tracker", layout="wide")
    st.title("Track Challenge — Classical Multi-Object Tracker")

    cfg, show_steps = build_config_from_sidebar()

    source_options = {p.stem: p for p in SCENARIOS}
    source_options["Live Webcam (0)"] = 0
    labels = list(source_options.keys())
    default_idx = labels.index("scenario_01") if "scenario_01" in labels else 0

    col_src, col_ctl = st.columns([2, 1])
    with col_src:
        selected = st.selectbox("Video source", labels, index=default_idx)
    with col_ctl:
        c1, c2, c3 = st.columns(3)
        start = c1.button("Start", type="primary")
        stop = c2.button("Stop")
        step_one = c3.button("Step 1 frame")

    if "running" not in st.session_state:
        st.session_state.running = False
    if start:
        st.session_state.running = True
    if stop:
        st.session_state.running = False

    if "pipeline" not in st.session_state or st.session_state.get("cfg_sig") != str(cfg):
        st.session_state.pipeline = TrackerPipeline(cfg)
        st.session_state.cfg_sig = str(cfg)
    else:
        st.session_state.pipeline.update_config(cfg)

    pipe: TrackerPipeline = st.session_state.pipeline

    if "cap" not in st.session_state or st.session_state.get("source") != selected:
        if st.session_state.get("cap") is not None:
            st.session_state.cap.release()
        src = source_options[selected]
        if isinstance(src, int):
            cap = cv2.VideoCapture(src)
        else:
            cap = cv2.VideoCapture(str(src))
        st.session_state.cap = cap
        st.session_state.source = selected
        pipe.reset()

    cap = st.session_state.cap
    main_ph = st.empty()
    metrics_ph = st.columns(6)
    step_ph = st.empty()

    frame_interval = 1.0 / max(cfg.target_fps, 1.0)

    def read_frame():
        ok, frame = cap.read()
        if not ok and not isinstance(source_options[selected], int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        return ok, frame

    if step_one and not st.session_state.running:
        ok, frame = read_frame()
        if ok:
            result = pipe.process_frame(frame)
            _render(result, main_ph, metrics_ph, step_ph, show_steps)

    while st.session_state.running:
        ok, frame = read_frame()
        if not ok:
            st.warning("Failed to read frame; stopping.")
            st.session_state.running = False
            break
        t0 = time.perf_counter()
        result = pipe.process_frame(frame)
        _render(result, main_ph, metrics_ph, step_ph, show_steps)
        elapsed = time.perf_counter() - t0
        sleep_t = max(0.0, frame_interval - elapsed)
        time.sleep(sleep_t)


def _render(result, main_ph, metrics_ph, step_ph, show_steps: bool) -> None:
    main_ph.image(frame_rgb(result.annotated_frame), channels="RGB", use_container_width=True)
    readouts = [
        ("Time / frame", f"{result.elapsed_sec:.1f}s / #{result.frame_index}"),
        ("Processing FPS", f"{result.processing_fps:.1f}"),
        ("In view", str(result.objects_in_view)),
        ("Unique objects", str(result.unique_objects)),
        ("Frame coverage", f"{result.frame_coverage_pct:.1f}%"),
        ("ID switches", str(result.id_switches)),
    ]
    for col, (title, val) in zip(metrics_ph, readouts):
        col.metric(title, val)
    if show_steps:
        keys = ["1_raw", "2_smoothed", "3_fg_mask", "4_clean_mask", "5_tracked"]
        cols = step_ph.columns(len(keys))
        titles = ["1. Raw", "2. Smoothed", "3. FG mask", "4. Cleaned", "5. Tracked"]
        for col, key, title in zip(cols, keys, titles):
            col.caption(title)
            col.image(frame_rgb(result.steps[key]), channels="RGB", use_container_width=True)


if __name__ == "__main__":
    main()