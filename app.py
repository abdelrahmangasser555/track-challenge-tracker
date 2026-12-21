"""Streamlit live dashboard for the classical multi-object tracker."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from src.eval.experiment_suite import (
    PLOTS,
    RESULTS,
    ExperimentProgress,
    scenarios_ready,
    run_full_experiment_suite,
)
from src.tracker.config import TrackerConfig
from src.tracker.pipeline import TrackerPipeline

ROOT = Path(__file__).resolve().parent
SCENARIOS = sorted((ROOT / "data" / "scenarios").glob("scenario_*.mp4"))
GENERATE_SCRIPT = ROOT / "scripts" / "generate_scenarios.py"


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

        st.divider()
        st.caption("Evaluation runs on all 6 scenario clips (several minutes).")
        run_exp = st.button("Run experiments", type="secondary", use_container_width=True)
    return cfg, show_steps, run_exp


def main() -> None:
    st.set_page_config(page_title="Track Challenge Tracker", layout="wide")
    st.title("Track Challenge — Classical Multi-Object Tracker")

    cfg, show_steps, run_exp_sidebar = build_config_from_sidebar()

    tab_live, tab_exp = st.tabs(["Live tracker", "Experiments & report"])

    with tab_exp:
        render_experiments_tab(run_exp_sidebar)

    with tab_live:
        render_live_tab(cfg, show_steps)


def render_experiments_tab(run_exp_sidebar: bool) -> None:
    st.subheader("Automated evaluation")
    st.markdown(
        "Runs the **default pipeline** on all six labeled scenario videos, compares scores to "
        "**ground truth**, then runs **ablations**: removing or swapping stages (background method, "
        "histograms, retirement), method swaps (color space, metrics, association), parameter sweeps, "
        "and pipeline step order. Outputs charts plus a written comparison."
    )

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        run_click = st.button("Run experiments", type="primary", use_container_width=True)
    with col_b:
        load_click = st.button("Load last saved results", use_container_width=True)
    with col_c:
        gen_click = st.button("Generate scenario videos", use_container_width=True)

    if run_exp_sidebar:
        run_click = True

    if gen_click:
        with st.spinner("Generating 6 synthetic scenarios…"):
            subprocess.run([sys.executable, str(GENERATE_SCRIPT)], cwd=ROOT, check=True)
        st.success("Scenarios ready in `data/scenarios/`.")

    if not scenarios_ready():
        st.warning(
            "Scenario `.mp4` files or annotations are missing. Click **Generate scenario videos** "
            "or run `python scripts/generate_scenarios.py`, then run experiments."
        )

    if load_click:
        path = RESULTS / "experiments.json"
        if path.is_file():
            with open(path, encoding="utf-8") as f:
                st.session_state.experiment_payload = json.load(f)
            st.success("Loaded from `results/experiments.json`.")
        else:
            st.info("No saved results yet. Run experiments first.")

    st.markdown("### Live run status")
    progress_bar = st.progress(0, text="Idle — click **Run experiments** to start.")
    m1, m2, m3, m4 = st.columns(4)
    phase_slot = m1.empty()
    setting_slot = m2.empty()
    video_slot = m3.empty()
    step_slot = m4.empty()
    frame_slot = st.empty()
    preview_slot = st.empty()
    log_slot = st.empty()

    if run_click:
        if not scenarios_ready():
            st.error("Cannot run until scenario videos exist.")
        else:
            st.session_state.running = False
            finished_logs: list[str] = []

            def on_progress(update: ExperimentProgress) -> None:
                pct = int(update.fraction * 100)
                progress_bar.progress(update.fraction, text=f"{pct}% — {update.message}")
                phase_slot.metric("Phase", update.phase or "—")
                setting_slot.metric("Current settings", update.setting or "—")
                video_slot.metric("Video", update.scenario or "—")
                step_slot.metric("Completion", f"{pct}%")
                if update.frame_total:
                    frame_slot.markdown(
                        f"**Frame** {update.frame_index} / {update.frame_total} · "
                        f"evaluation **{update.eval_index}** / {update.eval_total}"
                    )
                else:
                    frame_slot.caption(update.message)
                if update.preview_rgb is not None:
                    preview_slot.image(
                        update.preview_rgb,
                        channels="RGB",
                        use_container_width=True,
                        caption=f"{update.scenario} — {update.setting}",
                    )
                if update.scenario_score is not None:
                    finished_logs.append(
                        f"{update.scenario} @ {update.setting}: score {update.scenario_score:.4f}"
                    )
                    log_slot.markdown("**Finished runs (latest)**")
                    log_slot.code("\n".join(finished_logs[-10:]), language=None)

            try:
                payload = run_full_experiment_suite(on_progress=on_progress)
                st.session_state.experiment_payload = payload
                progress_bar.progress(1.0, text="100% — All experiments complete.")
                st.success(
                    f"Done. Overall mean tracking score: **{payload['overall_mean_tracking_score']:.4f}**. "
                    "Saved `results/experiments.json`, `results/plots/`, and `report.md`."
                )
            except Exception as exc:
                st.error(f"Experiment run failed: {exc}")

    payload = st.session_state.get("experiment_payload")
    if not payload:
        return

    _display_experiment_results(payload)


def _display_experiment_results(payload: dict) -> None:
    report_path = ROOT / "report.md"
    if report_path.is_file():
        st.download_button(
            "Download report.md",
            data=report_path.read_text(encoding="utf-8"),
            file_name="report.md",
            mime="text/markdown",
        )

    st.metric("Overall mean tracking score (6 videos)", f"{payload['overall_mean_tracking_score']:.4f}")

    st.markdown("### What performed best (summary)")
    st.markdown(payload.get("insights", ""))

    st.markdown("### Per-video scores (default pipeline)")
    rows = []
    for name, r in payload["main_pipeline"].items():
        rows.append(
            {
                "Scenario": name,
                "Detection": r["detection_coverage"],
                "ID consistency": r["id_consistency"],
                "Completeness": r["track_completeness"],
                "Tracking score": r["tracking_score"],
                "ID switches": r["id_switches"],
            }
        )
    st.dataframe(rows, use_container_width=True, hide_index=True)

    st.markdown("### When a stage is removed (leave-one-out)")
    st.caption("Δ = change vs default on the **same** scenario. Negative = worse after removing/changing that part.")
    loo_rows = []
    for row in payload["ablation_6_1"]:
        loo_rows.append(
            {
                "Change": row["variant"],
                "Tested on": row["scenario"],
                "Score": row["tracking_score"],
                "Δ vs default": row["delta"],
            }
        )
    st.dataframe(loo_rows, use_container_width=True, hide_index=True)
    if (PLOTS / "ablation_6_1_leave_one_out.png").is_file():
        st.image(str(PLOTS / "ablation_6_1_leave_one_out.png"), caption="Leave-one-out scores")

    st.markdown("### Method comparisons (mean over all 6 videos)")
    c1, c2, c3 = st.columns(3)
    plot_map = [
        (c1, "color_space", "ablation_6_2_color_space.png", "Color space"),
        (c2, "hist_metric", "ablation_6_2_hist_metric.png", "Histogram metric"),
        (c3, "association", "ablation_6_2_association.png", "Association"),
    ]
    for col, key, fname, title in plot_map:
        with col:
            for row in payload["ablation_6_2"].get(key, []):
                st.caption(f"{title}: **{row['label']}** = {row['mean_tracking_score']:.4f}")
            path = PLOTS / fname
            if path.is_file():
                st.image(str(path), use_container_width=True)

    st.markdown("### Parameter sweeps")
    sweep_cols = st.columns(2)
    for i, sweep in enumerate(payload["ablation_6_3"]):
        with sweep_cols[i % 2]:
            fname = f"sweep_{sweep['parameter']}.png"
            st.caption(f"`{sweep['parameter']}`")
            path = PLOTS / fname
            if path.is_file():
                st.image(str(path), use_container_width=True)

    st.markdown("### Pipeline step order")
    for row in payload["ablation_6_4"]:
        st.write(f"- {row['label']}: **{row['mean_tracking_score']:.4f}**")
    if (PLOTS / "ablation_6_4_step_order.png").is_file():
        st.image(str(PLOTS / "ablation_6_4_step_order.png"), use_container_width=True)

    with st.expander("Full discussion text"):
        st.write(payload.get("discussion", ""))


def render_live_tab(cfg: TrackerConfig, show_steps: bool) -> None:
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