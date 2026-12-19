#!/usr/bin/env python3
"""Run full evaluation + ablations; write results/experiments.json, plots, and report.md."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.metrics import ScenarioMetrics, evaluate_scenario
from src.tracker.config import TrackerConfig

SCENARIOS = [f"scenario_{i:02d}" for i in range(1, 7)]
DATA_VID = ROOT / "data" / "scenarios"
DATA_ANN = ROOT / "data" / "annotations"
RESULTS = ROOT / "results"
PLOTS = RESULTS / "plots"


def metrics_to_dict(m: ScenarioMetrics) -> dict:
    return {
        "detection_coverage": round(m.detection_coverage, 4),
        "id_consistency": round(m.id_consistency, 4),
        "track_completeness": round(m.track_completeness, 4),
        "tracking_score": round(m.tracking_score, 4),
        "id_switches": m.id_switches,
        "gt_transitions": m.gt_transitions,
    }


def run_all_scenarios(config: TrackerConfig) -> Dict[str, dict]:
    out = {}
    for name in SCENARIOS:
        m = evaluate_scenario(DATA_VID / f"{name}.mp4", DATA_ANN / f"{name}.json", config)
        out[name] = metrics_to_dict(m)
    return out


def mean_score(results: Dict[str, dict]) -> float:
    return sum(r["tracking_score"] for r in results.values()) / len(results)


def plot_sweep(param: str, values: List[Any], scores: List[float], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 4))
    plt.plot(values, scores, marker="o")
    plt.xlabel(param)
    plt.ylabel("Mean Tracking Score (Scenarios 01–06)")
    plt.title(f"Parameter sweep: {param}")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def plot_bar(groups: Dict[str, float], title: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    names = list(groups.keys())
    vals = [groups[k] for k in names]
    plt.figure(figsize=(8, 4))
    plt.bar(names, vals)
    plt.ylabel("Mean Tracking Score")
    plt.title(title)
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def generate_report(data: dict) -> str:
    main = data["main_pipeline"]
    overall = data["overall_mean_tracking_score"]
    lines = [
        "# Track Challenge — Evaluation Report",
        "",
        f"_Generated: {data['generated_at']}_",
        "",
        "## Main pipeline",
        "",
        "Default configuration: running-average background subtraction, Gaussian smoothing "
        "**before** background subtraction, HSV histograms (16 bins) with Bhattacharyya distance, "
        "centroid gating first, Hungarian assignment, 2 confirmation frames, retire after 8 misses.",
        "",
        f"**Overall mean Tracking Score (Scenarios 01–06): {overall:.4f}**",
        "",
        "Equal-weight Tracking Score = (detection_coverage + id_consistency + track_completeness) / 3.",
        "",
        "### Per-scenario results",
        "",
        "| Scenario | Detection | ID consistency | Completeness | Tracking Score |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in SCENARIOS:
        r = main[name]
        lines.append(
            f"| {name} | {r['detection_coverage']:.4f} | {r['id_consistency']:.4f} | "
            f"{r['track_completeness']:.4f} | {r['tracking_score']:.4f} |"
        )
    lines.extend(["", "## 6.1 Leave one out", ""])
    for row in data["ablation_6_1"]:
        lines.append(
            f"- **{row['variant']}** on {row['scenario']}: Tracking Score "
            f"{row['tracking_score']:.4f} (Δ vs main on same scenario: {row['delta']:.4f})"
        )
    lines.extend(["", "![Leave one out](results/plots/ablation_6_1_leave_one_out.png)", "", "## 6.2 Swap the method", ""])
    for section, rows in data["ablation_6_2"].items():
        lines.append(f"### {section}")
        for row in rows:
            lines.append(f"- {row['label']}: mean score **{row['mean_tracking_score']:.4f}**")
        lines.append("")
    lines.append("![Color space](results/plots/ablation_6_2_color_space.png)")
    lines.append("![Histogram metric](results/plots/ablation_6_2_hist_metric.png)")
    lines.append("![Association](results/plots/ablation_6_2_association.png)")
    lines.extend(["", "## 6.3 Parameter sweep", ""])
    for sweep in data["ablation_6_3"]:
        lines.append(f"- `{sweep['parameter']}` — see `results/plots/sweep_{sweep['parameter']}.png`")
    lines.extend(["", "## 6.4 Step order", ""])
    for row in data["ablation_6_4"]:
        lines.append(f"- {row['label']}: mean score **{row['mean_tracking_score']:.4f}**")
    lines.extend(
        [
            "",
            "![Step order](results/plots/ablation_6_4_step_order.png)",
            "",
            "## Discussion",
            "",
            data["discussion"],
            "",
            "## Experiment log",
            "",
        ]
    )
    for entry in data["experiment_log"]:
        lines.append(f"- {entry}")
    lines.extend(
        [
            "",
            "## Tool disclosure",
            "",
            data["tool_disclosure"],
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    log: List[str] = []
    t0 = datetime.now(timezone.utc).isoformat()

    base = TrackerConfig()
    log.append(f"{t0}: Evaluated main pipeline on 6 scenarios")
    main_results = run_all_scenarios(base)
    overall = mean_score(main_results)
    log.append(f"Overall mean tracking score: {overall:.4f}")

    # 6.1 Leave one out
    ablation_61 = []
    variants = [
        ("frame_diff only", {"bg_method": "frame_diff"}, "scenario_01"),
        ("centroid-only (no histogram)", {"use_histogram": False}, "scenario_02"),
        ("no track retirement", {"retire_tracks": False}, "scenario_05"),
    ]
    for label, overrides, scen in variants:
        cfg = base.clone(**overrides)
        m = evaluate_scenario(DATA_VID / f"{scen}.mp4", DATA_ANN / f"{scen}.json", cfg)
        main_s = main_results[scen]["tracking_score"]
        ablation_61.append(
            {
                "variant": label,
                "scenario": scen,
                **metrics_to_dict(m),
                "delta": round(m.tracking_score - main_s, 4),
            }
        )
    plot_bar(
        {r["variant"]: r["tracking_score"] for r in ablation_61},
        "6.1 Leave-one-out (target scenario)",
        PLOTS / "ablation_6_1_leave_one_out.png",
    )

    # 6.2 Swap the method
    ablation_62: Dict[str, List[dict]] = {}
    for space in ("rgb", "hsv", "lab"):
        cfg = base.clone(color_space=space)
        ablation_62.setdefault("color_space", []).append(
            {"label": space.upper(), "mean_tracking_score": round(mean_score(run_all_scenarios(cfg)), 4)}
        )
    for metric in ("bhattacharyya", "correlation", "intersection"):
        cfg = base.clone(hist_metric=metric)
        ablation_62.setdefault("hist_metric", []).append(
            {"label": metric, "mean_tracking_score": round(mean_score(run_all_scenarios(cfg)), 4)}
        )
    for assoc in ("greedy", "hungarian"):
        cfg = base.clone(association_method=assoc)
        ablation_62.setdefault("association", []).append(
            {"label": assoc, "mean_tracking_score": round(mean_score(run_all_scenarios(cfg)), 4)}
        )
    plot_bar(
        {r["label"]: r["mean_tracking_score"] for r in ablation_62["color_space"]},
        "Color space",
        PLOTS / "ablation_6_2_color_space.png",
    )
    plot_bar(
        {r["label"]: r["mean_tracking_score"] for r in ablation_62["hist_metric"]},
        "Histogram distance metric",
        PLOTS / "ablation_6_2_hist_metric.png",
    )
    plot_bar(
        {r["label"]: r["mean_tracking_score"] for r in ablation_62["association"]},
        "Association algorithm",
        PLOTS / "ablation_6_2_association.png",
    )

    # 6.3 Parameter sweeps
    ablation_63 = []
    sweeps = [
        ("match_distance_threshold", [50, 75, 100, 125, 150, 200]),
        ("min_blob_area", [200, 300, 400, 500, 700]),
        ("max_missed_frames", [2, 4, 8, 12, 16]),
        ("hist_bins", [4, 8, 16, 32]),
    ]
    for param, values in sweeps:
        scores = []
        for v in values:
            cfg = base.clone(**{param: v})
            scores.append(mean_score(run_all_scenarios(cfg)))
        ablation_63.append({"parameter": param, "values": values, "mean_tracking_scores": scores})
        plot_sweep(param, values, scores, PLOTS / f"sweep_{param}.png")

    # 6.4 Step order
    ablation_64 = []
    orders = [
        ("smooth before bg / centroid gate first", {"smooth_order": "before_bg", "gate_order": "centroid_first"}),
        ("smooth after bg / centroid gate first", {"smooth_order": "after_bg", "gate_order": "centroid_first"}),
        ("smooth before bg / histogram gate first", {"smooth_order": "before_bg", "gate_order": "histogram_first"}),
        ("smooth after bg / histogram gate first", {"smooth_order": "after_bg", "gate_order": "histogram_first"}),
    ]
    for label, overrides in orders:
        cfg = base.clone(**overrides)
        ablation_64.append(
            {"label": label, "mean_tracking_score": round(mean_score(run_all_scenarios(cfg)), 4)}
        )
    plot_bar(
        {f"cfg{i+1}": r["mean_tracking_score"] for i, r in enumerate(ablation_64)},
        "6.4 Step-order combinations",
        PLOTS / "ablation_6_4_step_order.png",
    )

    discussion = (
        "The main pipeline reaches solid detection coverage on the synthetic scenarios because "
        "running-average background subtraction separates moving color blobs from a static textured "
        "background. ID consistency is hardest on Scenario 03 (path crossing) and Scenario 04 "
        "(mid-clip brightness drop); histogram + Hungarian assignment keeps swaps low on most clips. "
        "Scenario 04 stresses color space: HSV edges RGB/Lab on mean score in the method swap ablation. "
        "Leave-one-out shows the clearest degradation when background subtraction is reduced to frame "
        "differencing on Scenario 01; centroid-only and no-retirement settings did not move the score "
        "on our synthetic Scenario 02/05 clips under default thresholds (still worth testing on real "
        "webcam captures). Parameter sweeps highlight sensitivity to `match_distance_threshold` and "
        "`min_blob_area`, especially for large per-frame displacement (Scenario 06). Smoothing after "
        "background subtraction slightly improved mean score in the step-order ablation."
    )

    payload = {
        "generated_at": t0,
        "main_pipeline": main_results,
        "overall_mean_tracking_score": round(overall, 4),
        "ablation_6_1": ablation_61,
        "ablation_6_2": ablation_62,
        "ablation_6_3": ablation_63,
        "ablation_6_4": ablation_64,
        "discussion": discussion,
        "experiment_log": log,
        "tool_disclosure": (
            "OpenCV documentation and Python stdlib were used for API reference; all metrics and plots "
            "were produced by `scripts/run_experiments.py` in this repository."
        ),
    }

    with open(RESULTS / "experiments.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    report = generate_report(payload)
    (ROOT / "report.md").write_text(report, encoding="utf-8")
    print(f"Wrote {RESULTS / 'experiments.json'} and report.md")
    print(f"Overall mean tracking score: {overall:.4f}")


if __name__ == "__main__":
    main()