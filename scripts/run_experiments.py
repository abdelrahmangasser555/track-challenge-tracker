#!/usr/bin/env python3
"""Run full evaluation + ablations; write results/experiments.json, plots, and report.md."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.experiment_suite import RESULTS, run_full_experiment_suite


def main() -> None:
    payload = run_full_experiment_suite()
    overall = payload["overall_mean_tracking_score"]
    print(f"Wrote {RESULTS / 'experiments.json'} and report.md")
    print(f"Overall mean tracking score: {overall:.4f}")


if __name__ == "__main__":
    main()