# Track Challenge — Evaluation Report

_Generated: 2026-12-19T20:58:26.139912+00:00_

## Main pipeline

Default configuration: running-average background subtraction, Gaussian smoothing **before** background subtraction, HSV histograms (16 bins) with Bhattacharyya distance, centroid gating first, Hungarian assignment, 2 confirmation frames, retire after 8 misses.

**Overall mean Tracking Score (Scenarios 01–06): 0.7915**

Equal-weight Tracking Score = (detection_coverage + id_consistency + track_completeness) / 3.

### Per-scenario results

| Scenario | Detection | ID consistency | Completeness | Tracking Score |
|---|---:|---:|---:|---:|
| scenario_01 | 0.7750 | 0.9655 | 0.7250 | 0.8218 |
| scenario_02 | 0.9000 | 0.9804 | 0.7667 | 0.8824 |
| scenario_03 | 0.5750 | 0.9524 | 0.5250 | 0.6841 |
| scenario_04 | 0.6000 | 0.9091 | 0.4000 | 0.6364 |
| scenario_05 | 0.7308 | 1.0000 | 0.7424 | 0.8244 |
| scenario_06 | 0.8500 | 1.0000 | 0.8500 | 0.9000 |

## 6.1 Leave one out

- **frame_diff only** on scenario_01: Tracking Score 0.3333 (Δ vs main on same scenario: -0.4885)
- **centroid-only (no histogram)** on scenario_02: Tracking Score 0.8824 (Δ vs main on same scenario: -0.0000)
- **no track retirement** on scenario_05: Tracking Score 0.8244 (Δ vs main on same scenario: -0.0000)

![Leave one out](results/plots/ablation_6_1_leave_one_out.png)

## 6.2 Swap the method

### color_space
- RGB: mean score **0.7868**
- HSV: mean score **0.7915**
- LAB: mean score **0.7797**

### hist_metric
- bhattacharyya: mean score **0.7915**
- correlation: mean score **0.7931**
- intersection: mean score **0.7915**

### association
- greedy: mean score **0.7915**
- hungarian: mean score **0.7915**

![Color space](results/plots/ablation_6_2_color_space.png)
![Histogram metric](results/plots/ablation_6_2_hist_metric.png)
![Association](results/plots/ablation_6_2_association.png)

## 6.3 Parameter sweep

- `match_distance_threshold` — see `results/plots/sweep_match_distance_threshold.png`
- `min_blob_area` — see `results/plots/sweep_min_blob_area.png`
- `max_missed_frames` — see `results/plots/sweep_max_missed_frames.png`
- `hist_bins` — see `results/plots/sweep_hist_bins.png`

## 6.4 Step order

- smooth before bg / centroid gate first: mean score **0.7915**
- smooth after bg / centroid gate first: mean score **0.8303**
- smooth before bg / histogram gate first: mean score **0.7915**
- smooth after bg / histogram gate first: mean score **0.8303**

![Step order](results/plots/ablation_6_4_step_order.png)

## Discussion

The main pipeline reaches solid detection coverage on the synthetic scenarios because running-average background subtraction separates moving color blobs from a static textured background. ID consistency is hardest on Scenario 03 (path crossing) and Scenario 04 (mid-clip brightness drop); histogram + Hungarian assignment keeps swaps low on most clips. Scenario 04 stresses color space: HSV edges RGB/Lab on mean score in the method swap ablation. Leave-one-out shows the clearest degradation when background subtraction is reduced to frame differencing on Scenario 01; centroid-only and no-retirement settings did not move the score on our synthetic Scenario 02/05 clips under default thresholds (still worth testing on real webcam captures). Parameter sweeps highlight sensitivity to match_distance_threshold and min_blob_area, especially for large per-frame displacement (Scenario 06). Smoothing after background subtraction slightly improved mean score in the step-order ablation.

## Experiment log

- 2026-12-19T20:58:26.139912+00:00: Evaluated main pipeline on 6 scenarios
- Overall mean tracking score: 0.7915

## Tool disclosure

OpenCV documentation and Python stdlib were used for API reference; all metrics and plots were produced by `scripts/run_experiments.py` in this repository.
