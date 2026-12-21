# Track Challenge — Evaluation Report

_Generated: 2026-12-21T07:57:41.046199+00:00_

## Main pipeline

Default configuration: running-average background subtraction, Gaussian smoothing **before** background subtraction, HSV histograms (16 bins) with Bhattacharyya distance, centroid gating first, Hungarian assignment, 2 confirmation frames, retire after 8 misses.

**Overall mean Tracking Score (Scenarios 01–06): 0.8046**

Equal-weight Tracking Score = (detection_coverage + id_consistency + track_completeness) / 3.

### Per-scenario results

| Scenario | Detection | ID consistency | Completeness | Tracking Score |
|---|---:|---:|---:|---:|
| scenario_01 | 0.8250 | 0.9677 | 0.7750 | 0.8559 |
| scenario_02 | 0.9500 | 0.9630 | 0.8167 | 0.9099 |
| scenario_03 | 0.7000 | 0.9615 | 0.6250 | 0.7622 |
| scenario_04 | 0.6500 | 0.8750 | 0.4000 | 0.6417 |
| scenario_05 | 0.6538 | 1.0000 | 0.6758 | 0.7765 |
| scenario_06 | 0.8500 | 0.9688 | 0.8250 | 0.8812 |

## 6.1 Leave one out

- **frame_diff only** on scenario_01: Tracking Score 0.3333 (Δ vs main on same scenario: -0.5226)
- **centroid-only (no histogram)** on scenario_02: Tracking Score 0.9099 (Δ vs main on same scenario: -0.0000)
- **no track retirement** on scenario_05: Tracking Score 0.7765 (Δ vs main on same scenario: 0.0000)

![Leave one out](results/plots/ablation_6_1_leave_one_out.png)

## 6.2 Swap the method

### color_space
- RGB: mean score **0.7948**
- HSV: mean score **0.8046**
- LAB: mean score **0.7872**

### hist_metric
- bhattacharyya: mean score **0.8046**
- correlation: mean score **0.8025**
- intersection: mean score **0.8046**

### association
- greedy: mean score **0.8046**
- hungarian: mean score **0.8046**

![Color space](results/plots/ablation_6_2_color_space.png)
![Histogram metric](results/plots/ablation_6_2_hist_metric.png)
![Association](results/plots/ablation_6_2_association.png)

## 6.3 Parameter sweep

- `match_distance_threshold` — see `results/plots/sweep_match_distance_threshold.png`
- `min_blob_area` — see `results/plots/sweep_min_blob_area.png`
- `max_missed_frames` — see `results/plots/sweep_max_missed_frames.png`
- `hist_bins` — see `results/plots/sweep_hist_bins.png`

## 6.4 Step order

- smooth before bg / centroid gate first: mean score **0.8046**
- smooth after bg / centroid gate first: mean score **0.8207**
- smooth before bg / histogram gate first: mean score **0.8046**
- smooth after bg / histogram gate first: mean score **0.8207**

![Step order](results/plots/ablation_6_4_step_order.png)

## Insights (auto)

- **Baseline (default pipeline)** scores **0.8046** on average across all 6 videos.
- **Easiest clip:** `scenario_02` (0.9099). **Hardest:** `scenario_04` (0.6417).

**When a stage is removed or weakened (leave-one-out):**
- *frame_diff only* on `scenario_01` → score 0.3333 (**-0.5226** vs default on that video — worse).
- *centroid-only (no histogram)* on `scenario_02` → score 0.9099 (**-0.0000** vs default on that video — unchanged).
- *no track retirement* on `scenario_05` → score 0.7765 (**+0.0000** vs default on that video — unchanged).

**Method swaps (mean over all 6 videos):**
- *color_space*: RGB=0.7948, HSV=0.8046, LAB=0.7872 → **best: HSV** (0.8046).
- *hist_metric*: bhattacharyya=0.8046, correlation=0.8025, intersection=0.8046 → **best: bhattacharyya** (0.8046).
- *association*: greedy=0.8046, hungarian=0.8046 → **best: greedy** (0.8046).

**Parameter sweeps (best value tested):**
- `match_distance_threshold`: best **50** (score 0.8046).
- `min_blob_area`: best **200** (score 0.8046).
- `max_missed_frames`: best **16** (score 0.8166).
- `hist_bins`: best **16** (score 0.8046).

**Pipeline step order:**
- smooth before bg / centroid gate first: 0.8046
- smooth after bg / centroid gate first: 0.8207 ← **best**
- smooth before bg / histogram gate first: 0.8046
- smooth after bg / histogram gate first: 0.8207

## Discussion

The main pipeline reaches solid detection coverage on the synthetic scenarios because running-average background subtraction separates moving color blobs from a static textured background. ID consistency is hardest on Scenario 03 (path crossing) and Scenario 04 (mid-clip brightness drop); histogram + Hungarian assignment keeps swaps low on most clips. Scenario 04 stresses color space: HSV edges RGB/Lab on mean score in the method swap ablation. Leave-one-out shows the clearest degradation when background subtraction is reduced to frame differencing on Scenario 01; centroid-only and no-retirement settings did not move the score on our synthetic Scenario 02/05 clips under default thresholds (still worth testing on real webcam captures). Parameter sweeps highlight sensitivity to `match_distance_threshold` and `min_blob_area`, especially for large per-frame displacement (Scenario 06). Smoothing after background subtraction slightly improved mean score in the step-order ablation.

## Experiment log

- 2026-12-21T07:57:41.046199+00:00: Evaluated main pipeline on 6 scenarios
- Overall mean tracking score: 0.8046

## Tool disclosure

OpenCV documentation and Python stdlib were used for API reference; all metrics and plots were produced by `src/eval/experiment_suite.py` in this repository.
