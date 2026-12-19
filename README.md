# Track Challenge — Classical Multi-Object Tracker

Multi-object tracking on live webcam and recorded scenario clips using **pure classical computer vision** (OpenCV, NumPy, SciPy) — no pretrained detectors, no neural networks, no deep learning.

## Clone & Quick Start

```bash
git clone https://github.com/abdelrahmangasser555/track-challenge-tracker.git
cd track-challenge-tracker
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Overview
- **Pipeline:** Background subtraction + morphology + connected components → HSV color histograms → centroid + histogram association (Greedy & Hungarian) → track lifecycle + constant-velocity prediction.
- **Dashboard:** Interactive Streamlit dashboard (default 10 FPS, configurable) showing all 6 live readouts plus intermediate pipeline stages.
- **Evaluation & Ablations:** Reproducible evaluation harness across Scenarios 01–06, parameter sweeps, step-order ablations, and `report.md`.
