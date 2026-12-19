# Track Challenge — Classical Multi-Object Tracker

Multi-object tracking on live webcam and recorded scenario clips using **pure classical computer vision** (OpenCV, NumPy, SciPy) — no pretrained detectors, no neural networks, no deep learning.

## Clone & setup

```bash
git clone https://github.com/abdelrahmangasser555/track-challenge-tracker.git
cd track-challenge-tracker
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Generate scenario clips (synthetic, reproducible)

Six 20 s clips at 10 FPS (640×360) plus sparse ground truth (every 10th frame):

```bash
python scripts/generate_scenarios.py
```

Outputs:

- `data/scenarios/scenario_01.mp4` … `scenario_06.mp4`
- `data/annotations/scenario_01.json` … `scenario_06.json`

## Live dashboard (Streamlit)

```bash
streamlit run app.py
```

- Choose any scenario clip or **Live Webcam (0)**
- Sidebar: target FPS (default **10**), background method, color space, association, step order, thresholds
- Main view: annotated boxes + IDs, six live readouts, optional pipeline step inspector

## Run evaluation & ablations

```bash
python scripts/run_experiments.py
```

Writes:

- `results/experiments.json`
- `results/plots/*.png`
- `report.md` (tables and scores from the run above — no hand-edited numbers)

## Record your own webcam clips

```bash
# Record ~25 s at 10 FPS
python scripts/record_and_label.py --output data/scenarios/my_clip.mp4 --seconds 25

# Empty sparse annotation template (edit bbox / id fields per frame key)
python scripts/record_and_label.py --init-annotations data/annotations/my_clip.json --frames 250
```

Label format in JSON: `"frames": { "0": [{"id": 1, "bbox": [x, y, w, h]}], "10": [...] }`.

## Tests

```bash
pytest
```

## Pipeline layout

| Module | Role |
|--------|------|
| `src/tracker/detector.py` | Background subtraction, morphology, blob detection |
| `src/tracker/representation.py` | L1-normalized color histograms |
| `src/tracker/association.py` | Centroid + histogram costs, greedy / Hungarian |
| `src/tracker/manager.py` | Track confirm / retire, live statistics |
| `src/tracker/pipeline.py` | End-to-end `TrackerPipeline` |
| `src/eval/metrics.py` | Detection coverage, ID consistency, completeness |

Default tracker settings live in `src/tracker/config.py` (`TrackerConfig`).