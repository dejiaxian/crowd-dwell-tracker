# Crowd Dwell Tracker

A computer-vision pipeline that detects and tracks people in a shopping-center escalator video, reports dwell time and occupancy, and validates tracking quality.

The project fine-tunes a YOLO model on a people-detection dataset, uses Ultralytics ByteTrack for persistent tracking IDs, and analyzes the resulting detections across four fixed regions of interest (ROIs): `approach`, `boarding`, `riding`, and `leaving`.

![Occupancy over time](output/movement_analysis/occupancy_over_time.png)

## Assessment

This repository implements the core assessment stages:

1. **Object detection:** detects people in each video frame.
2. **Multi-object tracking:** assigns persistent IDs with ByteTrack.
3. **Dwell-time analysis:** measures how long each track remains visible and in each zone.

Gender classification is not implemented. It would require identity/face-quality filtering and a separately trained or pretrained gender classifier, and was excluded to prioritize reliable detection and tracking in this first pass.

## Key Results

- Source video: 1920 x 1080, 757 frames, approximately 25.26 seconds at 29.97 FPS.
- Fine-tuned YOLO training data: 3,266 train, 933 validation, and 466 test images.
- YOLO training final metrics:
  - Precision: **0.89624**
  - Recall: **0.82048**
  - mAP50: **0.87455**
  - mAP50-95: **0.62327**
- Tracking output:
  - 60,327 bounding-box records
  - 756 represented frames
  - 862 unique tracking IDs
  - 363 tracks with at least one frame gap
  - 8 single-frame tracks
- Movement analysis:
  - 199 unique IDs in `approach`
  - 218 unique IDs in `boarding`
  - 287 unique IDs in `riding`
  - 213 unique IDs in `leaving`
  - 52 IDs observed in multiple stages
  - 59 unreliable zone records identified

Tracking-ID count is a best-effort count from ByteTrack. Long recordings or brief occlusions may produce ID switches or fragmentation, so this output should be interpreted with the tracking-validation reports.

## Project Structure

```text
crowd-dwell-tracker/
├── best.pt                  # Fine-tuned YOLO person detection weights
├── dataset/
│   ├── data.yaml            # YOLO dataset configuration
│   ├── images/              # train, val, and test images
│   └── labels/              # YOLO-format annotations
├── instructions/
│   ├── 12876-242487530.mp4  # Assessment source video
│   └── TIDE Analytics- Applicant's Assessment.pdf
├── notebooks/
│   ├── 1_person_detection.ipynb
│   ├── 2_data_quality_analysis.ipynb
│   ├── 3_tracking_validation.ipynb
│   └── 4_dwell_counts_analysis.ipynb
├── scripts/
│   ├── extract_frames.py    # Systematic frame sampling
│   ├── main.py              # YOLO training entry point
│   ├── preprocessing.py     # Filter source classes to person
│   └── split.py             # Re-split dataset 70/20/10
├── runs/detect/train/       # Ultralytics training curves and weights
└── output/
    ├── videos/              # Annotated tracking video
    ├── predictions/         # Per-frame bounding-box predictions
    ├── statistics/          # Frame-level and track-level summaries
    ├── tracking/            # Suspicious track exports
    ├── tracking_validation/ # Fragmentation and duplicate-ID checks
    └── movement_analysis/   # ROI data, dwell-time tables, and charts
```

## Architecture

### 1. Dataset Preparation

The source Roboflow dataset originally contained pedestrian-related class variants. `scripts/preprocessing.py` combines the names `Pedestrian`, `Pedestrians`, `Person`, `Persons`, and `People` into one YOLO class named `person`, remaps annotation IDs, and copies only matching images and labels.

`scripts/split.py` combines all pairs and randomly creates reproducible 70/20/10 train/validation/test partitions with seed `42`.

Source dataset:

- [People Detection - Roboflow Universe](https://universe.roboflow.com/leo-ueno/people-detection-o4rdr)

### 2. Detection and Training

The project uses YOLO26n (`yolo26n.pt`) during training and `best.pt` for inference. YOLO26n was selected for a lightweight, real-time-oriented baseline that provides bounding boxes and confidence scores without the complexity of a heavy two-stage detector.

Training runs for up to 100 epochs with patience 15, batch size 16, 640-pixel images, two workers, and automatic CUDA, Apple Metal, or CPU device selection.

### 3. Tracking

The first notebook processes the video with Ultralytics' ByteTrack integration (`persist=True`, `tracker="bytetrack.yaml"`). It exports:

- Annotated MP4 video
- Frame and track summaries
- One row per detected person per frame
- Box coordinates, confidence, track ID, frame number, and elapsed time

By default, detections are limited to the person class and confidence `0.1`.

### 4. Tracking Validation

The quality notebooks identify duplicate frame/ID pairs, missing frame observations, frame gaps, track fragmentation candidates, and tracks requiring visual review. The validation results are designed to expose tracker problems rather than silently treating each ID as a real person.

### 5. Dwell-Time and ROI Analysis

The footpoint of a detected person is calculated as:

```text
x_foot = (x1 + x2) / 2
y_foot = y2
```

That footpoint is checked against the four fixed polygons in `output/movement_analysis/roi_zone_coordinates.json`. A track's observed zone time is measured from its detections, while elapsed span is the frame interval between first and last observation; incomplete boundary visits are marked separately.

## Installation

Python 3.10 or newer is recommended. A CUDA-enabled environment is optional.

```bash
git clone https://github.com/dejiaxian/crowd-dwell-tracker.git
cd crowd-dwell-tracker

python -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

On Windows, activate the environment with:

```powershell
.venv\Scripts\activate
```

Jupyter support is not included in `requirements.txt`. Install it separately if needed:

```bash
pip install jupyter
```

## Usage

Run commands from the repository root.

### Train the detector

```bash
python scripts/main.py
```

Training reads `dataset/data.yaml` and writes training outputs to `runs/detect/train/`. The repository's existing `best.pt` can be used directly for inference.

Before training on another machine, update the absolute `path` in `dataset/data.yaml` or change it to the local dataset directory.

### Filter an external source dataset

```bash
python scripts/preprocessing.py \
  --source "/path/to/People Detection.v2i.yolo26" \
  --output "/path/to/People Detection.v2i.yolo26_filtered"
```

The Windows paths in this script are defaults; both `--source` and `--output` can be supplied explicitly.

### Create a reproducible 70/20/10 split

```bash
python scripts/split.py \
  --source "/path/to/filtered-dataset" \
  --output "/path/to/resplit-dataset" \
  --seed 42
```

### Extract sample frames

```bash
python scripts/extract_frames.py \
  --video instructions/12876-242487530.mp4 \
  --output output/extracted_frames \
  --count 200
```

The frame extraction script removes dark trailing frames, selects evenly spaced visible samples, and writes `frame_manifest.csv`.

### Run the analysis notebooks

Start Jupyter and execute the notebooks in order:

```bash
jupyter notebook
```

1. `1_person_detection.ipynb`
2. `2_data_quality_analysis.ipynb`
3. `3_tracking_validation.ipynb`
4. `4_dwell_counts_analysis.ipynb`

The prediction, statistics, validation, and movement-analysis directories are generated from the notebooks.

## Main Outputs

| Output | Purpose |
| --- | --- |
| `best.pt` | Fine-tuned single-class person detector |
| `output/videos/people_detection.mp4` | Full-video tracking visualization |
| `output/predictions/tracking_predictions.csv` | Bounding boxes and track IDs for every frame |
| `output/statistics/frame_summary.csv` | People count and track count per frame |
| `output/statistics/track_summary.csv` | First/last frame and duration per track |
| `output/tracking/suspicious_tracks.csv` | Tracks with substantial missing-frame gaps |
| `output/tracking_validation/` | Fragmentation, duplicate-ID, and track-quality reports |
| `output/movement_analysis/detections_with_zones.csv` | Detections with assigned movement stages |
| `output/movement_analysis/per_id_zone_dwell.csv` | Per-track dwell time by zone |
| `output/movement_analysis/dwell_time_statistics.csv` | Zone-level dwell summaries |
| `output/movement_analysis/occupancy_by_frame.csv` | Occupancy over time for all zones |

## Verification

- Dataset integrity: each image has one matching YOLO label, and class IDs are remapped consistently.
- Prediction integrity: no duplicate frame/track-ID records or missing values were found in the exported tracking CSV.
- Tracking continuity: 363 of 862 tracks contain gaps; 4479 missing frame observations were identified in the continuity analysis.
- ROI integrity: all 60,327 detections fell inside at least one ROI, with no overlapping ROI matches.
- Visual validation: suspicious gaps and track-fragmentation candidates are exported for frame review.

The 862 tracking IDs do not guarantee 862 distinct people. A person may receive a new ID after disappearance or tracking loss, and multiple bounding boxes can temporarily belong to the same person.

## Source Video

Test video: [Shopping Center Escalators](https://pixabay.com/videos/shopping-center-escalators-modern-12876/)

The raw video and assessment PDF are stored in `instructions/` for this repository but are excluded by the `.gitignore` patterns for submission-style repos.

## Limitations and Future Improvements

- The 862 ByteTrack IDs should not be reported as exact individual counts without re-identification.
- Occlusion, long camera-relative travel, and crowded escalator scenes can cause ID switches or fragmentation.
- The fixed ROIs are tuned to the provided 1920 x 1080 view and must be recalibrated for new camera angles or resolutions.
- `dwell_time_statistics.csv` distinguishes observed duration from elapsed span, but track quality still needs stricter filtering.
- The gender bonus is not implemented.

Recommended next steps:

- Add appearance-based re-identification or a stronger tracker.
- Calibrate the confidence threshold and test on an unseen validation video.
- Normalize and resize ROI coordinates for other resolutions.
- Add a face or upper-body gender classifier only after crop-quality and privacy constraints are evaluated.
- Quantize or export the final detector to ONNX and benchmark latency on CPU and GPU.
- Add automated tests for dataset preprocessing and ROI assignment.