# CV Prototyping: OpenCV Pipelines and YOLOv8 Benchmarking

[![CI](https://github.com/Quantumcluse/aipdd-cv-prototyping/actions/workflows/ci.yml/badge.svg)](https://github.com/Quantumcluse/aipdd-cv-prototyping/actions/workflows/ci.yml)

Computer vision prototypes and a system design written for the AI Project Design and Development course (AI-316): OpenCV preprocessing, classical image analysis, YOLOv8 object detection, and the architecture of a smart attendance system.

## Highlights

- **YOLOv8 nano vs medium**: 170 ms vs 727 ms per image in a lab run (6 vs 5 objects detected), 4.3× faster for the smaller model. Each was timed once, on its first image, so the figures include warm-up.
- **Six prototype tasks** in one notebook, from preprocessing to region-of-interest alerting.
- **Runnable pipeline** in `src/`: detects objects in a camera stream, video or image and logs an alert when a person enters a zone.
- **Written system architecture** with requirements, data-flow diagrams and module interfaces.

## What's inside

### `notebooks/lab03_cv_prototyping.ipynb`

| Task | Prototype | Technique |
|---|---|---|
| 1 | Automated preprocessing | letterboxing and normalization for model input |
| 2 | Industrial defect detection | HSV color-space thresholding with `cv2.inRange`, shown on the traffic image |
| 3 | Medical image edge detection | median filtering, then Canny edges, shown on the traffic image |
| 4 | Multi-model benchmark | YOLOv8n vs YOLOv8m latency and detection count |
| 5 | Retail inventory monitoring | YOLOv8n object counts on a shelf image |
| 6 | Security intrusion alerting | YOLOv8n detections tested against a region-of-interest box |

Tasks 2 and 3 show the technique only. The notebook has no real defect or medical data to check the results against.

`notebooks/lab01_setup.ipynb` covers environment and project setup.

### `ARCHITECTURE.md`

A requirements and architecture specification for a smart automated attendance system: functional and non-functional requirements (for example, under 200 ms per frame and at least 25 FPS), actors and input/output formats, data-flow diagrams in Mermaid, and module design.

### `src/`

The modules of the architecture, and the two scripts for tasks 7 and 8:

| File | What it does |
|---|---|
| `data_ingestion.py` | Reads frames from a camera, stream, video or image |
| `image_preprocessor.py` | Letterboxes and normalizes frames, and converts boxes back to the original frame |
| `model_inference.py` | Runs a YOLO model and returns the detections |
| `alert_logger.py` | Writes attendance records and alerts to a log file |
| `surveillance_logger.py` | Alerts once when a person enters the zone and once when it is clear again |
| `live_detection.py` | Connects all of them and shows or saves the result |

The attendance system itself is not built: there is no face recognition or database yet.

### `data/`

Sample images: `traffic.jpg` and `shelf.png` are used by the notebook, `medical.jpg` is not used yet.

## Running

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab notebooks/lab03_cv_prototyping.ipynb
```

Watch a camera, or process one image without a window:

```bash
python src/live_detection.py
python src/live_detection.py --source data/traffic.jpg --save out.jpg --no-window
```

Run the tests:

```bash
pip install pytest
python -m pytest
```

Most tests use a fake model and need no download. One runs the real YOLOv8 nano model on `traffic.jpg`.

Ultralytics downloads the `yolov8n.pt` and `yolov8m.pt` weights on first use. Latency depends on hardware; the benchmark figures come from a single lab run.
