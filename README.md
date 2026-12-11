# CV Prototyping: OpenCV Pipelines and YOLOv8 Benchmarking

Computer vision prototypes and a system design written for the AI Project Design and Development course (AI-316): OpenCV preprocessing, classical image analysis, YOLOv8 object detection, and the architecture of a smart attendance system.

## Highlights

- **YOLOv8 nano vs medium**: 170 ms vs 727 ms per image in a lab run (6 vs 5 objects detected), a 4.3× latency gap for the smaller model.
- **Six prototype tasks** in one notebook, from preprocessing to region-of-interest alerting.
- **Written system architecture** with requirements, data-flow diagrams and module interfaces.

## What's inside

### `notebooks/lab03_cv_prototyping.ipynb`

| Task | Prototype | Technique |
|---|---|---|
| 1 | Automated preprocessing | letterboxing and normalization for model input |
| 2 | Industrial defect detection | HSV color-space thresholding with `cv2.inRange` |
| 3 | Medical image edge detection | median filtering, then Canny edges |
| 4 | Multi-model benchmark | YOLOv8n vs YOLOv8m latency and detection count |
| 5 | Retail inventory monitoring | YOLOv8n object counts on a shelf image |
| 6 | Security intrusion alerting | YOLOv8n detections tested against a region-of-interest box |

`notebooks/lab01_setup.ipynb.ipynb` covers environment and project setup.

### `ARCHITECTURE.md`

A requirements and architecture specification for a smart automated attendance system: functional and non-functional requirements (for example, under 200 ms per frame and at least 25 FPS), actors and input/output formats, data-flow diagrams in Mermaid, and module design.

### `src/`

Module interfaces that follow the architecture: `DataIngestion` (video stream input), `ImagePreprocessor` (resize, RGB conversion, normalization), `ModelInferenceEngine` and `AlertLogger`. The preprocessor is implemented; the inference engine and logger are interface stubs for the next stage.

### `data/`

Sample images used by the notebook: `traffic.jpg`, `shelf.png`, `medical.jpg`.

## Running

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab notebooks/lab03_cv_prototyping.ipynb
```

Ultralytics downloads the `yolov8n.pt` and `yolov8m.pt` weights on first use. Latency depends on hardware; the figures above come from a single lab run.
