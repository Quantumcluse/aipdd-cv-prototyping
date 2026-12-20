"""Runs the real YOLOv8 nano model. Skipped where ultralytics is not installed."""

from pathlib import Path

import cv2
import pytest

pytest.importorskip("ultralytics")

from image_preprocessor import ImagePreprocessor
from model_inference import ModelInferenceEngine

TRAFFIC = Path(__file__).resolve().parent.parent / "data" / "traffic.jpg"


def test_finds_the_bus_and_people():
    frame = cv2.imread(str(TRAFFIC))
    preprocessor = ImagePreprocessor()
    engine = ModelInferenceEngine("yolov8n.pt")
    engine.load_model()
    detections = engine.infer(preprocessor.preprocess(frame))
    labels = [detection["label"] for detection in detections]
    assert "bus" in labels and "person" in labels

    height, width = frame.shape[:2]
    for detection in detections:
        x1, y1, x2, y2 = preprocessor.to_original(detection["box"], frame.shape)
        assert 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height
