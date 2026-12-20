"""Tests of everything around the model. A fake model keeps them fast and offline."""

import cv2
import numpy as np
import pytest

import live_detection
from alert_logger import AlertLogger
from data_ingestion import DataIngestion
from image_preprocessor import PADDING_GRAY, ImagePreprocessor
from model_inference import ModelInferenceEngine
from surveillance_logger import SurveillanceLogger

SHAPE = (100, 200, 3)
PERSON = {"box": [90, 50, 110, 80], "confidence": 0.9, "class_id": 0, "label": "person"}


@pytest.fixture
def logger(tmp_path):
    logger = AlertLogger(str(tmp_path / "logs" / "events.log"))
    yield logger
    logger.close()


def lines(logger):
    return logger.log_file_path.read_text(encoding="utf-8").splitlines()


def test_letterbox_keeps_proportions_and_converts_colors():
    blue = np.zeros(SHAPE, dtype=np.uint8)
    blue[:] = (255, 0, 0)
    image = ImagePreprocessor((64, 64)).preprocess(blue)
    assert image.shape == (64, 64, 3) and image.dtype == np.float32
    assert image[32, 32] == pytest.approx([0, 0, 1])
    assert image[0, 0] == pytest.approx([PADDING_GRAY / 255] * 3)
    assert (image[:, 32, 2] == 1).sum() == 32


def test_boxes_are_converted_back_to_the_original_frame():
    preprocessor = ImagePreprocessor((64, 64))
    assert preprocessor.to_original([0, 16, 64, 48], SHAPE) == [0, 0, 200, 100]
    assert preprocessor.to_original([-5, 0, 80, 64], SHAPE) == [0, 0, 200, 100]


def test_each_logger_writes_to_its_own_file(tmp_path, logger):
    other = AlertLogger(str(tmp_path / "other.log"))
    logger.log_attendance("student-1", "09:00", 0.876)
    other.trigger_alert("TEST", {"b": 1, "a": 2})
    other.close()
    assert "INFO - ATTENDANCE LOGGED - User: student-1 | Conf: 0.88 | Time: 09:00" in lines(logger)[0]
    assert 'WARNING - ALERT [TEST]: {"a": 2, "b": 1}' in lines(other)[0]
    assert len(lines(logger)) == len(lines(other)) == 1


def test_one_alert_per_intrusion(logger):
    surveillance = SurveillanceLogger(logger, clear_after=2)
    states = [surveillance.update(found, SHAPE, i) for i, found in enumerate(
        [[], [PERSON], [PERSON], [], [PERSON], [], [], [PERSON]]
    )]
    assert states == [False, True, True, True, True, True, False, True]
    assert [line.split("[")[1].split("]")[0] for line in lines(logger)] == [
        "INTRUSION", "ZONE_CLEAR", "INTRUSION"
    ]


def test_only_people_inside_the_zone_count(logger):
    surveillance = SurveillanceLogger(logger)
    outside = {**PERSON, "box": [0, 0, 10, 10]}
    bus = {**PERSON, "label": "bus"}
    assert surveillance.intruders([outside, bus, PERSON], SHAPE) == [PERSON]
    with pytest.raises(ValueError):
        SurveillanceLogger(logger, zone=(0.8, 0.4, 0.2, 0.9))


def test_model_must_be_loaded_first():
    with pytest.raises(RuntimeError):
        ModelInferenceEngine("yolov8n.pt").infer(np.zeros((64, 64, 3), dtype=np.float32))


class FakeEngine:
    """Reports one person in the middle of the preprocessed image."""

    def infer(self, image):
        return [{**PERSON, "box": [300, 300, 340, 360]}]


def test_full_run_on_an_image(tmp_path, logger):
    source, target = tmp_path / "in.png", tmp_path / "out.png"
    cv2.imwrite(str(source), np.zeros((240, 320, 3), dtype=np.uint8))
    ingestion = DataIngestion(str(source))
    assert ingestion.connect_stream()
    times = live_detection.run(
        ingestion, ImagePreprocessor(), FakeEngine(), SurveillanceLogger(logger),
        show=False, save=target,
    )
    ingestion.release()
    assert len(times) == 1
    assert cv2.imread(str(target)).any()
    assert "INTRUSION" in lines(logger)[0]


def test_missing_source_is_reported(tmp_path, capsys):
    code = live_detection.main(["--source", str(tmp_path / "none.mp4"), "--no-window"])
    assert code == 1
    assert "Could not open" in capsys.readouterr().err
