"""Task 7: detects objects in a camera stream, video or image and watches a zone for people.

Examples:
    python src/live_detection.py                                   (first webcam)
    python src/live_detection.py --source data/traffic.jpg --save out.jpg --no-window
"""

import argparse
import sys
import time
from pathlib import Path

import cv2

from alert_logger import AlertLogger
from data_ingestion import DataIngestion
from image_preprocessor import ImagePreprocessor
from model_inference import ModelInferenceEngine
from surveillance_logger import SurveillanceLogger

RED, GREEN, BLACK = (0, 0, 255), (0, 200, 0), (0, 0, 0)


def draw(frame, detections, zone, occupied):
    """Draws the boxes, the zone and the status on a copy of the frame."""
    output = frame.copy()
    for detection in detections:
        x1, y1, x2, y2 = detection["box"]
        cv2.rectangle(output, (x1, y1), (x2, y2), GREEN, 2)
        text = f"{detection['label']} {detection['confidence']:.2f}"
        cv2.putText(output, text, (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREEN, 1)
    color = RED if occupied else GREEN
    cv2.rectangle(output, (zone[0], zone[1]), (zone[2], zone[3]), color, 2)
    cv2.rectangle(output, (0, 0), (output.shape[1], 32), BLACK, -1)
    status = "PERSON IN ZONE" if occupied else "ZONE CLEAR"
    cv2.putText(output, status, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    return output


def run(ingestion, preprocessor, engine, surveillance, show=True, save=None, max_frames=None):
    """Processes frames until the source ends, and returns the time spent on each in seconds."""
    times = []
    annotated = None
    while max_frames is None or len(times) < max_frames:
        ok, frame = ingestion.read_frame()
        if not ok:
            break
        start = time.perf_counter()
        detections = engine.infer(preprocessor.preprocess(frame))
        for detection in detections:
            detection["box"] = preprocessor.to_original(detection["box"], frame.shape)
        occupied = surveillance.update(detections, frame.shape, len(times))
        times.append(time.perf_counter() - start)

        if show or save:
            annotated = draw(frame, detections, surveillance.zone_in_pixels(frame.shape), occupied)
        if show:
            cv2.imshow("Live detection (Q to quit)", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    if save and annotated is not None and not cv2.imwrite(str(save), annotated):
        raise OSError(f"Could not write {save}")
    return times


def main(argv=None):
    parser = argparse.ArgumentParser(description="Detect objects and watch a zone for people.")
    parser.add_argument("--source", default="0", help="camera number, file or stream URL")
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--confidence", type=float, default=0.4)
    parser.add_argument("--log", default="logs/system_events.log")
    parser.add_argument("--save", type=Path, help="write the last annotated frame to this image")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--no-window", action="store_true")
    args = parser.parse_args(argv)

    ingestion = DataIngestion(args.source)
    if not ingestion.connect_stream():
        print(f"Could not open {args.source}", file=sys.stderr)
        return 1

    logger = AlertLogger(args.log)
    try:
        engine = ModelInferenceEngine(args.model, args.confidence)
        engine.load_model()
        times = run(
            ingestion, ImagePreprocessor(), engine, SurveillanceLogger(logger),
            show=not args.no_window, save=args.save, max_frames=args.max_frames,
        )
    finally:
        ingestion.release()
        logger.close()
        if not args.no_window:
            cv2.destroyAllWindows()

    if not times:
        print("The source contained no frames", file=sys.stderr)
        return 1
    # The first frame includes the model's warm-up, so it is reported separately.
    later = sorted(times[1:])
    print(f"{len(times)} frames. First frame: {times[0] * 1000:.0f} ms", end="")
    print(f", median after that: {later[len(later) // 2] * 1000:.0f} ms" if later else "")
    return 0


if __name__ == "__main__":
    sys.exit(main())
