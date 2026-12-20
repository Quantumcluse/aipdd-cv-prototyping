from typing import Any, Dict, List, Optional

import numpy as np


class ModelInferenceEngine:
    """Module handling model loading, forward pass execution, and confidence thresholding."""

    def __init__(self, model_path: str, conf_threshold: float = 0.5):
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.model: Optional[Any] = None

    def load_model(self) -> None:
        """Loads the weights. Ultralytics downloads its own models, such as yolov8n.pt, if missing."""
        from ultralytics import YOLO  # Imported here because it takes seconds to load.

        self.model = YOLO(self.model_path)

    def infer(self, preprocessed_tensor: np.ndarray) -> List[Dict[str, Any]]:
        """Runs object detection on an RGB image with values from 0 to 1.

        Returns one dict per detection, with the box in pixels of that image:
        {'box': [x1, y1, x2, y2], 'confidence': 0.95, 'class_id': 0, 'label': 'person'}
        """
        if self.model is None:
            raise RuntimeError("Call load_model() before infer()")
        if preprocessed_tensor.dtype != np.float32:
            raise ValueError("Expected a normalized float32 image")

        import torch

        # Height, width, channels -> batch, channels, height, width
        tensor = torch.from_numpy(preprocessed_tensor.transpose(2, 0, 1)[None].copy())
        result = self.model(tensor, conf=self.conf_threshold, verbose=False)[0]
        return [
            {
                "box": [float(value) for value in box.xyxy[0]],
                "confidence": float(box.conf[0]),
                "class_id": int(box.cls[0]),
                "label": result.names[int(box.cls[0])],
            }
            for box in result.boxes
        ]
