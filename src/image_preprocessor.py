from typing import List, Sequence, Tuple

import cv2
import numpy as np

PADDING_GRAY = 114


class ImagePreprocessor:
    """Module responsible for resizing, normalization, and color space conversion."""

    def __init__(self, target_size: Tuple[int, int] = (640, 640), normalize: bool = True):
        self.target_size = target_size
        self.normalize = normalize

    def _placement(self, height: int, width: int) -> Tuple[float, int, int]:
        """Returns the scale and the left and top padding of a letterboxed image."""
        target_width, target_height = self.target_size
        scale = min(target_width / width, target_height / height)
        left = (target_width - round(width * scale)) // 2
        top = (target_height - round(height * scale)) // 2
        return scale, left, top

    def preprocess(self, raw_frame: np.ndarray) -> np.ndarray:
        """Letterboxes a BGR image to the target size and converts it to RGB.

        Letterboxing keeps the proportions and fills the rest with gray, as the
        YOLO models expect. Plain resizing would stretch the objects.
        """
        height, width = raw_frame.shape[:2]
        scale, left, top = self._placement(height, width)
        resized = cv2.resize(raw_frame, (round(width * scale), round(height * scale)))

        target_width, target_height = self.target_size
        canvas = np.full((target_height, target_width, 3), PADDING_GRAY, dtype=np.uint8)
        canvas[top : top + resized.shape[0], left : left + resized.shape[1]] = resized

        rgb_frame = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        if self.normalize:
            return rgb_frame.astype(np.float32) / 255.0
        return rgb_frame

    def to_original(self, box: Sequence[float], frame_shape: Sequence[int]) -> List[int]:
        """Converts a box on the preprocessed image back to pixels of the original frame."""
        height, width = frame_shape[:2]
        scale, left, top = self._placement(height, width)
        x1, y1, x2, y2 = box
        corners = ((x1 - left) / scale, (y1 - top) / scale, (x2 - left) / scale, (y2 - top) / scale)
        limits = (width, height, width, height)
        return [int(min(max(value, 0), limit)) for value, limit in zip(corners, limits)]
