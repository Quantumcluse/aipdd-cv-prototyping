from typing import Optional, Tuple

import cv2
import numpy as np


class DataIngestion:
    """Module responsible for video stream ingestion from cameras, RTSP or local files.

    The frame size is only a request to cameras. Files and streams keep their own size.
    """

    def __init__(self, source_url: str, frame_width: int = 1920, frame_height: int = 1080):
        self.source_url = source_url
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.cap: Optional[cv2.VideoCapture] = None

    def connect_stream(self) -> bool:
        """Establishes stream connection."""
        if self.source_url.isdigit():
            self.cap = cv2.VideoCapture(int(self.source_url))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
        else:
            self.cap = cv2.VideoCapture(self.source_url)
        return self.cap.isOpened()

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Reads a single frame from the video stream."""
        if not self.cap or not self.cap.isOpened():
            return False, None
        return self.cap.read()

    def release(self) -> None:
        """Releases video capture handle."""
        if self.cap:
            self.cap.release()
