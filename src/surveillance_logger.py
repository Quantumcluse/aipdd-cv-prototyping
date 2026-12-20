"""Task 8: turns detections into intrusion alerts."""

from typing import Any, Dict, List, Sequence

from alert_logger import AlertLogger


class SurveillanceLogger:
    """Logs an alert when a watched object enters the zone, and again when the zone is clear.

    The zone counts as clear only after `clear_after` frames without a watched
    object, so one missed detection does not cause a second alert.
    """

    def __init__(
        self,
        logger: AlertLogger,
        zone: Sequence[float] = (0.2, 0.4, 0.8, 0.9),
        labels: Sequence[str] = ("person",),
        clear_after: int = 10,
    ):
        left, top, right, bottom = zone
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            raise ValueError("The zone needs left, top, right, bottom as fractions from 0 to 1")
        self.logger = logger
        self.zone = tuple(zone)
        self.labels = set(labels)
        self.clear_after = clear_after
        self.active = False
        self._empty_frames = 0

    def zone_in_pixels(self, frame_shape: Sequence[int]) -> List[int]:
        height, width = frame_shape[:2]
        left, top, right, bottom = self.zone
        return [int(left * width), int(top * height), int(right * width), int(bottom * height)]

    def intruders(self, detections: List[Dict[str, Any]], frame_shape: Sequence[int]) -> List[Dict[str, Any]]:
        """Returns the watched objects whose center is inside the zone."""
        left, top, right, bottom = self.zone_in_pixels(frame_shape)
        found = []
        for detection in detections:
            x1, y1, x2, y2 = detection["box"]
            inside = left <= (x1 + x2) / 2 <= right and top <= (y1 + y2) / 2 <= bottom
            if inside and detection["label"] in self.labels:
                found.append(detection)
        return found

    def update(self, detections: List[Dict[str, Any]], frame_shape: Sequence[int], frame_number: int) -> bool:
        """Processes one frame and returns whether the zone is occupied."""
        intruders = self.intruders(detections, frame_shape)
        if intruders:
            self._empty_frames = 0
            if not self.active:
                self.active = True
                best = max(detection["confidence"] for detection in intruders)
                self.logger.trigger_alert(
                    "INTRUSION",
                    {"frame": frame_number, "count": len(intruders), "confidence": round(best, 2)},
                )
        elif self.active:
            self._empty_frames += 1
            if self._empty_frames >= self.clear_after:
                self.active = False
                self.logger.trigger_alert("ZONE_CLEAR", {"frame": frame_number})
        return self.active
