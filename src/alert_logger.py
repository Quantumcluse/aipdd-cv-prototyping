import json
import logging
from pathlib import Path
from typing import Any, Dict


class AlertLogger:
    """Module responsible for logging system events, attendance records, and triggering alerts."""

    def __init__(self, log_file_path: str = "logs/system_events.log"):
        self.log_file_path = Path(log_file_path)
        self.log_file_path.parent.mkdir(parents=True, exist_ok=True)

        # One logger per file. logging.basicConfig would only work for the first one.
        self._logger = logging.getLogger(f"alert_logger.{self.log_file_path.resolve()}")
        self._logger.setLevel(logging.INFO)
        self._logger.propagate = False
        if not self._logger.handlers:
            handler = logging.FileHandler(self.log_file_path, encoding="utf-8")
            handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
            self._logger.addHandler(handler)

    def log_attendance(self, user_id: str, timestamp: str, confidence: float) -> bool:
        """Logs a verified attendance record."""
        self._logger.info(
            "ATTENDANCE LOGGED - User: %s | Conf: %.2f | Time: %s", user_id, confidence, timestamp
        )
        return True

    def trigger_alert(self, alert_type: str, details: Dict[str, Any]) -> None:
        """Writes a security alert, with its details as JSON."""
        self._logger.warning("ALERT [%s]: %s", alert_type, json.dumps(details, sort_keys=True))

    def close(self) -> None:
        """Closes the log file."""
        for handler in list(self._logger.handlers):
            handler.close()
            self._logger.removeHandler(handler)
