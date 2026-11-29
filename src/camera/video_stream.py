import time
import cv2
import numpy as np
import yaml


class VideoStream:
    """
    Manages video capture from a webcam, IP camera stream, or video file.
    Reads default settings from config/camera.yaml.
    """

    def __init__(self, config_path: str = "config/camera.yaml", source_override=None):
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)["camera"]

        self.source = source_override if source_override is not None else cfg["source"]
        self.width = cfg["width"]
        self.height = cfg["height"]
        self.fps = cfg["fps"]
        self.flip_horizontal = cfg["flip_horizontal"]
        self.reconnect_attempts = cfg["reconnect_attempts"]
        self.reconnect_delay_sec = cfg["reconnect_delay_sec"]

        self.cap = None
        self.open()

    def open(self) -> bool:
        if self.cap is not None:
            self.cap.release()

        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open video source: {self.source}")

        # Apply resolution and FPS hints for live webcams
        if isinstance(self.source, int):
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self.cap.set(cv2.CAP_PROP_FPS, self.fps)

        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        """
        Reads the next frame. Attempts automatic reconnection if a live stream drops.
        Returns:
            (success: bool, frame: BGR np.ndarray or None)
        """
        if self.cap is None or not self.cap.isOpened():
            return False, None

        ret, frame = self.cap.read()
        if not ret or frame is None:
            # Only attempt reconnect for live camera indices or network URLs
            if isinstance(self.source, int) or str(self.source).startswith(("rtsp://", "http://")):
                for _ in range(self.reconnect_attempts):
                    time.sleep(self.reconnect_delay_sec)
                    try:
                        self.open()
                        ret, frame = self.cap.read()
                        if ret and frame is not None:
                            break
                    except RuntimeError:
                        continue

        if not ret or frame is None:
            return False, None

        if self.flip_horizontal and isinstance(self.source, int):
            frame = cv2.flip(frame, 1)

        return True, frame

    def get_properties(self) -> dict:
        if self.cap is None:
            return {}
        return {
            "width": int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": float(self.cap.get(cv2.CAP_PROP_FPS)),
        }

    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None