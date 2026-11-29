import time
import numpy as np
from src.camera.video_stream import VideoStream
from src.camera.frame_processor import FrameProcessor


class CameraManager:
    """
    High-level camera coordinator combining VideoStream capture,
    FrameProcessor standardization, and live FPS measurement.
    """

    def __init__(self, config_path: str = "config/camera.yaml", source_override=None):
        self.stream = VideoStream(config_path=config_path, source_override=source_override)
        props = self.stream.get_properties()
        self.processor = FrameProcessor(
            target_width=props.get("width", 640),
            target_height=props.get("height", 480),
        )
        self._last_time = time.perf_counter()
        self._fps = 0.0

    def get_frame(self) -> tuple[bool, np.ndarray | None, dict]:
        """
        Captures, standardizes, and measures quality/FPS for one frame.
        Returns:
            (success: bool, processed_bgr_frame: np.ndarray | None, meta: dict)
        """
        ret, raw_frame = self.stream.read()
        if not ret or raw_frame is None:
            return False, None, {}

        frame = self.processor.preprocess(raw_frame)
        quality = self.processor.compute_quality_metrics(frame)

        now = time.perf_counter()
        dt = now - self._last_time
        self._last_time = now
        if dt > 0:
            instant_fps = 1.0 / dt
            self._fps = (0.9 * self._fps + 0.1 * instant_fps) if self._fps > 0 else instant_fps

        meta = {
            "fps": round(self._fps, 1),
            "brightness": round(quality["brightness"], 2),
            "blur_variance": round(quality["blur_variance"], 2),
            "timestamp": now,
        }
        return True, frame, meta

    def release(self):
        self.stream.release()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()