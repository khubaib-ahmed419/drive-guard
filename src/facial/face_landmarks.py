from pathlib import Path
import cv2
import numpy as np
import yaml
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class FaceLandmarkDetector:
    """
    Wraps MediaPipe FaceLandmarker to extract 478 2D facial landmarks in pixel coordinates.
    Returns None when no face is detected (used downstream for driver presence checks).
    """

    def __init__(self, config_path: str = "config/facial.yaml"):
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)["mediapipe"]

        model_path = Path(cfg["model_path"])
        if not model_path.exists():
            raise FileNotFoundError(f"MediaPipe model not found at: {model_path}")

        base_options = python.BaseOptions(model_asset_path=str(model_path))
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1,
            min_face_detection_confidence=cfg["min_face_detection_confidence"],
            min_face_presence_confidence=cfg["min_face_presence_confidence"],
            min_tracking_confidence=cfg["min_tracking_confidence"],
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)

    def detect(self, bgr_frame: np.ndarray) -> np.ndarray | None:
        """
        Detects facial landmarks on a single BGR frame.
        Returns:
            np.ndarray of shape (478, 2) in pixel coordinates (float64), or None if no face found.
        """
        if bgr_frame is None or bgr_frame.size == 0:
            return None

        img_h, img_w = bgr_frame.shape[:2]
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        result = self.landmarker.detect(mp_image)
        if not result.face_landmarks:
            return None

        face_landmarks = result.face_landmarks[0]
        pts = np.array(
            [(lm.x * img_w, lm.y * img_h) for lm in face_landmarks],
            dtype=np.float64,
        )
        return pts

    def close(self):
        if self.landmarker:
            self.landmarker.close()