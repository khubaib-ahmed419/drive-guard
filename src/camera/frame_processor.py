import cv2
import numpy as np


class FrameProcessor:
    """
    Standardizes incoming BGR frames and extracts low-level image quality metrics
    (brightness and sharpness) used for camera integrity checks.
    """

    def __init__(self, target_width: int = 640, target_height: int = 480):
        self.target_width = target_width
        self.target_height = target_height

    def preprocess(self, bgr_frame: np.ndarray) -> np.ndarray:
        """
        Ensures frame matches target dimensions.
        """
        if bgr_frame is None or bgr_frame.size == 0:
            raise ValueError("Received empty frame in FrameProcessor.")

        h, w = bgr_frame.shape[:2]
        if (w, h) != (self.target_width, self.target_height):
            bgr_frame = cv2.resize(
                bgr_frame,
                (self.target_width, self.target_height),
                interpolation=cv2.INTER_LINEAR,
            )
        return bgr_frame

    @staticmethod
    def to_rgb(bgr_frame: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)

    @staticmethod
    def compute_quality_metrics(bgr_frame: np.ndarray) -> dict:
        """
        Computes mean grayscale brightness and Laplacian blur variance.
        Low brightness -> dark/covered lens; low blur variance -> occluded/out-of-focus lens.
        """
        gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
        brightness = float(np.mean(gray))
        blur_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        return {
            "brightness": brightness,
            "blur_variance": blur_variance,
        }