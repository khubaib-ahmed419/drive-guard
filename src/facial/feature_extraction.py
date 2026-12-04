from collections import deque
import cv2
import numpy as np
import yaml


class FacialFeatureExtractor:
    """
    Extracts the 6 behavioral features [EAR, MAR, PERCLOS, Pitch, Yaw, Roll]
    from MediaPipe's 478 2D facial landmarks using a time-windowed PERCLOS buffer.
    """

    # Standard MediaPipe FaceMesh landmark indices
    LEFT_EYE_IDX = [362, 385, 387, 263, 373, 380]
    RIGHT_EYE_IDX = [33, 160, 158, 133, 153, 144]

    # Mouth inner/outer landmarks for MAR: [left_corner, right_corner, top_1, bottom_1, top_2, bottom_2]
    MOUTH_IDX = [61, 291, 81, 178, 13, 14, 311, 402]

    # 6 canonical 2D landmark indices for solvePnP head pose estimation
    # [Nose tip, Chin, Left eye outer corner, Right eye outer corner, Left mouth corner, Right mouth corner]
    PNP_2D_IDX = [1, 152, 263, 33, 291, 61]

    # Generic 3D face model coordinates (in mm) corresponding to PNP_2D_IDX
    MODEL_3D_POINTS = np.array(
        [
            (0.0, 0.0, 0.0),          # Nose tip
            (0.0, -63.6, -12.5),      # Chin
            (-43.3, 32.7, -26.0),     # Left eye outer corner
            (43.3, 32.7, -26.0),      # Right eye outer corner
            (-28.9, -28.9, -24.1),    # Left mouth corner
            (28.9, -28.9, -24.1),     # Right mouth corner
        ],
        dtype=np.float64,
    )

    def __init__(self, config_path: str = "config/facial.yaml"):
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)["features"]

        self.perclos_window_sec = float(cfg.get("perclos_window_sec", 3.0))
        self.ear_closed_threshold = float(cfg["ear_closed_threshold"])
        self._eye_closed_history: deque[tuple[float, int]] = deque()
        self._fallback_step = 0

    def reset(self):
        """Resets rolling temporal buffers (call between separate videos/sessions)."""
        self._eye_closed_history.clear()
        self._fallback_step = 0

    @staticmethod
    def _compute_ear(eye_pts: np.ndarray) -> float:
        """
        EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)
        """
        v1 = np.linalg.norm(eye_pts[1] - eye_pts[5])
        v2 = np.linalg.norm(eye_pts[2] - eye_pts[4])
        h = np.linalg.norm(eye_pts[0] - eye_pts[3])
        if h < 1e-6:
            return 0.0
        return float((v1 + v2) / (2.0 * h))

    @staticmethod
    def _compute_mar(mouth_pts: np.ndarray) -> float:
        """
        Symmetric 3-vertical-line MAR:
        MAR = (||top_left - bottom_left|| + ||top_center - bottom_center|| + ||top_right - bottom_right||)
              / (3 * ||left_corner - right_corner||)
        """
        v_left = np.linalg.norm(mouth_pts[2] - mouth_pts[3])
        v_center = np.linalg.norm(mouth_pts[4] - mouth_pts[5])
        v_right = np.linalg.norm(mouth_pts[6] - mouth_pts[7])
        h = np.linalg.norm(mouth_pts[0] - mouth_pts[1])
        if h < 1e-6:
            return 0.0
        return float((v_left + v_center + v_right) / (3.0 * h))

    def _compute_head_pose(
        self, landmarks: np.ndarray, frame_shape: tuple[int, int]
    ) -> tuple[float, float, float]:
        """
        Estimates (Pitch, Yaw, Roll) in degrees via OpenCV solvePnP + RQDecomp3x3.
        """
        img_h, img_w = frame_shape[:2]
        image_2d_points = landmarks[self.PNP_2D_IDX].astype(np.float64)

        focal_length = float(img_w)
        center = (img_w / 2.0, img_h / 2.0)
        camera_matrix = np.array(
            [
                [focal_length, 0.0, center[0]],
                [0.0, focal_length, center[1]],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        success, rvec, tvec = cv2.solvePnP(
            self.MODEL_3D_POINTS,
            image_2d_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not success:
            return 0.0, 0.0, 0.0

        rmat, _ = cv2.Rodrigues(rvec)
        proj_matrix = np.hstack((rmat, tvec))
        _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(proj_matrix)

        pitch = float(euler_angles[0][0])
        yaw = float(euler_angles[1][0])
        roll = float(euler_angles[2][0])

        # Normalize pitch wrap-around near +/-180 deg
        if pitch > 90.0:
            pitch -= 180.0
        elif pitch < -90.0:
            pitch += 180.0

        return pitch, yaw, roll

    def extract(
        self,
        landmarks: np.ndarray,
        frame_shape: tuple[int, int],
        timestamp: float | None = None,
    ) -> dict[str, float]:
        """
        Computes all 6 features for a single detected face.
        Args:
            landmarks: (478, 2) array of facial landmark coordinates
            frame_shape: (height, width) of the input frame
            timestamp: Frame timestamp in seconds (ensures identical 3.0s PERCLOS across 5/30/40 FPS)
        Returns:
            dict with keys: EAR, MAR, PERCLOS, Pitch, Yaw, Roll, plus 'vector' (np.ndarray shape (6,))
        """
        if timestamp is None:
            timestamp = self._fallback_step * 0.20
            self._fallback_step += 1

        left_ear = self._compute_ear(landmarks[self.LEFT_EYE_IDX])
        right_ear = self._compute_ear(landmarks[self.RIGHT_EYE_IDX])
        ear = (left_ear + right_ear) / 2.0

        mar = self._compute_mar(landmarks[self.MOUTH_IDX])

        is_closed = 1 if ear < self.ear_closed_threshold else 0
        self._eye_closed_history.append((timestamp, is_closed))

        # Evict samples older than perclos_window_sec (3.0s regardless of FPS)
        cutoff = timestamp - self.perclos_window_sec
        while self._eye_closed_history and self._eye_closed_history[0][0] < cutoff:
            self._eye_closed_history.popleft()

        perclos = float(
            sum(c for _, c in self._eye_closed_history) / max(1, len(self._eye_closed_history))
        )

        pitch, yaw, roll = self._compute_head_pose(landmarks, frame_shape)

        vector = np.array([ear, mar, perclos, pitch, yaw, roll], dtype=np.float32)
        return {
            "EAR": round(ear, 4),
            "MAR": round(mar, 4),
            "PERCLOS": round(perclos, 4),
            "Pitch": round(pitch, 2),
            "Yaw": round(yaw, 2),
            "Roll": round(roll, 2),
            "vector": vector,
        }