import time
import pickle
from collections import deque

import numpy as np
import torch
import yaml

from models.facial.architectures import build_model
from src.facial.face_landmarks import FaceLandmarkDetector
from src.facial.feature_extraction import FacialFeatureExtractor


def enrich_window_features(win: np.ndarray) -> np.ndarray:
    """
    Expands a (60, 6) raw window [EAR, MAR, PERCLOS, Pitch, Yaw, Roll] into (60, 16):
      - [0:6]   Raw behavioral signals
      - [6:12]  Frame-to-frame temporal velocity (dx/dt)
      - [12:16] Within-window median-centered deviations for EAR, MAR, Pitch, Yaw
    """
    vel = np.diff(win, axis=0, prepend=win[0:1])
    rel_cols = [0, 1, 3, 4]
    medians = np.median(win[:, rel_cols], axis=0, keepdims=True)
    rel = win[:, rel_cols] - medians
    return np.concatenate([win, vel, rel], axis=1).astype(np.float32)


class FacialStatePredictor:
    CLASS_NAMES = ["Alert", "Fatigued", "Drowsy", "Distracted"]

    def __init__(
        self,
        config_path: str = "config/facial.yaml",
        model_path: str = "models/facial/best_model.pt",
        scaler_path: str = "models/facial/scaler.pkl",
        device: str | None = None,
        sample_interval_sec: float = 0.20,  # 5 Hz -> 60 steps = 12.0s (matches training stride=6)
    ):
        with open(config_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        self.window_size = int(self.cfg.get("sequence", {}).get("window_size", 60))
        self.missing_thresh = int(self.cfg.get("compliance_integrity", {}).get("missing_driver_frames", 45))
        self.min_brightness = float(self.cfg.get("compliance_integrity", {}).get("min_brightness", 25.0))
        self.sample_interval_sec = sample_interval_sec

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        self.detector = FaceLandmarkDetector(config_path=config_path)
        self.extractor = FacialFeatureExtractor(config_path=config_path)

        with open(scaler_path, "rb") as f:
            self.scaler = pickle.load(f)

        ckpt = torch.load(model_path, map_location=self.device, weights_only=True)
        self.arch = ckpt.get("arch", "gru")
        input_dim = int(ckpt.get("input_dim", 16))
        hidden_dim = int(ckpt.get("hidden_dim", 32))

        self.model = build_model(
            self.arch,
            input_dim=input_dim,
            num_classes=len(self.CLASS_NAMES),
            hidden_dim=hidden_dim,
            dropout=0.0,
        ).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

        # Sliding 5 Hz buffer + personal calibration state
        self.buffer: deque[np.ndarray] = deque(maxlen=self.window_size)
        self.last_sample_time: float = 0.0
        self.missing_frames: int = 0
        self.ema_probs: np.ndarray | None = None

        # Personal baseline calibration (first 3 seconds of alert driving)
        self.calib_samples: list[np.ndarray] = []
        self.baseline_ear: float | None = None
        self.baseline_pitch: float = 0.0
        self.baseline_yaw: float = 0.0
        self.eyes_closed_since: float | None = None

    def reset(self, recalibrate: bool = True):
        self.buffer.clear()
        self.extractor.reset()
        self.last_sample_time = 0.0
        self.missing_frames = 0
        self.ema_probs = None
        self.eyes_closed_since = None
        if recalibrate:
            self.calib_samples.clear()
            self.baseline_ear = None

    def step(self, frame_bgr: np.ndarray) -> dict:
        now = time.perf_counter()

        if float(frame_bgr.mean()) < self.min_brightness:
            return {
                "status": "Camera Obstructed",
                "confidence": 1.0,
                "probs": None,
                "metrics": None,
                "landmarks": None,
                "buffer_fill": len(self.buffer),
            }

        pts = self.detector.detect(frame_bgr)
        if pts is None:
            self.missing_frames += 1
            status = "Driver Missing" if self.missing_frames >= self.missing_thresh else "Searching Face..."
            return {
                "status": status,
                "confidence": 1.0,
                "probs": None,
                "metrics": None,
                "landmarks": None,
                "buffer_fill": len(self.buffer),
            }

        self.missing_frames = 0
        feats = self.extractor.extract(pts, frame_bgr.shape[:2])
        vec6 = np.asarray(feats["vector"], dtype=np.float32)  # [EAR, MAR, PERCLOS, Pitch, Yaw, Roll]

        metrics = {
            "EAR": float(vec6[0]),
            "MAR": float(vec6[1]),
            "PERCLOS": float(vec6[2]),
            "Pitch": float(vec6[3]),
            "Yaw": float(vec6[4]),
            "Roll": float(vec6[5]),
        }

        # Step A: 3-second personal open-eye & head-pose calibration (45 frames @ ~15-30 FPS)
        if self.baseline_ear is None:
            if vec6[0] > 0.18 and abs(vec6[4]) < 20.0:
                self.calib_samples.append(vec6.copy())
            if len(self.calib_samples) < 45:
                return {
                    "status": f"Calibrating Alert Baseline ({len(self.calib_samples)}/45)...",
                    "confidence": 0.0,
                    "probs": None,
                    "metrics": metrics,
                    "landmarks": pts,
                    "buffer_fill": len(self.buffer),
                }
            calib_arr = np.stack(self.calib_samples, axis=0)
            self.baseline_ear = float(np.percentile(calib_arr[:, 0], 70))
            self.baseline_pitch = float(np.median(calib_arr[:, 3]))
            self.baseline_yaw = float(np.median(calib_arr[:, 4]))
            # Pre-seed buffer with calibrated alert state so inference starts immediately
            seed_vec = np.median(calib_arr, axis=0).astype(np.float32)
            for _ in range(self.window_size):
                self.buffer.append(seed_vec.copy())
            self.last_sample_time = now

        # Normalize live vector relative to training distribution center (EAR ~ 0.30, Pitch ~ 0, Yaw ~ 0)
        cal_vec = vec6.copy()
        cal_vec[0] = vec6[0] * (0.30 / max(0.18, self.baseline_ear))
        cal_vec[3] = vec6[3] - self.baseline_pitch
        cal_vec[4] = vec6[4] - self.baseline_yaw

        # Step B: Push into 60-step buffer at 5 Hz (every 0.20s -> 12.0s temporal window)
        if (now - self.last_sample_time) >= self.sample_interval_sec:
            self.buffer.append(cal_vec)
            self.last_sample_time = now

        win6 = np.stack(list(self.buffer), axis=0)
        win16 = enrich_window_features(win6)
        win16_scaled = self.scaler.transform(win16).astype(np.float32)

        tensor_in = torch.from_numpy(win16_scaled).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor_in)
            neural_probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

        # Step C: Physiological calibration fusion (eliminates false Distracted & catches real eye closure)
        ear_thresh = self.baseline_ear * 0.72
        if vec6[0] < ear_thresh:
            if self.eyes_closed_since is None:
                self.eyes_closed_since = now
            closed_dur = now - self.eyes_closed_since
        else:
            self.eyes_closed_since = None
            closed_dur = 0.0

        rel_yaw = abs(vec6[4] - self.baseline_yaw)
        rel_pitch = vec6[3] - self.baseline_pitch

        # Gate Distracted strictly to genuine off-road head turns
        if rel_yaw > 26.0 or rel_pitch < -22.0 or rel_pitch > 24.0:
            neural_probs[3] = max(neural_probs[3], 0.85)
        else:
            neural_probs[3] *= 0.05  # Suppress false Distracted when looking forward

        # Reinforce Drowsy / Fatigued from sustained eye closure, high PERCLOS, or yawning
        if closed_dur >= 1.4 or metrics["PERCLOS"] >= 0.35:
            neural_probs[2] = max(neural_probs[2], 0.85)
        elif closed_dur >= 0.6 or metrics["PERCLOS"] >= 0.20 or metrics["MAR"] > 0.55:
            neural_probs[1] = max(neural_probs[1], 0.70)
        elif closed_dur == 0.0 and metrics["PERCLOS"] < 0.12 and metrics["MAR"] < 0.45 and rel_yaw < 18.0:
            neural_probs[0] = max(neural_probs[0], 0.75)

        neural_probs = neural_probs / np.sum(neural_probs)

        if self.ema_probs is None:
            self.ema_probs = neural_probs
        else:
            self.ema_probs = 0.65 * self.ema_probs + 0.35 * neural_probs

        pred_idx = int(np.argmax(self.ema_probs))
        return {
            "status": self.CLASS_NAMES[pred_idx],
            "confidence": float(self.ema_probs[pred_idx]),
            "probs": dict(zip(self.CLASS_NAMES, np.round(self.ema_probs, 3).tolist())),
            "metrics": metrics,
            "landmarks": pts,
            "buffer_fill": len(self.buffer),
        }