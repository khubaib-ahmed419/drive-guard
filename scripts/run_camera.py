import sys
import time
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np

try:
    import winsound
except ImportError:
    winsound = None

from src.facial.predictor import FacialStatePredictor

STATE_COLORS = {
    "Alert": (60, 200, 60),              # Green
    "Fatigued": (0, 200, 255),           # Amber
    "Drowsy": (0, 0, 235),               # Red
    "Distracted": (235, 100, 0),         # Orange-Blue
    "Driver Missing": (0, 0, 200),
    "Camera Obstructed": (0, 0, 200),
}


def draw_hud(frame: np.ndarray, result: dict, fps: float, alert_active: bool) -> np.ndarray:
    h, w = frame.shape[:2]
    status = result["status"]
    conf = result["confidence"]
    color = STATE_COLORS.get(status, (200, 200, 200))

    # Top status banner
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 58), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    title = f"STATE: {status.upper()}" + (f" ({conf * 100:.1f}%)" if conf > 0 else "")
    cv2.putText(frame, title, (16, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
    cv2.putText(frame, f"FPS: {fps:.1f}", (w - 135, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (230, 230, 230), 2, cv2.LINE_AA)

    # Metrics panel (top-left below banner)
    metrics = result.get("metrics")
    if metrics:
        lines = [
            f"EAR:     {metrics['EAR']:.3f}",
            f"MAR:     {metrics['MAR']:.3f}",
            f"PERCLOS: {metrics['PERCLOS']:.2f}",
            f"Pitch:   {metrics['Pitch']:+.1f} deg",
            f"Yaw:     {metrics['Yaw']:+.1f} deg",
            f"Roll:    {metrics['Roll']:+.1f} deg",
        ]
        for i, text in enumerate(lines):
            cv2.putText(frame, text, (16, 86 + i * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 240, 240), 1, cv2.LINE_AA)

    # Class probability bars (bottom-left)
    probs = result.get("probs")
    if probs:
        base_y = h - 125
        for idx, (cls_name, prob) in enumerate(probs.items()):
            y = base_y + idx * 26
            bar_w = int(prob * 160)
            c = STATE_COLORS.get(cls_name, (200, 200, 200))
            cv2.putText(frame, f"{cls_name:<10}", (16, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (230, 230, 230), 1, cv2.LINE_AA)
            cv2.rectangle(frame, (125, y + 2), (285, y + 16), (60, 60, 60), -1)
            cv2.rectangle(frame, (125, y + 2), (125 + bar_w, y + 16), c, -1)
            cv2.putText(frame, f"{prob * 100:4.1f}%", (295, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)

    # Critical alert border flash
    if alert_active:
        cv2.rectangle(frame, (4, 4), (w - 5, h - 5), (0, 0, 255), 6)
        cv2.putText(
            frame,
            f"ALERT: {status.upper()} DETECTED!",
            (w // 2 - 210, h - 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

    return frame


def main():
    parser = argparse.ArgumentParser(description="DriveGuard Real-Time Webcam Driver Monitoring")
    parser.add_argument("--source", type=str, default="0", help="Camera index (e.g. 0) or path to video file")
    parser.add_argument("--model", type=str, default="models/facial/best_model.pt", help="Path to trained checkpoint")
    parser.add_argument("--scaler", type=str, default="models/facial/scaler.pkl", help="Path to fitted StandardScaler")
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {args.source}")

    predictor = FacialStatePredictor(model_path=args.model, scaler_path=args.scaler)
    print(f"Loaded {predictor.arch.upper()} model on {predictor.device}. Press 'q' to quit, 'r' to reset buffer.")

    danger_streak = 0
    last_beep = 0.0
    prev_time = time.perf_counter()

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        if isinstance(source, int):
            frame = cv2.flip(frame, 1)

        result = predictor.step(frame)

        now = time.perf_counter()
        fps = 1.0 / max(1e-5, now - prev_time)
        prev_time = now

        if result["status"] in ("Drowsy", "Distracted", "Driver Missing", "Camera Obstructed"):
            danger_streak += 1
        else:
            danger_streak = 0

        alert_active = danger_streak >= 30  # ~1-2 seconds sustained unsafe state
        if alert_active and winsound is not None and (now - last_beep) > 2.0:
            winsound.Beep(1200, 250)
            last_beep = now

        annotated = draw_hud(frame, result, fps=fps, alert_active=alert_active)
        cv2.imshow("DriveGuard - Driver Monitoring System", annotated)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            predictor.reset()
            danger_streak = 0

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()