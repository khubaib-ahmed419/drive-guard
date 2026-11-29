import yaml


class CameraIntegrityMonitor:
    """
    Checks frame brightness and sharpness to detect camera tampering,
    lens obstruction/covering, or extreme low-light conditions.
    """

    def __init__(self, config_path: str = "config/facial.yaml"):
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)["compliance_integrity"]

        self.min_brightness = float(cfg["min_brightness"])
        self.blur_variance_thresh = float(cfg["blur_variance_thresh"])

    def check(self, frame_meta: dict) -> dict:
        """
        Evaluates image quality metrics from CameraManager.get_frame().
        Returns:
            {
                "camera_ok": bool,
                "status": "OK" | "CAMERA_DARK" | "CAMERA_OBSTRUCTED",
                "brightness": float,
                "blur_variance": float
            }
        """
        brightness = float(frame_meta.get("brightness", 255.0))
        blur_variance = float(frame_meta.get("blur_variance", 999.0))

        if brightness < self.min_brightness:
            status = "CAMERA_DARK"
            camera_ok = False
        elif blur_variance < self.blur_variance_thresh:
            status = "CAMERA_OBSTRUCTED"
            camera_ok = False
        else:
            status = "OK"
            camera_ok = True

        return {
            "camera_ok": camera_ok,
            "status": status,
            "brightness": brightness,
            "blur_variance": blur_variance,
        }