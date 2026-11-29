import yaml


class DriverPresenceMonitor:
    """
    Tracks consecutive frames without a detected face to flag when the driver
    leaves the seat or steps out of the camera field of view.
    """

    def __init__(self, config_path: str = "config/facial.yaml"):
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)["compliance_integrity"]

        self.missing_threshold = int(cfg["missing_driver_frames"])
        self.missing_frames = 0

    def reset(self):
        self.missing_frames = 0

    def update(self, face_detected: bool) -> dict:
        """
        Updates missing-frame counter and returns presence status.
        Returns:
            {
                "driver_present": bool,
                "missing_frames": int,
                "status": "PRESENT" | "DRIVER_MISSING"
            }
        """
        if face_detected:
            self.missing_frames = 0
            return {
                "driver_present": True,
                "missing_frames": 0,
                "status": "PRESENT",
            }

        self.missing_frames += 1
        is_missing = self.missing_frames >= self.missing_threshold
        return {
            "driver_present": not is_missing,
            "missing_frames": self.missing_frames,
            "status": "DRIVER_MISSING" if is_missing else "PRESENT",
        }