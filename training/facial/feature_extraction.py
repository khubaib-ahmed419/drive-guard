import sys
import os
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import yaml
from tqdm import tqdm

from src.facial.face_landmarks import FaceLandmarkDetector
from src.facial.feature_extraction import FacialFeatureExtractor
from training.facial.dataset_loader import FacialDatasetLoader

# Per-worker cached instances so MediaPipe loads once per CPU worker
_WORKER_DETECTOR = None
_WORKER_EXTRACTOR = None


def _init_worker(config_path: str):
    global _WORKER_DETECTOR, _WORKER_EXTRACTOR
    _WORKER_DETECTOR = FaceLandmarkDetector(config_path=config_path)
    _WORKER_EXTRACTOR = FacialFeatureExtractor(config_path=config_path)


def _extract_video(
    video_path: str,
    frame_stride: int = 10,
    max_frames: int = 1200,
    skip_initial_frames: int = 1800,
) -> np.ndarray:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return np.empty((0, 6), dtype=np.float32)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # UTA-RLDD videos are ~10 mins (~18,000 frames); skip initial 60s warmup
    start_frame = skip_initial_frames if total_frames > 9000 else 0
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    _WORKER_EXTRACTOR.reset()
    vectors = []
    frame_idx = 0

    while len(vectors) < max_frames:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        if frame_idx % frame_stride == 0:
            h, w = frame.shape[:2]
            if w > 360:
                new_h = int(h * (360.0 / w))
                frame = cv2.resize(frame, (360, new_h), interpolation=cv2.INTER_AREA)

            pts = _WORKER_DETECTOR.detect(frame)
            if pts is not None:
                feats = _WORKER_EXTRACTOR.extract(pts, frame.shape[:2])
                vectors.append(feats["vector"])

        frame_idx += 1

    cap.release()
    return np.stack(vectors, axis=0).astype(np.float32) if vectors else np.empty((0, 6), dtype=np.float32)


def _extract_images(image_paths: list[str], frame_stride: int = 2) -> np.ndarray:
    _WORKER_EXTRACTOR.reset()
    vectors = []

    for img_path in image_paths[::frame_stride]:
        frame = cv2.imread(img_path)
        if frame is None:
            continue

        h, w = frame.shape[:2]
        if w > 360:
            new_h = int(h * (360.0 / w))
            frame = cv2.resize(frame, (360, new_h), interpolation=cv2.INTER_AREA)

        pts = _WORKER_DETECTOR.detect(frame)
        if pts is not None:
            feats = _WORKER_EXTRACTOR.extract(pts, frame.shape[:2])
            vectors.append(feats["vector"])

    return np.stack(vectors, axis=0).astype(np.float32) if vectors else np.empty((0, 6), dtype=np.float32)


def _process_one(item: dict, seq_dir_str: str) -> dict | None:
    out_file = Path(seq_dir_str) / f"{item['clip_id']}.npz"

    if out_file.exists():
        data = np.load(out_file)
        num_frames = int(data["features"].shape[0])
    else:
        if item["source_type"] == "video":
            feats_arr = _extract_video(item["paths"][0], frame_stride=10, max_frames=1200, skip_initial_frames=1800)
        else:
            stride = 1 if item["dataset"] == "DrivFace" else 2
            feats_arr = _extract_images(item["paths"], frame_stride=stride)

        num_frames = int(feats_arr.shape[0])
        if num_frames == 0:
            return None

        np.savez_compressed(out_file, features=feats_arr, label=np.int64(item["label"]))

    if num_frames == 0:
        return None

    return {
        "clip_id": item["clip_id"],
        "dataset": item["dataset"],
        "label": item["label"],
        "class_name": item["class_name"],
        "subject_id": item["subject_id"],
        "split": item["split"],
        "num_frames": num_frames,
        "npz_path": str(out_file),
    }


def main():
    config_path = "config/facial.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    processed_dir = Path(cfg["training"]["processed_data_dir"])
    seq_dir = processed_dir / "sequences"
    seq_dir.mkdir(parents=True, exist_ok=True)

    loader = FacialDatasetLoader(config_path=config_path)
    samples = loader.load_all()
    loader.summary(samples)

    num_workers = min(6, max(2, (os.cpu_count() or 4) - 1))
    print(f"Running parallel extraction across {num_workers} CPU workers...")

    manifest = []
    skipped_empty = 0

    with ProcessPoolExecutor(
        max_workers=num_workers,
        initializer=_init_worker,
        initargs=(config_path,),
    ) as pool:
        futures = [pool.submit(_process_one, item, str(seq_dir)) for item in samples]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Extracting 6D features"):
            res = fut.result()
            if res is None:
                skipped_empty += 1
            else:
                manifest.append(res)

    manifest.sort(key=lambda x: x["clip_id"])
    manifest_path = processed_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nDone! Saved {len(manifest)} sequences to {seq_dir} (skipped {skipped_empty} empty).")
    print(f"Manifest written to: {manifest_path}")


if __name__ == "__main__":
    main()