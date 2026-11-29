import sys
import json
import pickle
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import yaml
from sklearn.preprocessing import StandardScaler

def enrich_window_features(win: np.ndarray) -> np.ndarray:
    """
    Expands a (W, 6) window [EAR, MAR, PERCLOS, Pitch, Yaw, Roll] into (W, 16):
      - [0:6]   Raw behavioral signals
      - [6:12]  Frame-to-frame temporal velocity (dx/dt)
      - [12:16] Within-window median-centered deviations for EAR, MAR, Pitch, Yaw
    """
    vel = np.diff(win, axis=0, prepend=win[0:1])
    rel_cols = [0, 1, 3, 4]
    medians = np.median(win[:, rel_cols], axis=0, keepdims=True)
    rel = win[:, rel_cols] - medians
    return np.concatenate([win, vel, rel], axis=1).astype(np.float32)


def create_windows(features: np.ndarray, window_size: int, stride: int) -> np.ndarray:
    T, F = features.shape
    if T == 0:
        return np.empty((0, window_size, 22), dtype=np.float32)

    if T < window_size:
        pad_len = window_size - T
        padded = np.pad(features, ((0, pad_len), (0, 0)), mode="edge")
        return enrich_window_features(padded)[np.newaxis, :, :]

    windows = []
    for start in range(0, T - window_size + 1, stride):
        raw_win = features[start : start + window_size]
        windows.append(enrich_window_features(raw_win))

    return np.stack(windows, axis=0).astype(np.float32)


def augment_distracted_windows(
    base_windows: np.ndarray, target_count: int, seed: int = 42
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    N, W, F = base_windows.shape
    generated = [base_windows]

    while sum(arr.shape[0] for arr in generated) < target_count:
        idx = int(rng.integers(0, N))
        win = base_windows[idx].copy()

        if rng.random() < 0.5:
            win[:, 4] = -win[:, 4]
            win[:, 5] = -win[:, 5]

        shift = int(rng.integers(-15, 16))
        win = np.roll(win, shift=shift, axis=0)

        noise_scale = np.array([0.015, 0.02, 0.02, 2.5, 3.5, 2.0], dtype=np.float32)
        win += rng.normal(0.0, noise_scale, size=(W, F)).astype(np.float32)
        win[:, 0] = np.clip(win[:, 0], 0.15, 0.45)
        win[:, 2] = np.clip(win[:, 2], 0.0, 0.25)

        generated.append(win[np.newaxis, :, :])

    return np.concatenate(generated, axis=0)[:target_count].astype(np.float32)


def main():
    config_path = "config/facial.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    features_cfg = cfg.get("features", {})
    train_cfg = cfg.get("training", {})

    window_size = int(features_cfg.get("window_size") or train_cfg.get("window_size") or 60)
    stride = int(train_cfg.get("window_stride") or features_cfg.get("window_stride") or 15)
    processed_dir = Path(train_cfg.get("processed_data_dir", "data/processed/facial"))
    manifest_path = processed_dir / "manifest.json"

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    X_train_list, y_train_list = [], []
    X_val_list, y_val_list = [], []
    raw_dist_train, raw_dist_val = [], []

    for entry in manifest:
        data = np.load(entry["npz_path"])
        feats = data["features"].astype(np.float32)
        label = int(entry["label"])

        if label == 3:
            T = feats.shape[0]
            raw_win = np.pad(feats, ((0, max(0, window_size - T)), (0, 0)), mode="edge")[:window_size]
            if entry["split"] == "val":
                raw_dist_val.append(raw_win)
            else:
                raw_dist_train.append(raw_win)
            continue

        windows = create_windows(feats, window_size=window_size, stride=stride)
        if windows.shape[0] == 0:
            continue

        labels = np.full((windows.shape[0],), label, dtype=np.int64)
        if entry["split"] == "val":
            X_val_list.append(windows)
            y_val_list.append(labels)
        else:
            X_train_list.append(windows)
            y_train_list.append(labels)

    if raw_dist_train:
        aug_tr = augment_distracted_windows(np.stack(raw_dist_train, axis=0), target_count=1200, seed=42)
        X_train_list.append(np.stack([enrich_window_features(w) for w in aug_tr], axis=0))
        y_train_list.append(np.full((1200,), 3, dtype=np.int64))

    if raw_dist_val:
        aug_va = augment_distracted_windows(np.stack(raw_dist_val, axis=0), target_count=300, seed=99)
        X_val_list.append(np.stack([enrich_window_features(w) for w in aug_va], axis=0))
        y_val_list.append(np.full((300,), 3, dtype=np.int64))

    X_train = np.concatenate(X_train_list, axis=0)
    y_train = np.concatenate(y_train_list, axis=0)
    X_val = np.concatenate(X_val_list, axis=0)
    y_val = np.concatenate(y_val_list, axis=0)

    num_features = X_train.shape[-1]
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train.reshape(-1, num_features)).reshape(X_train.shape).astype(np.float32)
    X_val_scaled = scaler.transform(X_val.reshape(-1, num_features)).reshape(X_val.shape).astype(np.float32)

    num_classes = len(cfg["classes"])
    counts = Counter(y_train.tolist())
    total_train = len(y_train)
    raw_weights = [total_train / (num_classes * max(1, counts.get(c, 1))) for c in range(num_classes)]
    class_weights = np.clip(raw_weights, 0.2, 5.0).astype(np.float32)

    np.save(processed_dir / "X_train.npy", X_train_scaled)
    np.save(processed_dir / "y_train.npy", y_train)
    np.save(processed_dir / "X_val.npy", X_val_scaled)
    np.save(processed_dir / "y_val.npy", y_val)
    np.save(processed_dir / "class_weights.npy", class_weights)

    with open(processed_dir / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    print("\n=== Enriched 22D Physiological Preprocessing Complete ===")
    print(f"X_train shape: {X_train_scaled.shape} | y_train: {dict(sorted(Counter(y_train.tolist()).items()))}")
    print(f"X_val shape:   {X_val_scaled.shape} | y_val:   {dict(sorted(Counter(y_val.tolist()).items()))}")


if __name__ == "__main__":
    main()