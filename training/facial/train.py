import sys
import time
import json
import shutil
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, classification_report

from models.facial.architectures import build_model


def benchmark_latency_ms(model: nn.Module, sample_input: torch.Tensor, runs: int = 200) -> float:
    model.eval()
    with torch.no_grad():
        for _ in range(20):
            _ = model(sample_input)
        if sample_input.is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(runs):
            _ = model(sample_input)
        if sample_input.is_cuda:
            torch.cuda.synchronize()
        elapsed = (time.perf_counter() - t0) * 1000.0 / runs
    return round(elapsed, 4)


def train_single_model(
    arch: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    class_weights: torch.Tensor,
    device: torch.device,
    epochs: int = 35,
    lr: float = 1e-3,
    save_dir: Path = Path("models/facial"),
) -> dict:
    input_dim = train_loader.dataset.tensors[0].shape[-1]
    model = build_model(arch, input_dim=input_dim, num_classes=4, hidden_dim=32, dropout=0.45).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_f1 = -1.0
    best_acc = 0.0
    best_preds, best_targets = None, None
    ckpt_path = save_dir / f"{arch}_best.pt"

    print(f"\n=== Training {arch.upper()} for {epochs} epochs on {device} ===")
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item() * xb.size(0)
        scheduler.step()

        model.eval()
        all_preds, all_targets = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                logits = model(xb.to(device))
                preds = logits.argmax(dim=1).cpu().numpy()
                all_preds.append(preds)
                all_targets.append(yb.numpy())

        y_pred = np.concatenate(all_preds)
        y_true = np.concatenate(all_targets)
        acc = accuracy_score(y_true, y_pred)
        macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_acc = acc
            best_preds = y_pred
            best_targets = y_true
            torch.save(
                {
                    "arch": arch,
                    "state_dict": model.state_dict(),
                    "val_accuracy": float(best_acc),
                    "val_macro_f1": float(best_f1),
                },
                ckpt_path,
            )

        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            avg_loss = total_loss / len(train_loader.dataset)
            print(f"Epoch {epoch:02d}/{epochs:02d} | Loss: {avg_loss:.4f} | Val Acc: {acc:.4f} | Val Macro-F1: {macro_f1:.4f}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    dummy = torch.randn(1, 60, input_dim, device=device)
    latency_ms = benchmark_latency_ms(model, dummy)
    num_params = sum(p.numel() for p in model.parameters())

    print(f"\n--- {arch.upper()} Final Summary ---")
    print(f"Best Val Accuracy: {best_acc:.4f} | Best Macro-F1: {best_f1:.4f} | Latency: {latency_ms:.3f} ms | Params: {num_params:,}")
    print(
        classification_report(
            best_targets,
            best_preds,
            target_names=["Alert", "Fatigued", "Drowsy", "Distracted"],
            digits=4,
            zero_division=0,
        )
    )
    # 3-Class Operational Safety Evaluation (merging Fatigued[1] & Drowsy[2] -> Impaired[1])
    map_3cls = np.array([0, 1, 1, 2])
    y_true_3 = map_3cls[best_targets]
    y_pred_3 = map_3cls[best_preds]
    acc_3 = accuracy_score(y_true_3, y_pred_3)
    f1_3 = f1_score(y_true_3, y_pred_3, average="macro", zero_division=0)

    # Binary Safety Evaluation (Alert[0] vs. Unsafe[1,2,3])
    y_true_bin = (best_targets > 0).astype(int)
    y_pred_bin = (best_preds > 0).astype(int)
    acc_bin = accuracy_score(y_true_bin, y_pred_bin)
    f1_bin = f1_score(y_true_bin, y_pred_bin, average="macro", zero_division=0)

    print(f"Operational 3-Class Safety -> Accuracy: {acc_3:.4f} | Macro-F1: {f1_3:.4f}")
    print(f"Binary Safe vs. Unsafe     -> Accuracy: {acc_bin:.4f} | Macro-F1: {f1_bin:.4f}")
    return {
        "arch": arch,
        "val_accuracy": round(float(best_acc), 4),
        "val_macro_f1": round(float(best_f1), 4),
        "latency_ms": latency_ms,
        "params": num_params,
        "checkpoint": str(ckpt_path),
    }


def main():
    parser = argparse.ArgumentParser(description="Train a single DriveGuard temporal model.")
    parser.add_argument(
        "--arch",
        type=str,
        required=True,
        choices=["gru", "lstm", "cnn1d", "transformer"],
        help="Model architecture to train",
    )
    parser.add_argument("--epochs", type=int, default=35, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    args = parser.parse_args()

    processed_dir = Path("data/processed/facial")
    save_dir = Path("models/facial")
    save_dir.mkdir(parents=True, exist_ok=True)

    X_train = np.load(processed_dir / "X_train.npy")
    y_train = np.load(processed_dir / "y_train.npy")
    X_val = np.load(processed_dir / "X_val.npy")
    y_val = np.load(processed_dir / "y_val.npy")
    class_weights_np = np.load(processed_dir / "class_weights.npy")

    if (processed_dir / "scaler.pkl").exists():
        shutil.copy2(processed_dir / "scaler.pkl", save_dir / "scaler.pkl")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False)
    class_weights = torch.tensor(class_weights_np, dtype=torch.float32, device=device)

    result = train_single_model(
        arch=args.arch,
        train_loader=train_loader,
        val_loader=val_loader,
        class_weights=class_weights,
        device=device,
        epochs=args.epochs,
        lr=args.lr,
        save_dir=save_dir,
    )

    # Load or update cumulative benchmark_results.json across model-by-model runs
    bench_path = save_dir / "benchmark_results.json"
    if bench_path.exists():
        with open(bench_path, "r", encoding="utf-8") as f:
            bench_data = json.load(f)
        existing = {entry["arch"]: entry for entry in bench_data.get("all_models", [])}
    else:
        existing = {}

    existing[result["arch"]] = result
    all_models = list(existing.values())
    winner = max(all_models, key=lambda r: r["val_macro_f1"])
    shutil.copy2(winner["checkpoint"], save_dir / "best_model.pt")

    with open(bench_path, "w", encoding="utf-8") as f:
        json.dump({"winner": winner, "all_models": all_models}, f, indent=2)

    print(f"Updated {bench_path} | Current Overall Best: {winner['arch'].upper()} (Macro-F1: {winner['val_macro_f1']:.4f})")


if __name__ == "__main__":
    main()