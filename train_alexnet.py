#!/usr/bin/env python3
"""Train optimized AlexNet with per-epoch metrics and resource monitoring."""

import argparse
import csv
import os
import sys
from pathlib import Path

import torch
import yaml

#sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parent.parent))


from MODELS_1 import AlexNet
from utils.resource_monitor import ResourceMonitor
from utils.data_utils import get_data_loaders
from utils.trainer import build_optimizer, train_one_epoch, validate

MODEL_NAME = "AlexNet"
CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "alexnet.yaml"


def _select_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def parse_args():
    p = argparse.ArgumentParser(description=f"Train {MODEL_NAME} (optimized)")
    p.add_argument("--data-path", type=str, default="/Users/keekee/iisc/hackathon/phase_1/data/DATASET_2",
                   help="Path to custom dataset (images/ + labels/). Falls back to CIFAR-10.")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--accum-steps", type=int, default=1,
                   help="Gradient accumulation steps (effective batch = batch-size * accum-steps)")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--output-dir", type=str, default="results")
    p.add_argument("--save-checkpoints", action="store_true")
    p.add_argument("--patience", type=int, default=5,
                   help="Early-stop patience: epochs without val_acc improvement")
    return p.parse_args()


def main():
    args = parse_args()

    n_cores = os.cpu_count() or 4
    torch.set_num_threads(n_cores)

    device = _select_device()
    print(f"[{MODEL_NAME}] device={device}  threads={n_cores}")

    with open(CONFIG_PATH) as f:
        config = yaml.safe_load(f)

    model = AlexNet(device=str(device), args=config["model_args"])
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{MODEL_NAME}] parameters={n_params:,} ({n_params/1e6:.1f}M)")

    train_loader, val_loader = get_data_loaders(
        config, data_path=args.data_path,
        batch_size=args.batch_size, num_workers=args.num_workers,
    )

    optimizer = build_optimizer(model, config)

    repo_root = Path(__file__).resolve().parent
    output_dir = repo_root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{MODEL_NAME}_metrics.csv"

    ckpt_dir = repo_root / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "epoch", "train_loss", "train_acc", "val_loss", "val_acc", "epoch_time_s",
        "io_time_s", "compute_time_s", "val_io_time_s", "val_compute_time_s",
        "converged", "converged_epoch", "converged_time_s",
        "early_stop_triggered", "early_stop_epoch", "early_stop_time_s",
        "best_val_acc", "epochs_without_improvement",
        "cpu_percent", "ram_used_mb", "ram_percent", "cpu_temp_c",
        "gpu_util_percent", "gpu_mem_allocated_mb", "gpu_mem_reserved_mb",
    ]

    import time as _time
    training_start = _time.time()
    best_val_acc = 0.0
    epochs_no_improve = 0
    prev_val_loss = None
    convergence_count = 0
    converged_epoch = 0
    converged_time_s = 0.0
    early_stop_epoch = 0
    early_stop_time_s = 0.0

    monitor = ResourceMonitor(interval_s=1.0)
    monitor.start()

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for epoch in range(1, args.epochs + 1):
            monitor.reset()

            train_metrics = train_one_epoch(
                model, train_loader, optimizer, accum_steps=args.accum_steps
            )
            val_metrics = validate(model, val_loader)
            resource = monitor.snapshot()

            cumulative_time = _time.time() - training_start
            cur_val_acc = val_metrics["val_acc"]
            cur_val_loss = val_metrics["val_loss"]

            if cur_val_acc > best_val_acc:
                best_val_acc = cur_val_acc
                epochs_no_improve = 0
                torch.save(model.state_dict(), ckpt_dir / f"{MODEL_NAME}_best.pt")
            else:
                epochs_no_improve += 1

            if early_stop_epoch == 0 and epochs_no_improve >= args.patience:
                early_stop_epoch = epoch
                early_stop_time_s = cumulative_time
                print(f"  ** Early stop would trigger at epoch {epoch} (patience={args.patience})")

            if prev_val_loss is not None:
                improvement = prev_val_loss - cur_val_loss
                if improvement < 0.001:
                    convergence_count += 1
                else:
                    convergence_count = 0
            prev_val_loss = cur_val_loss

            if converged_epoch == 0 and convergence_count >= 3:
                converged_epoch = epoch
                converged_time_s = cumulative_time
                print(f"  ** Converged at epoch {epoch} (val_loss delta < 0.001 for 3 epochs)")

            row = {
                "epoch": epoch,
                **train_metrics, **val_metrics,
                "converged": converged_epoch > 0,
                "converged_epoch": converged_epoch,
                "converged_time_s": round(converged_time_s, 2),
                "early_stop_triggered": early_stop_epoch > 0,
                "early_stop_epoch": early_stop_epoch,
                "early_stop_time_s": round(early_stop_time_s, 2),
                "best_val_acc": round(best_val_acc, 2),
                "epochs_without_improvement": epochs_no_improve,
                **resource,
            }
            writer.writerow(row)
            f.flush()

            print(
                f"  epoch {epoch}/{args.epochs}  "
                f"train_loss={train_metrics['train_loss']:.4f}  "
                f"train_acc={train_metrics['train_acc']:.2f}%  "
                f"val_loss={cur_val_loss:.4f}  "
                f"val_acc={cur_val_acc:.2f}%  "
                f"best={best_val_acc:.2f}%  "
                f"time={train_metrics['epoch_time_s']:.1f}s  "
                f"io={train_metrics['io_time_s']:.1f}s  "
                f"RAM={resource['ram_used_mb']:.0f}MB"
            )

            if args.save_checkpoints:
                torch.save(model.state_dict(), ckpt_dir / f"{MODEL_NAME}_epoch{epoch}.pt")

    monitor.stop()
    print(f"[{MODEL_NAME}] Done. Metrics saved to {csv_path}")
    print(f"[{MODEL_NAME}] Best val_acc={best_val_acc:.2f}%  best_weights=checkpoints/{MODEL_NAME}_best.pt")


if __name__ == "__main__":
    main()
