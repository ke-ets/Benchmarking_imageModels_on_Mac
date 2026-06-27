#!/usr/bin/env python3
"""
Simple VGG16 training script (Phase 1 - Centralized Baseline).

Only handles VGG16. Prints live progress (%) for every batch and every
epoch, and an overall training progress percentage.

Usage:
    python train_vgg16_simple.py --epochs 10 --batch-size 16
    python train_vgg16_simple.py --data-path /path/to/dataset --epochs 5
    (If --data-path is not given, CIFAR-10 is downloaded automatically.)
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class VGG16(nn.Module):
    def __init__(self, num_classes=10, dropout=0.5):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Block 2
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Block 3
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Block 4
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Block 5
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((7, 7))
        self.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(4096, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp")


class ImageFolderDataset(Dataset):
    """Custom dataset: pairs root/images/<name>.<ext> with root/labels/<name>.txt"""

    def __init__(self, root, transform=None):
        img_dir = os.path.join(root, "images")
        lbl_dir = os.path.join(root, "labels")
        self.transform = transform
        self.samples = []
        for fname in sorted(os.listdir(img_dir)):
            stem, ext = os.path.splitext(fname)
            if ext.lower() not in IMAGE_EXTS:
                continue
            label_path = os.path.join(lbl_dir, f"{stem}.txt")
            if os.path.exists(label_path):
                self.samples.append((os.path.join(img_dir, fname), label_path))
        if not self.samples:
            raise ValueError(f"No image/label pairs found under {root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label_path = self.samples[idx]
        with open(label_path) as f:
            label = int(f.readline().split()[0])
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


def get_transforms(img_size, train):
    if train:
        return T.Compose([
            T.Resize((img_size, img_size)),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ])
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])


def get_data_loaders(data_path, img_size, batch_size, num_workers, val_frac=0.1, seed=42):
    train_tf = get_transforms(img_size, train=True)
    val_tf = get_transforms(img_size, train=False)

    if data_path and os.path.isdir(os.path.join(data_path, "images")):
        print(f"[data] Using custom dataset at {data_path}")
        full_train = ImageFolderDataset(data_path, transform=train_tf)
        full_val = ImageFolderDataset(data_path, transform=val_tf)
        n = len(full_train)
    else:
        print("[data] No custom dataset given -> downloading CIFAR-10")
        data_dir = str(Path(__file__).resolve().parent / "data" / "cifar10")
        full_train = torchvision.datasets.CIFAR10(
            data_dir, train=True, download=True, transform=train_tf
        )
        full_val = torchvision.datasets.CIFAR10(
            data_dir, train=True, download=False, transform=val_tf
        )
        n = len(full_train)

    idx = np.arange(n)
    np.random.default_rng(seed).shuffle(idx)
    split = int((1 - val_frac) * n)
    train_ds = Subset(full_train, idx[:split].tolist())
    val_ds = Subset(full_val, idx[split:].tolist())

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    print(f"[data] train={len(train_ds)} val={len(val_ds)} img_size={img_size} batch_size={batch_size}")
    return train_loader, val_loader


# ---------------------------------------------------------------------------
# Progress bar helper -> this is what prints "Progress: 25%"
# ---------------------------------------------------------------------------
def print_progress(prefix, current, total, extra=""):
    pct = 100.0 * current / total
    bar_len = 30
    filled = int(bar_len * current // total)
    bar = "#" * filled + "-" * (bar_len - filled)
    sys.stdout.write(f"\r{prefix} [{bar}] Progress: {pct:5.1f}%  {extra}")
    sys.stdout.flush()
    if current == total:
        print()


# ---------------------------------------------------------------------------
# Train / validate for one epoch
# ---------------------------------------------------------------------------
def train_one_epoch(model, loader, optimizer, loss_fn, device, epoch, total_epochs):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    n_batches = len(loader)

    for i, (x, y) in enumerate(loader, start=1):
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        out = model(x)
        loss = loss_fn(out, y)
        loss.backward()
        optimizer.step()

        total += y.size(0)
        total_loss += loss.item() * y.size(0)
        correct += (out.argmax(1) == y).sum().item()

        print_progress(
            f"Epoch {epoch}/{total_epochs} [train]", i, n_batches,
            extra=f"loss={total_loss/total:.3f} acc={100*correct/total:.1f}%",
        )

    return {"train_loss": total_loss / total, "train_acc": 100 * correct / total}


def validate(model, loader, loss_fn, device, epoch, total_epochs):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    n_batches = len(loader)

    with torch.no_grad():
        for i, (x, y) in enumerate(loader, start=1):
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = loss_fn(out, y)

            total += y.size(0)
            total_loss += loss.item() * y.size(0)
            correct += (out.argmax(1) == y).sum().item()

            print_progress(
                f"Epoch {epoch}/{total_epochs} [val]  ", i, n_batches,
                extra=f"loss={total_loss/total:.3f} acc={100*correct/total:.1f}%",
            )

    return {"val_loss": total_loss / total, "val_acc": 100 * correct / total}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Train VGG16 (simplified, Phase 1 baseline)")
    p.add_argument("--data-path", type=str, default="/Users/keekee/iisc/hackathon/phase_1/data/DATASET_2",
                   help="Path to dataset folder (images/ + labels/). Defaults to CIFAR-10.")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--num-classes", type=int, default=10)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--output-dir", type=str, default="results")
    return p.parse_args()


def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[VGG16] device={device}")

    model = VGG16(num_classes=args.num_classes).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[VGG16] parameters={n_params:,} ({n_params/1e6:.1f}M)")

    train_loader, val_loader = get_data_loaders(
        args.data_path, args.img_size, args.batch_size, args.num_workers
    )

    optimizer = torch.optim.SGD(
        model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4, nesterov=True
    )
    loss_fn = nn.CrossEntropyLoss()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "vgg16_metrics.csv"

    best_val_acc = 0.0
    training_start = time.time()

    with open(csv_path, "w") as f:
        f.write("epoch,train_loss,train_acc,val_loss,val_acc,epoch_time_s,overall_progress_pct\n")

        for epoch in range(1, args.epochs + 1):
            epoch_start = time.time()

            train_metrics = train_one_epoch(
                model, train_loader, optimizer, loss_fn, device, epoch, args.epochs
            )
            val_metrics = validate(
                model, val_loader, loss_fn, device, epoch, args.epochs
            )

            epoch_time = time.time() - epoch_start
            overall_pct = 100.0 * epoch / args.epochs

            if val_metrics["val_acc"] > best_val_acc:
                best_val_acc = val_metrics["val_acc"]
                torch.save(model.state_dict(), out_dir / "vgg16_best.pt")

            print(
                f"  -> epoch {epoch} done in {epoch_time:.1f}s | "
                f"train_loss={train_metrics['train_loss']:.3f} train_acc={train_metrics['train_acc']:.1f}% | "
                f"val_loss={val_metrics['val_loss']:.3f} val_acc={val_metrics['val_acc']:.1f}% | "
                f"best_val_acc={best_val_acc:.1f}% | "
                f"Progress: {overall_pct:.0f}%"
            )

            f.write(
                f"{epoch},{train_metrics['train_loss']:.4f},{train_metrics['train_acc']:.2f},"
                f"{val_metrics['val_loss']:.4f},{val_metrics['val_acc']:.2f},"
                f"{epoch_time:.2f},{overall_pct:.1f}\n"
            )
            f.flush()

    total_time = time.time() - training_start
    print(f"[VGG16] Training complete in {total_time/60:.1f} min. Best val_acc={best_val_acc:.1f}%")
    print(f"[VGG16] Metrics saved to {csv_path}")


if __name__ == "__main__":
    main()