# Mac Training -- Optimized CNN Benchmark Suite

Train and benchmark **optimized** AlexNet, ResNet101, and VGG16 on a Mac (with MPS acceleration on Apple Silicon). Logs per-epoch performance metrics and system resource utilization to CSV, then generates comparative plots.

## Models (Optimized Variants)

| Model | Parameters | Key Optimizations |
|---|---|---|
| AlexNet | ~0.6M | GAP(1,1), single FC(256->N), BatchNorm, bias=False |
| ResNet101 | ~42.5M | fc_dropout support, zero_init_residual |
| VGG16 | ~14.7M | GAP(1,1), single FC(512->N), bias=False with BN |

All models are trained on 224x224 images with 10 output classes.

## Quick Start

```bash
# Clone the repo
git clone https://github.com/<user>/mac_training.git
cd mac_training

# Create virtual environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Train (auto-downloads CIFAR-10 if no --data-path given)
python train_alexnet.py --epochs 20
python train_resnet.py --epochs 20
python train_vgg.py --epochs 20

# Generate comparative plots and summary
python perf_metrics.py
```

## Device Selection

The training scripts auto-detect the best available device:

1. **CUDA** (NVIDIA GPU) -- if available
2. **MPS** (Apple Silicon GPU) -- Metal Performance Shaders on M1/M2/M3/M4
3. **CPU** -- fallback

No manual configuration needed.

## CLI Reference

All three training scripts accept the same arguments:

| Flag | Default | Description |
|---|---|---|
| `--data-path` | None | Path to custom dataset with `images/` + `labels/` folders. Falls back to CIFAR-10 auto-download. |
| `--epochs` | 10 | Number of training epochs |
| `--batch-size` | 64 | Batch size |
| `--accum-steps` | 1 | Gradient accumulation steps. Effective batch = batch-size x accum-steps |
| `--num-workers` | 4 | DataLoader worker processes |
| `--output-dir` | results | Directory for CSV output |
| `--save-checkpoints` | off | Save model `.pt` file after each epoch |
| `--patience` | 5 | Early-stop patience: epochs without val_acc improvement before logging early-stop event |

## Custom Dataset Format

If using `--data-path`, the directory should contain:
```
your_dataset/
  images/
    00001.png
    00002.jpg
    ...
  labels/
    00001.txt    # single integer class ID
    00002.txt
    ...
```
Image and label files are matched by filename stem.

## Output

After training, `results/` and `checkpoints/` will contain:

```
results/
  AlexNet_metrics.csv
  ResNet101_metrics.csv
  VGG16_metrics.csv
  loss_curves.png
  accuracy_curves.png
  resource_utilization.png
  epoch_time.png
  io_vs_compute.png
  training_summary.csv

checkpoints/
  AlexNet_best.pt
  ResNet101_best.pt
  VGG16_best.pt
```

Best model weights are automatically saved whenever validation accuracy improves (single file per model, overwritten on each improvement).

### CSV Columns

`epoch`, `train_loss`, `train_acc`, `val_loss`, `val_acc`, `epoch_time_s`, `io_time_s`, `compute_time_s`, `val_io_time_s`, `val_compute_time_s`, `converged`, `converged_epoch`, `converged_time_s`, `early_stop_triggered`, `early_stop_epoch`, `early_stop_time_s`, `best_val_acc`, `epochs_without_improvement`, `cpu_percent`, `ram_used_mb`, `ram_percent`, `cpu_temp_c`, `gpu_util_percent`, `gpu_mem_allocated_mb`, `gpu_mem_reserved_mb`

### Convergence & Early-Stop Detection

- **Convergence**: detected when val_loss improvement is < 0.001 for 3 consecutive epochs. Logged to CSV but training continues.
- **Early stop**: detected when val_acc doesn't improve for `--patience` epochs (default 5). Logged to CSV but training continues.
- Both events are one-time: once triggered, the epoch and wall time are recorded for the rest of the run.

## Mac / MPS Notes

- MPS (Metal Performance Shaders) is auto-detected on Apple Silicon Macs.
- GPU memory columns report MPS allocated/driver memory when running on Apple Silicon.
- `pin_memory` is automatically disabled for MPS (only benefits CUDA).
- These optimized models are significantly smaller than the unoptimized variants, so training is faster and uses less memory.

## Dependencies

- PyTorch + torchvision
- numpy, pandas, matplotlib
- pyyaml, psutil
