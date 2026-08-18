# AI-Based Restoration of Degraded Images for Semiconductor Inspection

KLA problem statement, Hackathon 2026 (SEMICON India).

**Team Name - GolfMike**

## 1. Project and proposed solution

Inspection optics deliver **noisy, half-resolution** frames, and the lost detail reduces the reliability of every downstream computer-vision task. The task is to restore a degraded `128x128` grayscale image into a clean `256x256` one — joint denoising and `x2` super-resolution in a single pipeline. Three degradations are present in an undisclosed order: **multiplicative speckle noise, additive Gaussian noise, and downsampling**.

**Our proposed solution — SPARC-Net** (**SP**eckle-**A**ware **R**e-parameterised
**C**onvolutional network).

Rather than assume the degradation, we **measured** it from the supplied pairs. Fitting `var(residual) = σ_gauss² + σ_speckle² · x²` across all 3,200 training pairs recovered the exact forward model — `2x2` area-average downsampling, multiplicative speckle (σ ≈ 0.163) and additive Gaussian noise (σ ≈ 0.024). That fitted model then generates unlimited synthetic training pairs on the fly, so the network sees a fresh noise realisation at every step.

The network uses a U-shaped NAFNet backbone with three task-specific modifications: an efficient ×2 super-resolution head, a statistical stem that exposes local noise characteristics to the network, and re-parameterised convolutions that provide additional edge-aware training capacity while fusing into standard convolutions for efficient inference.

A single feed-forward pass maps degraded input to clean output — no staged denoise-then-upscale, no iterative refinement — at **28.15 dB PSNR** and **515 images/s**.

---

## 2. Python version

**Python 3.10.13**

---

## 3. Installation

```bash
pip install -r requirements.txt
```

`requirements.txt` is a full `pip freeze` of the working environment, so every
package — including `torch` and `torchvision` — is pinned to the exact version
used. No separate PyTorch install step is needed.

---

## 4. Training

Train the proposed model with its preset config:

```bash
python train.py --config configs/sparcnet.yaml
```

**Outputs**

| Path | Contents |
|---|---|
| `weights/sparcnet_best.pt` | checkpoint with the best validation PSNR |
| `weights/sparcnet_last.pt` | checkpoint from the final epoch |
| `results/sparcnet_log.csv` | one row per epoch — loss, val PSNR, val SSIM, lr, seconds |


## 5. Evaluation

Score the trained model on the held-out validation split (PSNR / SSIM / LPIPS),
alongside a classical baseline:

```bash
python evaluate.py \
  --config configs/sparcnet.yaml \
  --weights weights/sparcnet_best.pt \
  --split val \
  --baseline bilinear
```

Pass `--config configs/sparcnet.yaml` so the validation split matches the one
used during training — the split is derived from `data.val_fraction` and
`train.seed`, so using a different config could score on images the model was
trained on.

Score a folder of already-restored images against ground truth instead. Note the
input folder must be images that **have** ground truth — the test set does not:

```bash
python run.py \
  --input_dir data/train/NoisyLR \
  --output_dir results/pred_train \
  --weights weights/sparcnet_best.pt

python evaluate.py --pred_dir results/pred_train --gt_dir data/train/GT
```

---

## 6. The proposed model

### Standard NAFNet

**NAFNet** (Chen et al., ECCV 2022, *"Simple Baselines for Image Restoration"*,
MIT licence) is a U-shaped encoder–decoder built from **NAFBlocks**. Each block
has two branches:

* **Spatial** — LayerNorm, a `1x1` channel expansion, a `3x3` **depthwise**
  convolution, then **SimpleGate** (split the channels in half and multiply the
  halves together), then **Simplified Channel Attention** (global average pool
  plus a `1x1` conv), then a `1x1` projection.
* **Channel** — LayerNorm, `1x1` expansion, SimpleGate, `1x1` projection.

The design's headline property is that it contains **no activation functions**
at all ("nonlinear activation free") — SimpleGate's multiplication replaces
them, which is both cheaper and more accurate on restoration benchmarks.
Depthwise convolutions keep it fast, and channel attention gives each block a
global receptive field for almost no compute.

Standard NAFNet restores an image at the **same resolution** it came in.

### How SPARC-Net modifies it

Three changes, all motivated by what we measured in the data:

**1. A super-resolution head (the task needs `x2`).** NAFNet is same-resolution,
so we add a **PixelShuffle** head that turns feature maps into a `2x` larger
image, plus a **global bilinear skip** so the network only predicts the
*residual* from a plain upscale. The head's final convolution is
**zero-initialised**, so the model starts at exactly the bilinear baseline
rather than adding random noise on top of it — measured, this moves the starting
point from 16.70 dB to 29.38 dB, so training begins by improving rather than by
undoing its own initialisation. Every convolution runs at low resolution and the
`x2` happens only at the very end, which is the single biggest latency saving in
the design.

**2. A statistical stem (speckle-aware).** Because the speckle we measured is
*multiplicative*, the noise level at a pixel grows with that pixel's brightness
(`var = σ_g² + σ_s²·x²`). Instead of making the network infer this, we hand it
the answer as extra input channels: local mean `μ`, local standard deviation `σ`
— exactly the sufficient statistics of the classical **Lee despeckling filter**,
whose ratio `σ/μ` is the speckle coefficient of variation — plus `log1p(x)`, a
variance-stabilising transform that converts multiplicative noise into additive
noise (homomorphic filtering, long standard in SAR despeckling). Cost: 1,296
parameters.

**3. Re-parameterised depthwise convolutions.** During training each `3x3`
depthwise convolution is a sum of six parallel branches — `3x3 + 1x1` + `identity + Sobel-x + Sobel-y + Laplacian.` Every branch is a linear convolution, so the sum is algebraically a **single** `3x3` kernel, and `model.fuse()` folds them together before inference. Verified **bit-exact** (`max|difference| = 0.0`; run `python -m src.models_sparcnet`). The extra training capacity and the explicit edge-preserving prior therefore cost **exactly nothing** at run time. The edge branches are zero-initialised, so training starts from a plain convolution and grows into them. Fusion happens automatically inside `run.py`.

### Configuration

| | |
|---|---|
| Backbone | U-shaped NAFNet — encoder `2-2`, bottleneck `6`, decoder `2-2` |
| Width | 32 channels at full resolution, doubling at each level down |
| Parameters | **953,956** (after fusing) |
| Input → output | `(B,1,H,W)` → `(B,1,2H,2W)` |

---

## 7. Training details

**Loss.** Charbonnier (`sqrt((pred-gt)² + ε²)`), a smooth L1. Plain MSE
maximises PSNR but blurs edges, which costs SSIM and hurts LPIPS badly. A
frequency-domain term (`train.fft_weight`) adds an L1 between the Fourier
spectra of prediction and target: the degradation is a low-pass plus noise, so
the information to recover is high-frequency, and a pixel-space loss is
dominated by the low-frequency bulk. `train.ssim_weight: 0.1–0.2` trades a
little PSNR for structural fidelity.

**Synthetic pairs.** `data.synthetic_prob: 0.5` means half of each batch gets
*freshly generated* noise from the GT via `src/degrade.py`. This is the main
defence against overfitting, and it directly targets the out-of-distribution
content in the hidden test set. Set it to `0.0` to train on real pairs only, or
`1.0` if you add extra clean GT images.

**Augmentation.** Flips and 90° rotations only. Do **not** add brightness or
contrast jitter — it would break the measured intensity↔speckle relationship.

**Validation.** `split_filenames()` holds out a deterministic fraction by
filename (seeded), so validation images are never trained on. Validation runs on
*whole images with real NoisyLR input*, never synthetic patches, so the number
that selects the checkpoint matches test conditions.

**Tracking.** Every run appends to `results/<run_name>_log.csv`
(epoch, loss, val PSNR, val SSIM, lr, seconds). Seeds and the full config are
saved inside each checkpoint.

**Hyperparameters**

| Item | Value |
|---|---|
| Optimiser | AdamW, lr `2e-4`, β = (0.9, 0.99), weight decay 0 |
| Schedule | Cosine annealing to 1% of base lr |
| Precision | AMP fp16 autocast |
| Patch size | 64 px low-res → 128 px ground-truth crops |
| Batch size | 16 |
| Gradient clipping | 1.0 |
| Seed | 42 |

---

## 8. Inference and benchmark results

Restore a folder of degraded images (this is the standalone entry point — it
takes an input directory and an output directory, and needs no configuration):

```bash
python run.py \
  --input_dir data/Test_NoisyLR/NoisyLR \
  --output_dir results/restored \
  --weights weights/sparcnet_best.pt \
  --batch_size 8
```

Reproduce the full comparison table:

```bash
python tools/benchmark.py \
  --methods nearest bicubic bilinear \
            weights/nafnet_best.pt \
            weights/nafnet_large_best.pt \
            weights/restormer_best.pt \
            weights/sparcnet_best.pt \
  --latency_dir data/Test_NoisyLR/NoisyLR \
  --out results/benchmark
```

### Results

Measured on the 320-image held-out validation split. `ms/img` is steady-state
GPU processing (host→device, restore, device→host), excluding one-time model
load and disk save.

| Method | Params | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | ms/img ↓ | img/s ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Nearest (classical) | — | 21.51 | 0.4695 | 0.4584 | 0.13 | 7,703 |
| Bicubic (classical) | — | 22.96 | 0.5258 | 0.4396 | 0.07 | 13,891 |
| Bilinear (classical) | — | 24.68 | 0.5888 | 0.3897 | 0.06 | 15,784 |
| NAFNet | 285,604 | 28.07 | 0.7581 | 0.2796 | 5.80 | 172 |
| NAFNet large | 741,764 | 28.18 | 0.7617 | 0.2699 | 11.27 | 89 |
| Restormer | 1,611,684 | **28.42** | **0.7668** | **0.2668** | 2.25 | 444 |
| **SPARC-Net (Proposed)** | 953,956 | 28.15 | 0.7594 | 0.2721 | **1.94** | **515** |

**Reading the table**
* **Restormer** achieves the highest restoration quality, while SPARC-Net provides the lowest steady-state latency among the learned models tested: 1.94 ms/image versus 2.25 ms/image for Restormer, while remaining competitive in PSNR, SSIM and LPIPS.
* **SPARC-Net matches NAFNet large's accuracy at 5.8x lower latency** (28.15 vs 28.18 dB, 1.94 vs 11.27 ms), and beats the NAFNet baseline on *both* axes at once. It has 3.3x more parameters than the baseline yet costs 3x less compute, because the U-shape puts capacity at low resolution where pixels are cheap.
* **The +3.47 dB over bilinear is the denoising contribution.** Interpolation handles the resolution half of the problem and nothing else, so the gap over the best classical method is attributable to noise removal.
* **Bilinear beats bicubic**, which is itself a noise signature: bicubic's sharpening kernel amplifies noise, while bilinear's smoothing suppresses it. Nearest-neighbour, which smooths nothing, is the floor.
* **Scaling up did not help.** NAFNet large used 2.6x the parameters and 2x the latency for **+0.11 dB** — evidence the model was not capacity-limited, which is what pointed us at receptive field instead and produced SPARC-Net.
