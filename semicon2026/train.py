import argparse
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.dataset import RestorationDataset, split_filenames
from src.metrics import psnr, ssim
from src.models import build_model, count_parameters
from src.utils import (AverageMeter, CSVLogger, apply_overrides, load_config,
                       pick_device, save_checkpoint, set_seed)


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

class CharbonnierLoss(nn.Module):
    """sqrt((pred - target)^2 + eps^2)  --  a smooth version of L1.

    Why not plain MSE/L2? L2 maximises PSNR but produces blurry, over-smoothed
    output, which costs you on SSIM and badly on LPIPS. L1/Charbonnier keeps
    edges much better and is the default in essentially every modern
    restoration paper. Charbonnier is preferred over raw L1 because it is
    differentiable at zero, so training is more stable near convergence.
    """

    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps2 = eps ** 2

    def forward(self, pred, target):
        return torch.sqrt((pred - target) ** 2 + self.eps2).mean()


class FFTLoss(nn.Module):
    """L1 distance between the 2-D Fourier spectra of prediction and target.

    Why this suits THIS problem: the degradation is a low-pass (2x area
    downsample) plus noise, so the information we most need to recover lives in
    the high-frequency band. A pixel-space loss averages over all frequencies
    and is dominated by the low-frequency bulk, so high frequencies get very
    little gradient. Comparing spectra directly gives every frequency equal say,
    which pushes the model to restore fine texture instead of settling for a
    smooth answer -- and smoothness is exactly what hurts SSIM and LPIPS.

    The problem statement explicitly allows frequency-domain methods. Costs
    nothing at inference: it is a training loss only.
    """

    def forward(self, pred, target):
        # float32: FFT under autocast/fp16 is inaccurate and can overflow.
        pf = torch.fft.rfft2(pred.float(), norm="ortho")
        tf = torch.fft.rfft2(target.float(), norm="ortho")
        # Stack re/im so the L1 covers both amplitude and phase.
        return (torch.view_as_real(pf) - torch.view_as_real(tf)).abs().mean()


class CombinedLoss(nn.Module):
    """Charbonnier + optional (1 - SSIM) + optional FFT term.

    The score blends PSNR, SSIM and LPIPS, so training on pixel error alone
    leaves the other two on the table:
      * ssim_weight : structural fidelity        (try 0.1 - 0.2)
      * fft_weight  : high-frequency detail      (try 0.05 - 0.1)
    Both are training-time only -- inference latency is unchanged. Change ONE
    at a time and compare against your current 28.07 dB / 0.7581 / 0.2796.
    """

    def __init__(self, ssim_weight=0.0, fft_weight=0.0, eps=1e-3):
        super().__init__()
        self.pixel = CharbonnierLoss(eps)
        self.fft = FFTLoss()
        self.ssim_weight = ssim_weight
        self.fft_weight = fft_weight

    def forward(self, pred, target):
        loss = self.pixel(pred, target)
        if self.ssim_weight > 0:
            loss = loss + self.ssim_weight * (1.0 - ssim(pred, target))
        if self.fft_weight > 0:
            loss = loss + self.fft_weight * self.fft(pred, target)
        return loss


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

@torch.no_grad()
def validate(model, loader, device):
    """Full-image PSNR/SSIM on the held-out split, always in float32 so the
    numbers are not affected by mixed precision."""
    model.eval()
    p_meter, s_meter = AverageMeter(), AverageMeter()
    for lr, gt in loader:
        lr, gt = lr.to(device), gt.to(device)
        out = model(lr).float().clamp(0, 1)
        p_meter.update(psnr(out, gt).item(), lr.size(0))
        s_meter.update(ssim(out, gt).item(), lr.size(0))
    model.train()
    return p_meter.avg, s_meter.avg


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train the image restoration model.")
    parser.add_argument("--config", default="configs/default.yaml")
    # action="append" so that repeating the flag accumulates instead of replacing:
    #   --set train.epochs=200 --set model.name=edsr        (both applied)
    #   --set train.epochs=200 model.name=edsr              (also works)
    parser.add_argument("--set", nargs="+", action="append", default=None, dest="overrides",
                        help="Override any config value, e.g. --set train.epochs=200")
    parser.add_argument("--resume", default=None, help="Path to a checkpoint to continue from.")
    args = parser.parse_args()

    overrides = [item for group in (args.overrides or []) for item in group]
    cfg = apply_overrides(load_config(args.config), overrides)
    set_seed(cfg.train.seed, cfg.train.deterministic)
    device = pick_device(cfg.train.device)

    run_name = cfg.train.run_name or f"{cfg.model.name}"
    print(f"=== run '{run_name}' on {device} ===")

    # --- data -------------------------------------------------------------
    train_names, val_names = split_filenames(
        cfg.data.gt_dir, cfg.data.val_fraction, cfg.train.seed)
    preview = ", ".join(val_names[:8]) + (" ..." if len(val_names) > 8 else "")
    print(f"train images: {len(train_names)} | val images: {len(val_names)} -> [{preview}]")

    train_set = RestorationDataset(
        cfg.data.gt_dir, cfg.data.lr_dir, train_names,
        patch_size=cfg.data.patch_size, scale=cfg.data.scale,
        synthetic_prob=cfg.data.synthetic_prob, augment=True,
        repeat=cfg.data.repeat_per_epoch)
    # Validation: whole images, real NoisyLR only, no augmentation. This is the
    # number that decides which checkpoint gets submitted, so it must match
    # test conditions exactly.
    val_set = RestorationDataset(
        cfg.data.gt_dir, cfg.data.lr_dir, val_names,
        patch_size=0, scale=cfg.data.scale, synthetic_prob=0.0, augment=False)

    train_loader = DataLoader(train_set, batch_size=cfg.train.batch_size, shuffle=True,
                              num_workers=cfg.train.num_workers, pin_memory=(device == "cuda"),
                              drop_last=False, persistent_workers=cfg.train.num_workers > 0)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=0)

    # --- model ------------------------------------------------------------
    model_kwargs = {k: v for k, v in cfg.model.items() if k != "name"}
    model = build_model(cfg.model.name, scale=cfg.data.scale, **model_kwargs).to(device)
    print(f"model: {cfg.model.name} | trainable parameters: {count_parameters(model):,}")

    criterion = CombinedLoss(cfg.train.ssim_weight, cfg.train.get("fft_weight", 0.0))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr,
                                  weight_decay=cfg.train.weight_decay, betas=(0.9, 0.99))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.train.epochs, eta_min=cfg.train.lr * 0.01)

    # Mixed precision: ~2x faster on any modern NVIDIA GPU, no accuracy loss here.
    use_amp = bool(cfg.train.amp) and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch, best_psnr = 1, -float("inf")
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        if ckpt.get("optimizer_state"):
            optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = ckpt["epoch"] + 1
        best_psnr = ckpt.get("best_metric", -float("inf"))
        print(f"resumed from {args.resume} at epoch {start_epoch}")

    os.makedirs(cfg.train.weights_dir, exist_ok=True)
    logger = CSVLogger(os.path.join(cfg.train.results_dir, f"{run_name}_log.csv"),
                       ["epoch", "train_loss", "val_psnr", "val_ssim", "lr", "seconds"])

    # --- training loop ----------------------------------------------------
    for epoch in range(start_epoch, cfg.train.epochs + 1):
        t0 = time.time()
        loss_meter = AverageMeter()

        for lr_img, gt_img in train_loader:
            lr_img = lr_img.to(device, non_blocking=True)
            gt_img = gt_img.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = criterion(model(lr_img), gt_img)

            scaler.scale(loss).backward()
            if cfg.train.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            loss_meter.update(loss.item(), lr_img.size(0))

        scheduler.step()

        val_psnr, val_ssim = (float("nan"), float("nan"))
        if epoch % cfg.train.val_every == 0 or epoch == cfg.train.epochs:
            val_psnr, val_ssim = validate(model, val_loader, device)
            if val_psnr > best_psnr:
                best_psnr = val_psnr
                save_checkpoint(os.path.join(cfg.train.weights_dir, f"{run_name}_best.pt"),
                                model, cfg, epoch, best_psnr, optimizer)

        elapsed = time.time() - t0
        current_lr = optimizer.param_groups[0]["lr"]
        logger.log({"epoch": epoch, "train_loss": f"{loss_meter.avg:.6f}",
                    "val_psnr": f"{val_psnr:.4f}", "val_ssim": f"{val_ssim:.4f}",
                    "lr": f"{current_lr:.2e}", "seconds": f"{elapsed:.1f}"})

        if epoch % cfg.train.print_every == 0 or epoch == 1:
            print(f"epoch {epoch:4d}/{cfg.train.epochs}  loss {loss_meter.avg:.5f}  "
                  f"val PSNR {val_psnr:6.2f} dB  SSIM {val_ssim:.4f}  "
                  f"lr {current_lr:.2e}  {elapsed:.1f}s")

    save_checkpoint(os.path.join(cfg.train.weights_dir, f"{run_name}_last.pt"),
                    model, cfg, cfg.train.epochs, best_psnr, optimizer)
    print(f"\ndone. best val PSNR = {best_psnr:.2f} dB")
    print(f"best checkpoint: {os.path.join(cfg.train.weights_dir, run_name + '_best.pt')}")


if __name__ == "__main__":
    main()
