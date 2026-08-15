import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F

from src.dataset import list_images, load_image, split_filenames
from src.metrics import psnr, ssim, try_build_lpips
from src.utils import (AverageMeter, crop_to_size, load_config, pad_to_multiple,
                       pick_device)
from inference import load_model, restore_batch


def to_tensor(arr, device):
    return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))[None, None].to(device)


def interp_baseline(lr, scale, mode="bicubic"):
    """A parameter-free upscale (nearest / bilinear / bicubic). The reference
    any trained model must beat. Note: on noisy inputs bilinear often beats
    bicubic (it smooths noise), and nearest is the weakest -- a useful 'floor'."""
    kwargs = {} if mode == "nearest" else {"align_corners": False}
    return F.interpolate(lr, scale_factor=scale, mode=mode, **kwargs).clamp(0, 1)


def score(pairs, predict_fn, lpips_fn, device, label):
    """Run `predict_fn` over (lr, gt) pairs and average the three metrics."""
    p, s, l = AverageMeter(), AverageMeter(), AverageMeter()
    for lr, gt in pairs:
        pred = predict_fn(lr).clamp(0, 1)
        p.update(psnr(pred, gt).item())
        s.update(ssim(pred, gt).item())
        if lpips_fn is not None:
            l.update(lpips_fn(pred, gt).item())

    lpips_str = f"{l.avg:.4f}" if lpips_fn is not None else "n/a"
    print(f"{label:22s}  PSNR {p.avg:6.2f} dB   SSIM {s.avg:.4f}   LPIPS {lpips_str}")
    return {"psnr": p.avg, "ssim": s.avg, "lpips": l.avg if lpips_fn else float("nan")}


def main():
    parser = argparse.ArgumentParser(description="Compute PSNR / SSIM / LPIPS.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--weights", default=None, help="Checkpoint to evaluate.")
    parser.add_argument("--pred_dir", default=None, help="Pre-computed restored images.")
    parser.add_argument("--gt_dir", default=None, help="Ground-truth folder (defaults to config).")
    parser.add_argument("--lr_dir", default=None, help="NoisyLR folder (defaults to config).")
    parser.add_argument("--split", default="val", choices=["val", "train", "all"])
    parser.add_argument("--baseline", default="bicubic",
                        choices=["bicubic", "bilinear", "nearest"],
                        help="Which parameter-free baseline to show alongside the model.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no_lpips", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = pick_device(args.device)
    gt_dir = args.gt_dir or cfg.data.gt_dir
    lr_dir = args.lr_dir or cfg.data.lr_dir
    scale = cfg.data.scale

    lpips_fn = None if args.no_lpips else try_build_lpips(device)

    # ---------------------------------------------------------------- mode 1
    if args.pred_dir:
        names = list_images(args.pred_dir)
        print(f"scoring {len(names)} images in {args.pred_dir}\n")
        pairs = [(to_tensor(load_image(os.path.join(args.pred_dir, n)), device),
                  to_tensor(load_image(os.path.join(gt_dir, n)), device)) for n in names]
        score(pairs, lambda pred: pred, lpips_fn, device, "submitted output")
        return

    # ---------------------------------------------------------------- mode 2
    train_names, val_names = split_filenames(gt_dir, cfg.data.val_fraction, cfg.train.seed)
    names = {"val": val_names, "train": train_names,
             "all": sorted(train_names + val_names)}[args.split]
    print(f"split='{args.split}'  ({len(names)} images): {names}\n")

    pairs = [(to_tensor(load_image(os.path.join(lr_dir, n)), device),
              to_tensor(load_image(os.path.join(gt_dir, n)), device)) for n in names]

    score(pairs, lambda lr: interp_baseline(lr, scale, args.baseline), lpips_fn, device,
          f"{args.baseline} (baseline)")

    if args.weights:
        model, model_scale = load_model(args.weights, device, channels_last=False)

        @torch.no_grad()
        def predict(lr):
            padded, size = pad_to_multiple(lr, 8)
            return crop_to_size(model(padded).float(), size, model_scale)

        score(pairs, predict, lpips_fn, device, os.path.basename(args.weights))
    else:
        print("\n(pass --weights weights/<run>_best.pt to also score a trained model)")


if __name__ == "__main__":
    main()
