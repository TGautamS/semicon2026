import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataset import list_images, load_image, split_filenames   # noqa: E402
from src.metrics import psnr, ssim, try_build_lpips                 # noqa: E402
from src.models import build_model, count_parameters               # noqa: E402
from src.utils import (crop_to_size, load_checkpoint, load_config,  # noqa: E402
                       pad_to_multiple, pick_device)

PARAM_FREE = ("nearest", "bilinear", "bicubic")


def build_restorer(method, device, scale_default, fp16):
    """Return (restore_fn, scale, params, label).

    restore_fn maps a (B,1,H,W) tensor (on any device) to a restored, clipped
    (B,1,H*scale,W*scale) tensor on `device`.
    """
    if method in PARAM_FREE:
        @torch.no_grad()
        def fn(batch):
            batch = batch.to(device, non_blocking=True)
            kwargs = {} if method == "nearest" else {"align_corners": False}
            return F.interpolate(batch, scale_factor=scale_default, mode=method, **kwargs).clamp(0, 1)
        return fn, scale_default, None, method

    # otherwise a checkpoint path
    ckpt = load_checkpoint(method, map_location="cpu")
    cfg = dict(ckpt["model_cfg"])
    name = cfg.pop("name")
    scale = ckpt.get("scale", 2)
    model = build_model(name, scale=scale, **cfg)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    if hasattr(model, "fuse"):       # fold re-parameterizable branches (SPARC-Net)
        model.fuse()
    if device == "cuda":
        model = model.to(memory_format=torch.channels_last)

    @torch.no_grad()
    def fn(batch):
        batch = batch.to(device, non_blocking=True)
        if device == "cuda":
            batch = batch.contiguous(memory_format=torch.channels_last)
        padded, size = pad_to_multiple(batch, 8)
        with torch.amp.autocast("cuda", enabled=fp16 and device == "cuda"):
            out = model(padded)
        return crop_to_size(out.float(), size, scale).clamp(0, 1)

    label = f"{name} ({os.path.basename(method)})"
    return fn, scale, count_parameters(model), label


def measure_accuracy(fn, val_names, gt_dir, lr_dir, device, lpips_fn):
    p_sum = s_sum = l_sum = 0.0
    for name in val_names:
        lr = torch.from_numpy(np.ascontiguousarray(load_image(os.path.join(lr_dir, name))))[None, None]
        gt = torch.from_numpy(np.ascontiguousarray(load_image(os.path.join(gt_dir, name))))[None, None].to(device)
        out = fn(lr)
        p_sum += psnr(out, gt).item()
        s_sum += ssim(out, gt).item()
        if lpips_fn is not None:
            l_sum += lpips_fn(out, gt).item()
    n = len(val_names)
    return p_sum / n, s_sum / n, (l_sum / n if lpips_fn is not None else float("nan"))


def measure_latency(fn, input_dir, device, batch_size, max_images):
    """Steady-state ms/image over the folder (RAM->device->restore->host)."""
    names = list_images(input_dir)[:max_images]
    imgs = [load_image(os.path.join(input_dir, n)) for n in names]
    batches = []
    for i in range(0, len(imgs), batch_size):
        arr = np.stack(imgs[i:i + batch_size])[:, None]     # (B,1,H,W)
        batches.append(torch.from_numpy(np.ascontiguousarray(arr)))

    fn(batches[0])                                          # warm-up (not timed)
    if device == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    n = 0
    for b in batches:
        out = fn(b).cpu()                                  # include device->host copy
        n += b.shape[0]
    if device == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return dt / n * 1000.0, n / dt


def main():
    ap = argparse.ArgumentParser(description="Compare methods in one table.")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--methods", nargs="+", required=True,
                    help="Any mix of: nearest bilinear bicubic <checkpoint.pt> ...")
    ap.add_argument("--latency_dir", default=None,
                    help="Folder to time on (defaults to the config's NoisyLR dir).")
    ap.add_argument("--max_images", type=int, default=200, help="Cap images used for timing.")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no_lpips", action="store_true")
    ap.add_argument("--fp16", action="store_true", default=True)
    ap.add_argument("--fp32", dest="fp16", action="store_false")
    ap.add_argument("--out", default=None,
                    help="Write the table to <out>.md and <out>.csv (e.g. results/benchmark).")
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = pick_device(args.device)
    gt_dir, lr_dir, scale = cfg.data.gt_dir, cfg.data.lr_dir, cfg.data.scale
    latency_dir = args.latency_dir or lr_dir

    _, val_names = split_filenames(gt_dir, cfg.data.val_fraction, cfg.train.seed)
    lpips_fn = None if args.no_lpips else try_build_lpips(device)
    print(f"device={device}  val images={len(val_names)}  timing on '{latency_dir}' "
          f"(<= {args.max_images} imgs, batch {args.batch_size})\n")

    rows = []
    for method in args.methods:
        fn, sc, params, label = build_restorer(method, device, scale, args.fp16)
        p, s, l = measure_accuracy(fn, val_names, gt_dir, lr_dir, device, lpips_fn)
        ms, ips = measure_latency(fn, latency_dir, device, args.batch_size, args.max_images)
        rows.append((label, params, p, s, l, ms, ips))
        print(f"  done: {label}")

    # ---- Markdown table ----
    header = "| Method | Params | PSNR (dB) | SSIM | LPIPS | ms/img | img/s |"
    sep = "|---|---|---|---|---|---|---|"
    lines = [header, sep]
    for label, params, p, s, l, ms, ips in rows:
        pstr = "-" if params is None else f"{params:,}"
        lstr = "n/a" if np.isnan(l) else f"{l:.4f}"
        lines.append(f"| {label} | {pstr} | {p:.2f} | {s:.4f} | {lstr} | {ms:.2f} | {ips:.1f} |")

    print("\n" + "\n".join(lines))
    print("\nHigher PSNR/SSIM and img/s are better; lower LPIPS and ms/img are better.")
    print("ms/img is steady-state GPU processing (excludes one-time model load & disk save).")

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out + ".md", "w") as fh:
            fh.write("\n".join(lines) + "\n")
        with open(args.out + ".csv", "w") as fh:
            fh.write("method,params,psnr_db,ssim,lpips,ms_per_img,img_per_s\n")
            for label, params, p, s, l, ms, ips in rows:
                pstr = "" if params is None else params
                lstr = "" if np.isnan(l) else f"{l:.4f}"
                fh.write(f'"{label}",{pstr},{p:.4f},{s:.4f},{lstr},{ms:.3f},{ips:.2f}\n')
        print(f"\nwrote {args.out}.md and {args.out}.csv")


if __name__ == "__main__":
    main()
