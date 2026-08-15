import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataset import list_images, load_image, split_filenames  # noqa: E402
from src.metrics import psnr, ssim                                 # noqa: E402
from src.models import build_model                                 # noqa: E402
from src.utils import (crop_to_size, load_checkpoint, load_config,  # noqa: E402
                       pad_to_multiple, pick_device)

LABEL_H = 18          # height of the little label strip above each image
TITLE_H = 22          # height of the title bar across the top of a panel
GAP = 4               # pixels between columns
BG = (24, 24, 24)     # dark strip background
FG = (235, 235, 235)  # light text


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def load_model(weights_path, device):
    ckpt = load_checkpoint(weights_path, map_location="cpu")
    cfg = dict(ckpt["model_cfg"])
    name = cfg.pop("name")
    scale = ckpt.get("scale", 2)
    model = build_model(name, scale=scale, **cfg)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    print(f"loaded '{name}' (scale x{scale}) from {weights_path}")
    return model, scale


@torch.no_grad()
def restore(model, lr_arr, scale, device):
    """Run the model on one 2-D array, returning a clipped 2-D array."""
    x = torch.from_numpy(np.ascontiguousarray(lr_arr))[None, None].to(device)
    x, size = pad_to_multiple(x, 8)
    out = crop_to_size(model(x).float(), size, scale)
    return out.clamp(0, 1)[0, 0].cpu().numpy()


def bicubic_up(lr_arr, scale):
    """Same baseline used in evaluate.py -- the 'no model' reference column."""
    x = torch.from_numpy(np.ascontiguousarray(lr_arr))[None, None]
    up = F.interpolate(x, scale_factor=scale, mode="bicubic", align_corners=False)
    return up.clamp(0, 1)[0, 0].numpy()


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

def to_rgb(arr):
    """2-D float array in [0,1] -> RGB PIL image (grayscale shown as gray)."""
    a = (np.clip(arr, 0, 1) * 255).round().astype(np.uint8)
    return Image.fromarray(a, mode="L").convert("RGB")


def column(arr, label):
    """One image with a text label strip above it."""
    img = to_rgb(arr)
    w, h = img.size
    canvas = Image.new("RGB", (w, h + LABEL_H), BG)
    ImageDraw.Draw(canvas).text((4, 4), label, fill=FG)
    canvas.paste(img, (0, LABEL_H))
    return canvas


def panel(columns, title):
    """Stack labelled columns side by side under a title bar."""
    total_w = sum(c.width for c in columns) + GAP * (len(columns) - 1)
    body_h = max(c.height for c in columns)
    out = Image.new("RGB", (total_w, body_h + TITLE_H), BG)
    ImageDraw.Draw(out).text((6, 5), title, fill=FG)
    x = 0
    for c in columns:
        out.paste(c, (x, TITLE_H))
        x += c.width + GAP
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Save restoration comparison panels.")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--split", default=None, choices=["val", "train", "all"],
                    help="Visualise this split (needs ground truth).")
    ap.add_argument("--input_dir", default=None,
                    help="Visualise a GT-less folder (e.g. the test set).")
    ap.add_argument("--gt_dir", default=None, help="Override GT folder (defaults to config).")
    ap.add_argument("--lr_dir", default=None, help="Override NoisyLR folder (defaults to config).")
    ap.add_argument("--out", default="results/viz", help="Output folder for PNGs.")
    ap.add_argument("--num", type=int, default=6, help="How many best/worst panels to save.")
    ap.add_argument("--max_test", type=int, default=12, help="Max panels in GT-less mode.")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    if not args.split and not args.input_dir:
        ap.error("give either --split (with GT) or --input_dir (without GT)")

    cfg = load_config(args.config)
    device = pick_device(args.device)
    scale = cfg.data.scale
    os.makedirs(args.out, exist_ok=True)
    model, model_scale = load_model(args.weights, device)

    # ---------------------------------------------------- GT-less mode (test)
    if args.input_dir:
        names = list_images(args.input_dir)[: args.max_test]
        print(f"visualising {len(names)} images from {args.input_dir}")
        for name in names:
            lr = load_image(os.path.join(args.input_dir, name))
            out = restore(model, lr, model_scale, device)
            cols = [column(bicubic_up(lr, scale), "NoisyLR (bicubic x2)"),
                    column(out, "Restored")]
            panel(cols, name).save(os.path.join(args.out, f"test_{os.path.splitext(name)[0]}.png"))
        print(f"saved {len(names)} panels -> {args.out}")
        return

    # ---------------------------------------------------- GT mode (val/train)
    gt_dir = args.gt_dir or cfg.data.gt_dir
    lr_dir = args.lr_dir or cfg.data.lr_dir
    train_names, val_names = split_filenames(gt_dir, cfg.data.val_fraction, cfg.train.seed)
    names = {"val": val_names, "train": train_names,
             "all": sorted(train_names + val_names)}[args.split]
    print(f"scoring {len(names)} '{args.split}' images to rank best/worst ...")

    # Score every image so we can pick genuine successes and failures.
    records = []
    for name in names:
        lr = load_image(os.path.join(lr_dir, name))
        gt = load_image(os.path.join(gt_dir, name))
        out = restore(model, lr, model_scale, device)
        gt_t = torch.from_numpy(gt)[None, None]
        out_t = torch.from_numpy(out)[None, None]
        p = psnr(out_t, gt_t).item()
        s = ssim(out_t, gt_t).item()
        records.append((name, p, s, lr, out, gt))

    records.sort(key=lambda r: r[1])                 # ascending PSNR
    worst = records[: args.num]
    best = records[-args.num:][::-1]

    def save(group, tag):
        for rank, (name, p, s, lr, out, gt) in enumerate(group, 1):
            cols = [column(bicubic_up(lr, scale), "NoisyLR (bicubic x2)"),
                    column(out, "Restored"),
                    column(gt, "Ground truth")]
            title = f"{tag} #{rank}  {name}   PSNR {p:.2f} dB   SSIM {s:.3f}"
            panel(cols, title).save(
                os.path.join(args.out, f"{tag}_{rank:02d}_{os.path.splitext(name)[0]}.png"))

    save(best, "best")
    save(worst, "worst")

    print(f"\nsaved {len(best)} best + {len(worst)} worst panels -> {args.out}")
    print("\nfailure cases (lowest PSNR) -- good candidates for the 'limitations' slide:")
    for name, p, s, *_ in worst:
        print(f"  {name}   PSNR {p:6.2f} dB   SSIM {s:.3f}")
    print("\nbest cases (highest PSNR):")
    for name, p, s, *_ in best:
        print(f"  {name}   PSNR {p:6.2f} dB   SSIM {s:.3f}")


if __name__ == "__main__":
    main()
