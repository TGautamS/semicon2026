import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataset import list_images, load_image                     # noqa: E402
from src.degrade import area_downsample, degrade, estimate_noise_params  # noqa: E402


def simple_psnr(a, b):
    mse = np.mean((np.clip(a, 0, 1) - np.clip(b, 0, 1)) ** 2)
    return 10 * np.log10(1.0 / max(mse, 1e-12))


def bicubic_up(img, scale=2):
    """Upscale without torch/PIL -- bilinear on a coordinate grid is close
    enough for a quick reference number."""
    h, w = img.shape
    yi = np.clip((np.arange(h * scale) + 0.5) / scale - 0.5, 0, h - 1)
    xi = np.clip((np.arange(w * scale) + 0.5) / scale - 0.5, 0, w - 1)
    y0, x0 = np.floor(yi).astype(int), np.floor(xi).astype(int)
    y1, x1 = np.minimum(y0 + 1, h - 1), np.minimum(x0 + 1, w - 1)
    wy, wx = (yi - y0)[:, None], (xi - x0)[None, :]
    return ((img[y0][:, x0] * (1 - wy) + img[y1][:, x0] * wy) * (1 - wx) +
            (img[y0][:, x1] * (1 - wy) + img[y1][:, x1] * wy) * wx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt_dir", default="data/train/GT")
    ap.add_argument("--lr_dir", default="data/train/NoisyLR")
    ap.add_argument("--scale", type=int, default=2)
    ap.add_argument("--save_png", default=None,
                    help="Also write GT / NoisyLR / synthetic PNG previews here.")
    args = ap.parse_args()

    names = list_images(args.gt_dir)
    print(f"found {len(names)} ground-truth images in {args.gt_dir}\n")

    speckles, gausses, base_psnrs = [], [], []

    for name in names:
        gt = load_image(os.path.join(args.gt_dir, name))
        lr_path = os.path.join(args.lr_dir, name)
        has_lr = os.path.exists(lr_path)

        print(f"--- {name} ---")
        print(f"  GT      shape={gt.shape} range=[{gt.min():.4f}, {gt.max():.4f}] "
              f"mean={gt.mean():.4f}")

        if not has_lr:
            print("  NoisyLR missing (GT-only image -- usable as synthetic training data)\n")
            continue

        lr = load_image(lr_path)
        print(f"  NoisyLR shape={lr.shape} range=[{lr.min():.4f}, {lr.max():.4f}] "
              f"mean={lr.mean():.4f}"
              f"{'   <-- outside [0,1], as documented' if lr.min() < 0 or lr.max() > 1 else ''}")

        sg, ss = estimate_noise_params(gt, lr, args.scale)
        gausses.append(sg)
        speckles.append(ss)
        print(f"  fitted noise: speckle sigma={ss:.4f}   gaussian sigma={sg:.4f}")

        base = simple_psnr(bicubic_up(lr, args.scale), gt)
        base_psnrs.append(base)
        print(f"  bilinear-upscale PSNR = {base:.2f} dB   (the number your model must beat)")

        clean_lr = area_downsample(gt, args.scale)
        print(f"  residual after area-downsample: std={np.std(lr - clean_lr):.4f}\n")

    if speckles:
        # A few images are too flat (e.g. almost all background) for the noise
        # fit to run -- those come back as nan. Use nan-aware stats so one such
        # image does not poison the whole average, and report how many.
        speckles = np.asarray(speckles)
        gausses = np.asarray(gausses)
        n_fit = int(np.sum(~np.isnan(speckles)))
        n_skipped = len(speckles) - n_fit

        print("=" * 68)
        print(f"speckle sigma : mean {np.nanmean(speckles):.4f}  "
              f"range [{np.nanmin(speckles):.4f}, {np.nanmax(speckles):.4f}]")
        print(f"gauss   sigma : mean {np.nanmean(gausses):.4f}  "
              f"range [{np.nanmin(gausses):.4f}, {np.nanmax(gausses):.4f}]")
        print(f"baseline PSNR : mean {np.mean(base_psnrs):.2f} dB")
        print(f"fit stats     : {n_fit} images fitted, {n_skipped} too flat to fit "
              f"(these are fine -- just very uniform images)")

        # Percentiles are the number to trust: the min/max above are dominated
        # by a few near-uniform images whose fit is unstable. p5-p95 is the real
        # spread, and what src/degrade.py's ranges should cover.
        sp = speckles[~np.isnan(speckles)]
        gs = gausses[~np.isnan(gausses)]
        if sp.size:
            print(f"speckle p5/p50/p95 : {np.percentile(sp, 5):.4f} / "
                  f"{np.percentile(sp, 50):.4f} / {np.percentile(sp, 95):.4f}")
            print(f"gauss   p5/p50/p95 : {np.percentile(gs, 5):.4f} / "
                  f"{np.percentile(gs, 50):.4f} / {np.percentile(gs, 95):.4f}")

        print("\nThe p5-p95 spread above is what src/degrade.py's SIGMA ranges should cover.")
        print("Update SPECKLE_SIGMA_RANGE / GAUSS_SIGMA_RANGE there if they drift.")

    if args.save_png:
        try:
            import imageio.v3 as iio
        except ImportError:
            print("\n--save_png needs imageio:  pip install imageio")
            return
        os.makedirs(args.save_png, exist_ok=True)
        for name in names[:8]:
            stem = os.path.splitext(name)[0]
            gt = load_image(os.path.join(args.gt_dir, name))
            iio.imwrite(os.path.join(args.save_png, f"{stem}_gt.png"),
                        (np.clip(gt, 0, 1) * 255).astype(np.uint8))
            lr_path = os.path.join(args.lr_dir, name)
            if os.path.exists(lr_path):
                lr = load_image(lr_path)
                iio.imwrite(os.path.join(args.save_png, f"{stem}_noisylr.png"),
                            (np.clip(lr, 0, 1) * 255).astype(np.uint8))
            synth = degrade(gt, args.scale, rng=np.random.default_rng(0))
            iio.imwrite(os.path.join(args.save_png, f"{stem}_synthetic.png"),
                        (np.clip(synth, 0, 1) * 255).astype(np.uint8))
        print(f"\nPNG previews written to {args.save_png}")
        print("Compare *_noisylr.png with *_synthetic.png -- they should look alike.")


if __name__ == "__main__":
    main()
