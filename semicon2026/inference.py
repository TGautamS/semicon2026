import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.dataset import InferenceDataset, load_image, save_image, list_images
from src.models import build_model
from src.utils import crop_to_size, load_checkpoint, pad_to_multiple, pick_device

DEFAULT_WEIGHTS = "weights/model_best.pt"


def load_model(weights_path, device, channels_last=True, compile_model=False):
    """Rebuild the architecture from the checkpoint and load the weights.

    The checkpoint stores its own model config, so you never have to tell this
    script which architecture the .pt file contains.
    """
    ckpt = load_checkpoint(weights_path, map_location="cpu")
    model_cfg = dict(ckpt["model_cfg"])
    name = model_cfg.pop("name")
    scale = ckpt.get("scale", 2)

    model = build_model(name, scale=scale, **model_cfg)
    model.load_state_dict(ckpt["model_state"])
    model = model.to(device).eval()

    # Structural re-parameterization: SPARC-Net trains with extra
    # parallel conv branches and fold them into a single kernel here. Same
    # output, fewer operations. No-op for models without a .fuse().
    if hasattr(model, "fuse"):
        n_fused = model.fuse()
        if n_fused:
            print(f"fused {n_fused} re-parameterizable convs for inference")

    if channels_last and device == "cuda":
        # NHWC memory layout lets cuDNN/TensorCores run convolutions faster.
        model = model.to(memory_format=torch.channels_last)
    if compile_model:
        # Fuses kernels; costs ~30-60s of warmup but speeds up the steady state.
        model = torch.compile(model, mode="max-autotune")

    print(f"loaded '{name}' (scale x{scale}) from {weights_path}")
    return model, scale


@torch.no_grad()
def restore_batch(model, batch, scale, device, use_amp, pad_multiple, channels_last):
    """One forward pass, with the padding/clipping the pipeline needs.

    Padding: encoder-decoder models need sizes divisible by 4 (or more). We
    reflect-pad, run, then crop back so any input size works.
    Clipping: GT is in [0,1] and KLA does not clip for us.
    """
    batch = batch.to(device, non_blocking=True)
    if channels_last and device == "cuda":
        batch = batch.contiguous(memory_format=torch.channels_last)

    padded, original_size = pad_to_multiple(batch, pad_multiple)
    with torch.amp.autocast("cuda", enabled=use_amp and device == "cuda"):
        out = model(padded)

    out = crop_to_size(out.float(), original_size, scale)
    return out.clamp(0.0, 1.0)


@torch.no_grad()
def restore_tta(restore_fn, batch, num_transforms):
    """Self-ensemble: restore several flipped/rotated copies and average.

    Flips and 90-degree rotations commute with the x2 upscale, so each output
    can be mapped back exactly and averaged. Averaging cancels independent
    errors and typically gains 0.1-0.3 dB for free accuracy-wise -- but it
    costs num_transforms times the compute, so it is off by default.

    num_transforms: 1 = off, 4 = flips only, 8 = full dihedral group.
    """
    outputs = []
    for i in range(num_transforms):
        k, flip = i % 4, i >= 4
        x = torch.rot90(batch, k, dims=(-2, -1))
        if flip:
            x = torch.flip(x, dims=(-1,))
        y = restore_fn(x)
        if flip:
            y = torch.flip(y, dims=(-1,))
        outputs.append(torch.rot90(y, -k, dims=(-2, -1)))
    return torch.stack(outputs).mean(dim=0)


@torch.no_grad()
def restore_interpolate(batch, scale, device, mode):
    """Parameter-free upscaling (nearest / bilinear / bicubic).

    Used to time the classic baselines through the EXACT same pipeline as the
    model, so their latency/throughput numbers are directly comparable. No
    weights, no padding needed -- interpolation handles any input size.
    """
    batch = batch.to(device, non_blocking=True)
    kwargs = {} if mode == "nearest" else {"align_corners": False}
    out = F.interpolate(batch, scale_factor=scale, mode=mode, **kwargs)
    return out.clamp(0.0, 1.0)


def main():
    parser = argparse.ArgumentParser(description="Restore degraded images.")
    parser.add_argument("--input_dir", required=True, help="Folder of degraded (NoisyLR) images.")
    parser.add_argument("--output_dir", required=True, help="Folder to write restored images into.")
    parser.add_argument("--method", default="model",
                        choices=["model", "bicubic", "bilinear", "nearest"],
                        help="'model' uses --weights; the others are parameter-free baselines.")
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS, help="Model checkpoint (.pt).")
    parser.add_argument("--scale", type=int, default=2,
                        help="Upscale factor for the parameter-free methods (model gets it from the checkpoint).")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--fp16", action="store_true", default=True,
                        help="Half precision on GPU (default: on).")
    parser.add_argument("--fp32", dest="fp16", action="store_false",
                        help="Disable half precision.")
    parser.add_argument("--compile", action="store_true",
                        help="torch.compile the model (slow first batch, faster afterwards).")
    parser.add_argument("--num_workers", type=int, default=4, help="Data-loading worker processes.")
    parser.add_argument("--pad_multiple", type=int, default=8)
    parser.add_argument("--tta", type=int, default=1, choices=[1, 4, 8],
                        help="Self-ensemble: 1=off, 4=flips, 8=full. Costs Nx compute.")
    args = parser.parse_args()

    # --- START THE CLOCK: everything below counts as end-to-end runtime -----
    t_start = time.perf_counter()

    device = pick_device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)

    # Build one restore function, whether it's a trained model or a baseline.
    if args.method == "model":
        model, scale = load_model(args.weights, device, compile_model=args.compile)

        def _single(batch):
            return restore_batch(model, batch, scale, device, args.fp16,
                                 args.pad_multiple, channels_last=True)

        if args.tta > 1:
            print(f"test-time augmentation: averaging {args.tta} transforms "
                  f"({args.tta}x compute)")

            def restore_fn(batch):
                return restore_tta(_single, batch, args.tta)
        else:
            restore_fn = _single
    else:
        scale = args.scale
        print(f"method = {args.method} upscaling (parameter-free baseline, no weights), scale x{scale}")

        def restore_fn(batch):
            return restore_interpolate(batch, scale, device, args.method)

    names = list_images(args.input_dir)
    if not names:
        raise SystemExit(f"No images found in {args.input_dir}")

    # Batching requires equal shapes. Check once; fall back to per-image if the
    # folder is mixed (e.g. 256x256 and 512x512 together, which the statement
    # says is possible).
    shapes = {load_image(os.path.join(args.input_dir, n)).shape for n in names[: min(16, len(names))]}
    uniform = len(shapes) == 1

    num_done = 0
    if uniform:
        loader = DataLoader(InferenceDataset(args.input_dir), batch_size=args.batch_size,
                            shuffle=False, num_workers=args.num_workers,
                            pin_memory=(device == "cuda"))
        for batch, batch_names in loader:
            out = restore_fn(batch).cpu().numpy()
            for i, name in enumerate(batch_names):
                save_image(os.path.join(args.output_dir, name), out[i, 0])
            num_done += len(batch_names)
    else:
        print("mixed input sizes detected -> processing one image at a time")
        for name in names:
            arr = load_image(os.path.join(args.input_dir, name))
            tensor = torch.from_numpy(np.ascontiguousarray(arr))[None, None]
            out = restore_fn(tensor)
            save_image(os.path.join(args.output_dir, name), out[0, 0].cpu().numpy())
            num_done += 1

    if device == "cuda":
        torch.cuda.synchronize()      # otherwise the timing lies
    elapsed = time.perf_counter() - t_start
    # --- STOP THE CLOCK ----------------------------------------------------

    print(f"\nrestored {num_done} images -> {args.output_dir}")
    print(f"end-to-end runtime : {elapsed:.3f} s  (includes model load, I/O, transfers, saving)")
    print(f"per image          : {elapsed / max(num_done, 1) * 1000:.2f} ms")
    print(f"throughput         : {num_done / elapsed:.2f} images/s")
    print(f"method={args.method}  device={device}  batch_size={args.batch_size}  "
          f"fp16={args.fp16}  torch={torch.__version__}")


if __name__ == "__main__":
    main()
