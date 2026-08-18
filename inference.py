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

  
    if hasattr(model, "fuse"):
        n_fused = model.fuse()
        if n_fused:
            print(f"fused {n_fused} re-parameterizable convs for inference")

    if channels_last and device == "cuda":
        # NHWC memory layout lets cuDNN/TensorCores run convolutions faster.
        model = model.to(memory_format=torch.channels_last)

    if compile_model:
        # Fuses kernels; costs warmup time but speeds up steady-state inference.
        model = torch.compile(model, mode="max-autotune")

    print(f"loaded '{name}' (scale x{scale}) from {weights_path}")
    return model, scale


def sanitize_output(out):
    """Guarantee valid KLA output values.

    NaN     -> 0
    +Inf    -> 1
    -Inf    -> 0
    Values are then clipped to [0,1].
    """
    out = torch.nan_to_num(
        out,
        nan=0.0,
        posinf=1.0,
        neginf=0.0
    )
    return out.clamp(0.0, 1.0)


@torch.no_grad()
def restore_batch(model, batch, scale, device, use_amp,
                  pad_multiple, channels_last):
    """One forward pass, with the padding/clipping the pipeline needs.

    Padding: encoder-decoder models need sizes divisible by 4 (or more).
    We reflect-pad, run, then crop back so any input size works.

    Output:
        grayscale tensor of shape (B, 1, H*scale, W*scale)
        with finite values inside [0,1].
    """
    batch = batch.to(device, non_blocking=True)

    if channels_last and device == "cuda":
        batch = batch.contiguous(memory_format=torch.channels_last)

    padded, original_size = pad_to_multiple(batch, pad_multiple)

    with torch.amp.autocast(
        "cuda",
        enabled=use_amp and device == "cuda"
    ):
        out = model(padded)

    # Restore exactly the required target dimensions.
    out = crop_to_size(out.float(), original_size, scale)

    # KLA requires finite values inside [0,1].
    return sanitize_output(out)


@torch.no_grad()
def restore_tta(restore_fn, batch, num_transforms):
    """Self-ensemble: restore several flipped/rotated copies and average.

    Flips and 90-degree rotations commute with the x2 upscale, so each output
    can be mapped back exactly and averaged.

    num_transforms:
        1 = off
        4 = rotations/flips
        8 = full dihedral group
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

        outputs.append(
            torch.rot90(y, -k, dims=(-2, -1))
        )

    out = torch.stack(outputs).mean(dim=0)

    return sanitize_output(out)


@torch.no_grad()
def restore_interpolate(batch, scale, device, mode):
    """Parameter-free upscaling (nearest / bilinear / bicubic).

    Used to time the classical baselines through the same pipeline.
    """
    batch = batch.to(device, non_blocking=True)

    kwargs = {} if mode == "nearest" else {"align_corners": False}

    out = F.interpolate(
        batch,
        scale_factor=scale,
        mode=mode,
        **kwargs
    )

    return sanitize_output(out)


def main():
    parser = argparse.ArgumentParser(
        description="Restore degraded .npy images."
    )

    parser.add_argument(
        "--input_dir",
        required=True,
        help="Folder containing degraded NoisyLR .npy files."
    )

    parser.add_argument(
        "--output_dir",
        required=True,
        help="Folder to write restored .npy files."
    )

    parser.add_argument(
        "--method",
        default="model",
        choices=["model", "bicubic", "bilinear", "nearest"],
        help="'model' uses --weights; others are parameter-free baselines."
    )

    parser.add_argument(
        "--weights",
        default=DEFAULT_WEIGHTS,
        help="Model checkpoint (.pt)."
    )

    parser.add_argument(
        "--scale",
        type=int,
        default=2,
        help="Upscale factor for parameter-free methods. "
             "The trained model gets scale from its checkpoint."
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=8
    )

    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "cpu"]
    )

    parser.add_argument(
        "--fp16",
        action="store_true",
        default=True,
        help="Half precision on GPU (default: on)."
    )

    parser.add_argument(
        "--fp32",
        dest="fp16",
        action="store_false",
        help="Disable half precision."
    )

    parser.add_argument(
        "--compile",
        action="store_true",
        help="torch.compile the model."
    )

    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Data-loading worker processes."
    )

    parser.add_argument(
        "--pad_multiple",
        type=int,
        default=8
    )

    parser.add_argument(
        "--tta",
        type=int,
        default=1,
        choices=[1, 4, 8],
        help="Self-ensemble: 1=off, 4 or 8 transforms."
    )

    args = parser.parse_args()

    # ------------------------------------------------------------------
    # START CLOCK
    # Everything below counts toward end-to-end runtime.
    # ------------------------------------------------------------------

    t_start = time.perf_counter()

    device = pick_device(args.device)

    # KLA requirement:
    # create output directory if it does not already exist.
    os.makedirs(args.output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Build restoration function
    # ------------------------------------------------------------------

    if args.method == "model":

        model, scale = load_model(
            args.weights,
            device,
            compile_model=args.compile
        )

        def _single(batch):
            return restore_batch(
                model,
                batch,
                scale,
                device,
                args.fp16,
                args.pad_multiple,
                channels_last=True
            )

        if args.tta > 1:

            print(
                f"test-time augmentation: averaging "
                f"{args.tta} transforms ({args.tta}x compute)"
            )

            def restore_fn(batch):
                return restore_tta(
                    _single,
                    batch,
                    args.tta
                )

        else:
            restore_fn = _single

    else:

        scale = args.scale

        print(
            f"method = {args.method} upscaling "
            f"(parameter-free baseline, no weights), "
            f"scale x{scale}"
        )

        def restore_fn(batch):
            return restore_interpolate(
                batch,
                scale,
                device,
                args.method
            )

    # ------------------------------------------------------------------
    # KLA requirement:
    # process all .npy files from the input directory.
    # ------------------------------------------------------------------

    names = sorted(
        name
        for name in os.listdir(args.input_dir)
        if name.lower().endswith(".npy")
    )

    if not names:
        raise SystemExit(
            f"No .npy files found in {args.input_dir}"
        )

    print(f"found {len(names)} .npy input files")

    # ------------------------------------------------------------------
    # Check whether all input arrays have the same spatial dimensions.
    # Equal-sized inputs can be processed efficiently in batches.
    # ------------------------------------------------------------------

    shapes = {
        load_image(
            os.path.join(args.input_dir, n)
        ).shape
        for n in names[:min(16, len(names))]
    }

    uniform = len(shapes) == 1

    num_done = 0

    # ------------------------------------------------------------------
    # Uniform-size images: batch processing
    # ------------------------------------------------------------------

    if uniform:

        dataset = InferenceDataset(args.input_dir)

        # InferenceDataset supports additional image formats for development.
        # For the official KLA entry point, restrict it to the required
        # .npy filenames identified above.
        dataset.names = names

        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(device == "cuda")
        )

        for batch, batch_names in loader:

            out = restore_fn(batch)

            # Final safety check before transferring/saving.
            out = sanitize_output(out)

            out = out.cpu().numpy()

            for i, name in enumerate(batch_names):

                # Selecting channel 0 converts
                # (1,H,W) -> (H,W), as required by KLA.
                restored = out[i, 0]

                # Filename remains exactly the same as the input filename.
                output_path = os.path.join(
                    args.output_dir,
                    name
                )

                # Since every 'name' ends in .npy,
                # save_image writes a float32 NumPy array.
                save_image(
                    output_path,
                    restored
                )

            num_done += len(batch_names)

    # ------------------------------------------------------------------
    # Mixed-size images: one-by-one processing
    # ------------------------------------------------------------------

    else:

        print(
            "mixed input sizes detected -> "
            "processing one image at a time"
        )

        for name in names:

            arr = load_image(
                os.path.join(args.input_dir, name)
            )

            tensor = torch.from_numpy(
                np.ascontiguousarray(arr)
            )[None, None]

            out = restore_fn(tensor)

            # Final numerical safety.
            out = sanitize_output(out)

            # Remove batch and channel dimensions:
            # (1,1,H,W) -> (H,W)
            restored = out[0, 0].cpu().numpy()

            output_path = os.path.join(
                args.output_dir,
                name
            )

            save_image(
                output_path,
                restored
            )

            num_done += 1

    # ------------------------------------------------------------------
    # Runtime reporting
    # ------------------------------------------------------------------

    if device == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - t_start

    # ------------------------------------------------------------------
    # STOP CLOCK
    # ------------------------------------------------------------------

    print(
        f"\nrestored {num_done} images -> "
        f"{args.output_dir}"
    )

    print(
        f"end-to-end runtime : {elapsed:.3f} s "
        f"(includes model load, I/O, transfers, saving)"
    )

    print(
        f"per image          : "
        f"{elapsed / max(num_done, 1) * 1000:.2f} ms"
    )

    print(
        f"throughput         : "
        f"{num_done / elapsed:.2f} images/s"
    )

    print(
        f"method={args.method}  "
        f"device={device}  "
        f"batch_size={args.batch_size}  "
        f"fp16={args.fp16}  "
        f"torch={torch.__version__}"
    )


if __name__ == "__main__":
    main()
