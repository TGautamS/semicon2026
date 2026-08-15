import os
import numpy as np
import torch
from torch.utils.data import Dataset

from .degrade import degrade

IMAGE_EXTS = (".npy", ".png", ".tif", ".tiff")


# ---------------------------------------------------------------------------
# File I/O
# ---------------------------------------------------------------------------

def list_images(folder):
    """Sorted list of image filenames in a folder (names only, not full paths)."""
    return sorted(f for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXTS))


def load_image(path):
    """Read one image as a 2-D float32 array.

    .npy is the official format. PNG/TIFF support is a safety net in case the
    hidden test set ships a different container -- it is scaled to [0,1] the
    same way the GT data is.
    """
    if path.lower().endswith(".npy"):
        arr = np.load(path)
    else:
        import imageio.v3 as iio      # only imported if you actually need it
        arr = iio.imread(path)
        if arr.dtype == np.uint8:
            arr = arr.astype(np.float32) / 255.0
        elif arr.dtype == np.uint16:
            arr = arr.astype(np.float32) / 65535.0

    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 3:                 # RGB -> gray, just in case
        arr = arr.mean(axis=2)
    return arr


def save_image(path, arr):
    """Write a restored image back out in the same format as the input.

    KLA scores the file EXACTLY as we save it and does no clipping of their
    own, so the caller must have clipped to [0,1] already.
    """
    arr = np.asarray(arr, dtype=np.float32)
    if path.lower().endswith(".npy"):
        np.save(path, arr)
    else:
        import imageio.v3 as iio
        iio.imwrite(path, (np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8))


# ---------------------------------------------------------------------------
# Train / validation split
# ---------------------------------------------------------------------------

def split_filenames(gt_dir, val_fraction=0.1, seed=42):
    """Deterministic train/val split by filename.

    Deterministic on purpose: the same seed always produces the same split, so
    validation images are never accidentally trained on ("no leakage" is an
    explicit requirement). With very few files this guarantees at least one
    validation image.
    """
    names = list_images(gt_dir)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(names))
    num_val = max(1, int(round(len(names) * val_fraction)))
    val_idx = set(order[:num_val].tolist())
    train = [names[i] for i in range(len(names)) if i not in val_idx]
    val = [names[i] for i in range(len(names)) if i in val_idx]
    return train, val


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class RestorationDataset(Dataset):
    """Yields (noisy_lr, gt) tensors of shape (1, h, w) and (1, h*scale, w*scale).

    Two sources of training pairs:
      * REAL   -- the NoisyLR file shipped with the GT file.
      * SYNTH  -- generated on the fly from the GT with src/degrade.py.
                  Controlled by `synthetic_prob`. Fresh noise every epoch means
                  the model effectively never sees the same input twice, which
                  is the main defence against overfitting a small dataset.

    Set `patch_size=0` to return whole images (used for validation).
    """

    def __init__(self, gt_dir, lr_dir, filenames=None, patch_size=64, scale=2,
                 synthetic_prob=0.5, augment=True, repeat=1):
        self.gt_dir = gt_dir
        self.lr_dir = lr_dir
        self.scale = scale
        self.patch_size = patch_size          # measured in LOW-res pixels
        self.synthetic_prob = synthetic_prob
        self.augment = augment
        self.names = filenames if filenames is not None else list_images(gt_dir)
        self.repeat = max(1, repeat)          # see one "epoch" as N passes

        if not self.names:
            raise RuntimeError(f"No images found for dataset in {gt_dir}")

        # Cache everything in RAM. These are small float32 arrays and there are
        # not many of them, so this removes disk I/O from the training loop.
        self.gt_cache = {n: load_image(os.path.join(gt_dir, n)) for n in self.names}
        self.lr_cache = {}
        for n in self.names:
            p = os.path.join(lr_dir, n)
            if os.path.exists(p):
                self.lr_cache[n] = load_image(p)

    def __len__(self):
        return len(self.names) * self.repeat

    def __getitem__(self, index):
        name = self.names[index % len(self.names)]
        gt = self.gt_cache[name]

        use_synth = (name not in self.lr_cache) or (np.random.rand() < self.synthetic_prob)

        if self.patch_size > 0:
            gt, lr_real = self._crop(gt, self.lr_cache.get(name), self.patch_size)
        else:
            lr_real = self.lr_cache.get(name)

        lr = degrade(gt, scale=self.scale) if use_synth else lr_real

        if self.augment:
            gt, lr = self._augment(gt, lr)

        return (torch.from_numpy(np.ascontiguousarray(lr))[None],
                torch.from_numpy(np.ascontiguousarray(gt))[None])

    def _crop(self, gt, lr, patch):
        """Random crop. Cropping in LR coordinates and multiplying by `scale`
        keeps the two crops perfectly aligned."""
        lh, lw = (lr.shape if lr is not None else (gt.shape[0] // self.scale,
                                                   gt.shape[1] // self.scale))
        patch = min(patch, lh, lw)
        y = np.random.randint(0, lh - patch + 1)
        x = np.random.randint(0, lw - patch + 1)
        s = self.scale
        gt_crop = gt[y * s:(y + patch) * s, x * s:(x + patch) * s]
        lr_crop = lr[y:y + patch, x:x + patch] if lr is not None else None
        return gt_crop, lr_crop

    @staticmethod
    def _augment(gt, lr):
        """Flips + 90-degree rotations. These are safe here because the noise is
        isotropic and the images have no canonical orientation. (Do NOT add
        brightness/contrast jitter: it would break the measured relationship
        between intensity and speckle strength.)"""
        if np.random.rand() < 0.5:
            gt, lr = gt[:, ::-1], lr[:, ::-1]
        if np.random.rand() < 0.5:
            gt, lr = gt[::-1, :], lr[::-1, :]
        k = np.random.randint(4)
        if k:
            gt, lr = np.rot90(gt, k), np.rot90(lr, k)
        return gt, lr


class InferenceDataset(Dataset):
    """Reads a folder of degraded images for inference. Returns (tensor, filename).

    Only used when every image has the same size (so they can be batched).
    inference.py falls back to one-by-one processing for mixed sizes.
    """

    def __init__(self, input_dir):
        self.input_dir = input_dir
        self.names = list_images(input_dir)
        if not self.names:
            raise RuntimeError(f"No images ({', '.join(IMAGE_EXTS)}) found in {input_dir}")

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]
        arr = load_image(os.path.join(self.input_dir, name))
        return torch.from_numpy(np.ascontiguousarray(arr))[None], name
