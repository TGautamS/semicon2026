import numpy as np


SPECKLE_SIGMA_RANGE = (0.08, 0.26)
GAUSS_SIGMA_RANGE = (0.00, 0.09)


def area_downsample(img, scale=2):
    """2x2 (or scale x scale) block average -- the operator that best matched
    the provided NoisyLR images."""
    h, w = img.shape[-2:]
    h, w = h - h % scale, w - w % scale
    img = img[..., :h, :w]
    return img.reshape(*img.shape[:-2], h // scale, scale, w // scale, scale).mean(axis=(-3, -1))


def degrade(gt, scale=2, speckle_sigma=None, gauss_sigma=None, rng=None):
    """Clean GT (float32, [0,1]) -> synthetic NoisyLR.

    Args:
        gt: 2-D float array, values in [0, 1].
        speckle_sigma / gauss_sigma: fix them to a number for a reproducible
            degradation, or leave None to sample from the ranges above.
        rng: pass a np.random.Generator for reproducibility.

    Returns:
        float32 array of shape (H/scale, W/scale). Values are NOT clipped --
        the real NoisyLR data goes outside [0,1] too, and that is intentional.
    """
    rng = rng or np.random.default_rng()

    if speckle_sigma is None:
        speckle_sigma = rng.uniform(*SPECKLE_SIGMA_RANGE)
    if gauss_sigma is None:
        gauss_sigma = rng.uniform(*GAUSS_SIGMA_RANGE)

    lr = area_downsample(np.asarray(gt, dtype=np.float32), scale)

    # Speckle: multiplicative, so bright pixels get noisier than dark ones.
    lr = lr * (1.0 + rng.normal(0.0, speckle_sigma, lr.shape).astype(np.float32))
    # Additive read-out noise: same everywhere.
    lr = lr + rng.normal(0.0, gauss_sigma, lr.shape).astype(np.float32)

    return lr.astype(np.float32)


def estimate_noise_params(gt, noisy, scale=2, num_bins=10):
    """Fit (gauss_sigma, speckle_sigma) from one real GT/NoisyLR pair.

    Bins pixels by clean intensity x, then least-squares fits
    var(residual) = sg^2 + ss^2 * x^2. Used by tools/inspect_data.py so you can
    re-check the numbers if KLA ships more data.
    """
    clean = area_downsample(np.asarray(gt, dtype=np.float32), scale)
    resid = (np.asarray(noisy, dtype=np.float32) - clean).ravel()
    x = clean.ravel()

    edges = np.linspace(0.0, 1.0, num_bins + 1)
    idx = np.clip(np.digitize(x, edges) - 1, 0, num_bins - 1)

    centers, variances, weights = [], [], []
    for b in range(num_bins):
        m = idx == b
        if m.sum() < 200:            # ignore near-empty bins, they are noisy
            continue
        centers.append(0.5 * (edges[b] + edges[b + 1]))
        variances.append(resid[m].var())
        weights.append(m.sum())

    if len(centers) < 2:
        return float("nan"), float("nan")

    A = np.stack([np.ones(len(centers)), np.square(centers)], axis=1)
    w = np.sqrt(np.asarray(weights, dtype=np.float64))
    sol, *_ = np.linalg.lstsq(A * w[:, None], np.asarray(variances) * w, rcond=None)
    return float(np.sqrt(max(sol[0], 0.0))), float(np.sqrt(max(sol[1], 0.0)))
