import torch
import torch.nn.functional as F


def psnr(pred, target, max_val=1.0):
    """Peak signal-to-noise ratio in dB, averaged over the batch. Higher is better."""
    pred = pred.clamp(0, max_val).float()
    target = target.clamp(0, max_val).float()
    mse = F.mse_loss(pred, target, reduction="none").flatten(1).mean(dim=1)
    return (10.0 * torch.log10(max_val ** 2 / mse.clamp_min(1e-12))).mean()


def _gaussian_window(window_size, sigma, device, dtype):
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return torch.outer(g, g)[None, None]


def ssim(pred, target, max_val=1.0, window_size=11, sigma=1.5):
    """Structural similarity, averaged over the batch. Range [-1, 1], higher is better.

    Standard Wang et al. (2004) formulation with an 11x11 Gaussian window --
    the same settings scikit-image and most papers use, so numbers are
    comparable with published results.
    """
    pred = pred.clamp(0, max_val).float()
    target = target.clamp(0, max_val).float()

    c = pred.shape[1]
    win = _gaussian_window(window_size, sigma, pred.device, pred.dtype).expand(c, 1, -1, -1)
    pad = window_size // 2

    def filt(x):
        return F.conv2d(F.pad(x, [pad] * 4, mode="reflect"), win, groups=c)

    mu1, mu2 = filt(pred), filt(target)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sigma1 = filt(pred * pred) - mu1_sq
    sigma2 = filt(target * target) - mu2_sq
    sigma12 = filt(pred * target) - mu1_mu2

    c1, c2 = (0.01 * max_val) ** 2, (0.03 * max_val) ** 2
    smap = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / \
           ((mu1_sq + mu2_sq + c1) * (sigma1 + sigma2 + c2))
    return smap.flatten(1).mean(dim=1).mean()


class LPIPS:
    """Lazy wrapper around the `lpips` package (Zhang et al., CVPR 2018).

    Perceptual distance -- LOWER is better. LPIPS expects 3-channel input in
    [-1, 1], so grayscale is replicated across the channels.

        pip install lpips
    """

    def __init__(self, net="alex", device="cuda"):
        import lpips as lpips_lib          # imported here so it stays optional
        self.model = lpips_lib.LPIPS(net=net).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.device = device

    @torch.no_grad()
    def __call__(self, pred, target):
        pred = pred.clamp(0, 1).float().to(self.device)
        target = target.clamp(0, 1).float().to(self.device)
        if pred.shape[1] == 1:
            pred, target = pred.repeat(1, 3, 1, 1), target.repeat(1, 3, 1, 1)
        return self.model(pred * 2 - 1, target * 2 - 1).mean()


def try_build_lpips(device="cuda", net="alex"):
    """Returns an LPIPS object, or None with a printed hint if it is unavailable.

    Kept non-fatal so training and PSNR/SSIM reporting still work on a machine
    without the package or without internet access. Note that the first call
    downloads the backbone weights (~230 MB for alex), so run it once on a
    connected machine before relying on it offline.
    """
    try:
        return LPIPS(net=net, device=device)
    except ImportError:
        print("[metrics] LPIPS skipped: package not installed. Run: pip install lpips")
    except Exception as exc:
        print(f"[metrics] LPIPS skipped: could not initialise ({exc}).")
        print("          Usually this is the one-off backbone download failing - "
              "check your internet connection.")
    return None
