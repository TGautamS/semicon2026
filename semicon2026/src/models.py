import inspect

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Shared building blocks
# ---------------------------------------------------------------------------

class UpsampleHead(nn.Module):
    """Turns feature maps into the final high-res image.

    Uses PixelShuffle ("sub-pixel convolution"): it is the cheapest good
    upsampler -- all the convolutions run at LOW resolution and the very last
    step just rearranges channels into pixels. That is a big latency win
    compared to upsampling first and convolving at high resolution.

    zero_init: the conv starts at exactly zero, so the whole network initially
    outputs `bilinear_upscale(input) + 0` -- i.e. it starts AT the baseline
    instead of adding a large random residual on top of it. Measured on the
    sample data, this moves the starting point of `nafnet` from 16.7 dB to
    29.4 dB, so training begins by improving rather than by undoing noise.
    """

    def __init__(self, channels, scale=2, out_channels=1, zero_init=True):
        super().__init__()
        self.conv = nn.Conv2d(channels, out_channels * scale * scale, 3, padding=1)
        self.shuffle = nn.PixelShuffle(scale)
        if zero_init:
            nn.init.zeros_(self.conv.weight)
            nn.init.zeros_(self.conv.bias)

    def forward(self, x):
        return self.shuffle(self.conv(x))


class ResBlock(nn.Module):
    """Classic EDSR residual block: conv -> relu -> conv, then add the input.

    No BatchNorm on purpose -- normalisation layers hurt restoration networks
    because they wash out the absolute intensity information we need to keep.
    """

    def __init__(self, channels, res_scale=1.0):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
        )
        self.res_scale = res_scale

    def forward(self, x):
        return x + self.body(x) * self.res_scale


class NAFBlock(nn.Module):
    """A NAFNet block (Chen et al., ECCV 2022, "Simple Baselines for Image
    Restoration").

    Two tricks make it both accurate and fast:
      * SimpleGate  -- split the channels in half and multiply the halves
                       together. This replaces GELU/ReLU with a multiplication,
                       which is cheaper and works better here.
      * SCA         -- Simplified Channel Attention: global-average-pool then a
                       1x1 conv. Gives the block a global receptive field for
                       almost no compute.
    There is no activation function anywhere ("nonlinear activation free").
    """

    def __init__(self, channels, dw_expand=2, ffn_expand=2):
        super().__init__()
        dw = channels * dw_expand

        # --- spatial mixing branch ---
        self.norm1 = nn.GroupNorm(1, channels)          # == LayerNorm over (C,H,W)
        self.conv1 = nn.Conv2d(channels, dw, 1)
        self.conv2 = nn.Conv2d(dw, dw, 3, padding=1, groups=dw)  # depthwise = cheap
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dw // 2, dw // 2, 1),
        )
        self.conv3 = nn.Conv2d(dw // 2, channels, 1)

        # --- channel mixing branch (feed-forward) ---
        self.norm2 = nn.GroupNorm(1, channels)
        self.conv4 = nn.Conv2d(channels, channels * ffn_expand, 1)
        self.conv5 = nn.Conv2d(channels * ffn_expand // 2, channels, 1)

        # Learnable per-channel residual weights, initialised to 0 so the block
        # starts as an identity function. This makes deep stacks train stably.
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))

    @staticmethod
    def _simple_gate(x):
        a, b = x.chunk(2, dim=1)
        return a * b

    def forward(self, x):
        y = self.conv2(self.conv1(self.norm1(x)))
        y = self._simple_gate(y)
        y = y * self.sca(y)
        x = x + self.conv3(y) * self.beta

        y = self.conv4(self.norm2(x))
        y = self._simple_gate(y)
        x = x + self.conv5(y) * self.gamma
        return x


# ---------------------------------------------------------------------------
# Model 1: SimpleCNN  --  the BASELINE (the report needs one)
# ---------------------------------------------------------------------------

class SimpleCNN(nn.Module):
    """~30k parameters. Trains in minutes. Use it to sanity-check the pipeline
    and as the "baseline" number the problem statement asks you to report.
    """

    def __init__(self, channels=32, num_layers=4, scale=2):
        super().__init__()
        layers = [nn.Conv2d(1, channels, 3, padding=1), nn.ReLU(inplace=True)]
        for _ in range(num_layers - 1):
            layers += [nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(inplace=True)]
        self.body = nn.Sequential(*layers)
        self.head = UpsampleHead(channels, scale)
        self.scale = scale

    def forward(self, x):
        # Global skip: the network only has to learn the *difference* from a
        # plain bilinear upscale. Every model here does this -- it speeds up
        # convergence dramatically.
        base = F.interpolate(x, scale_factor=self.scale, mode="bilinear", align_corners=False)
        return base + self.head(self.body(x))


# ---------------------------------------------------------------------------
# Model 2: EDSR-lite  --  strong and very simple
# ---------------------------------------------------------------------------

class EDSRLite(nn.Module):
    """A stack of residual blocks at low resolution + one PixelShuffle.

    Good accuracy/latency trade-off and almost nothing can go wrong with it.
    Scale it up or down with `channels` and `num_blocks`.
    """

    def __init__(self, channels=64, num_blocks=8, scale=2, res_scale=1.0):
        super().__init__()
        self.entry = nn.Conv2d(1, channels, 3, padding=1)
        self.body = nn.Sequential(*[ResBlock(channels, res_scale) for _ in range(num_blocks)])
        self.body_tail = nn.Conv2d(channels, channels, 3, padding=1)
        self.head = UpsampleHead(channels, scale)
        self.scale = scale

    def forward(self, x):
        base = F.interpolate(x, scale_factor=self.scale, mode="bilinear", align_corners=False)
        feat = self.entry(x)
        feat = feat + self.body_tail(self.body(feat))     # long residual skip
        return base + self.head(feat)


# ---------------------------------------------------------------------------
# Model 3: SmallUNet  --  big receptive field, still cheap
# ---------------------------------------------------------------------------

class SmallUNet(nn.Module):
    """Encoder/decoder. Downsampling gives a large receptive field cheaply,
    which helps kill low-frequency blotches that speckle noise leaves behind.

    Requires input H and W divisible by 4 -- `pad_to_multiple` in
    src/utils.py handles that for you at inference time.
    """

    def __init__(self, base=32, scale=2):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU(inplace=True),
            )

        self.enc1 = block(1, base)
        self.enc2 = block(base, base * 2)
        self.enc3 = block(base * 2, base * 4)
        self.dec2 = block(base * 4 + base * 2, base * 2)
        self.dec1 = block(base * 2 + base, base)
        self.pool = nn.MaxPool2d(2)
        self.head = UpsampleHead(base, scale)
        self.scale = scale

    def forward(self, x):
        base_img = F.interpolate(x, scale_factor=self.scale, mode="bilinear", align_corners=False)

        e1 = self.enc1(x)                       # H
        e2 = self.enc2(self.pool(e1))           # H/2
        e3 = self.enc3(self.pool(e2))           # H/4

        d2 = F.interpolate(e3, size=e2.shape[-2:], mode="nearest")
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = F.interpolate(d2, size=e1.shape[-2:], mode="nearest")
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return base_img + self.head(d1)


# ---------------------------------------------------------------------------
# Model 4: NAFNetSR  --  RECOMMENDED default (accurate + low latency)
# ---------------------------------------------------------------------------

class NAFNetSR(nn.Module):
    """NAFNet blocks at low resolution, then one PixelShuffle to x2.

    This is the recommended starting point: NAFNet is state-of-the-art-class on
    denoising benchmarks, and because every block runs at LOW resolution with
    depthwise convs it stays fast on an H100.

    Sizing guide (measured parameter counts, 128x128 -> 256x256):
      width=32, num_blocks=8   ->   67k params  fastest, use for quick tests
      width=48, num_blocks=16  ->  286k params  balanced -- the default
      width=64, num_blocks=24  ->  742k params  better PSNR, still fast
      width=96, num_blocks=24  -> 1.63M params  best quality of these
    All of them are small by restoration standards, because every block runs at
    low resolution. Go wider before you go deeper -- width helps more per
    millisecond on GPU than extra blocks do.
    """

    def __init__(self, width=48, num_blocks=16, scale=2):
        super().__init__()
        self.entry = nn.Conv2d(1, width, 3, padding=1)
        self.body = nn.Sequential(*[NAFBlock(width) for _ in range(num_blocks)])
        self.head = UpsampleHead(width, scale)
        self.scale = scale

    def forward(self, x):
        base = F.interpolate(x, scale_factor=self.scale, mode="bilinear", align_corners=False)
        feat = self.entry(x)
        feat = feat + self.body(feat)
        return base + self.head(feat)


# ---------------------------------------------------------------------------
# Registry -- add your new model here and it becomes usable from the config
# ---------------------------------------------------------------------------

MODELS = {
    "simple_cnn": SimpleCNN,
    "edsr": EDSRLite,
    "unet": SmallUNet,
    "nafnet": NAFNetSR,
}


def _load_extensions():
    """Import the extension modules so their models appear in MODELS.

    Done lazily inside a function (not at module import) because those modules
    import building blocks from THIS file -- a top-level import would be
    circular.
    """
    try:
        from . import models_sparcnet  # noqa: F401  -- registers itself on import
        from . import models_sota  # noqa: F401  -- restormer
    except ImportError as exc:                # pragma: no cover
        print(f"[models] could not load model extensions ({exc}); base models only.")


def resolve_model_kwargs(name, kwargs, warn=False):
    """Keep only the kwargs the chosen class actually accepts.

    This is what lets `--set model.name=edsr` just work even though the config
    still lists nafnet's `width`/`num_blocks`: the irrelevant keys are dropped
    and EDSR falls back to its own defaults instead of crashing.
    """
    if name not in MODELS:
        _load_extensions()
    if name not in MODELS:
        raise ValueError(f"Unknown model '{name}'. Available: {sorted(MODELS)}")

    target = MODELS[name]
    # Registry entries may be a class or a factory function; inspect whichever.
    sig_target = target.__init__ if inspect.isclass(target) else target
    accepted = set(inspect.signature(sig_target).parameters) - {"self"}
    ignored = sorted(set(kwargs) - accepted)
    if ignored and warn:
        print(f"[models] '{name}' ignores {ignored} (not constructor arguments); "
              f"using its defaults for those.")
    return {k: v for k, v in kwargs.items() if k in accepted}


def build_model(name, **kwargs):
    """Create a model by name, e.g. build_model("nafnet", width=64, num_blocks=24)."""
    resolved = resolve_model_kwargs(name, kwargs, warn=True)   # also loads extensions
    return MODELS[name](**resolved)


def list_models():
    """Every registered model name, including the extension modules."""
    _load_extensions()
    return sorted(MODELS)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Quick shape + size check:  python -m src.models
    x = torch.randn(2, 1, 128, 128)
    for name in MODELS:
        m = build_model(name)
        with torch.no_grad():
            y = m(x)
        print(f"{name:12s} params={count_parameters(m):>10,d}  {tuple(x.shape)} -> {tuple(y.shape)}")
