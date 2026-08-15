import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import MODELS, UpsampleHead

def _box_filter(x, kernel_size):
    """Local mean via an average pool with stride 1 and reflect padding.
    Reflect (not zero) padding so image borders are not darkened."""
    pad = kernel_size // 2
    return F.avg_pool2d(F.pad(x, [pad] * 4, mode="reflect"), kernel_size, stride=1)


class StatStem(nn.Module):
    """1 channel in -> 4 channels out: [raw, log1p(raw), local mean, local std].

    These are cheap, fixed (non-learned) features that tell the network the
    local noise level directly, instead of making it infer that from scratch.
    """

    out_channels = 4

    def __init__(self, window=5):
        super().__init__()
        self.window = window

    def forward(self, x):
        mu = _box_filter(x, self.window)
        mu_sq = _box_filter(x * x, self.window)
        # clamp_min(0) guards against tiny negative variance from float error
        std = (mu_sq - mu * mu).clamp_min(1e-12).sqrt()
        # NoisyLR can dip slightly below 0; clamp before log1p so it stays finite.
        vst = torch.log1p(x.clamp_min(0.0))
        return torch.cat([x, vst, mu, std], dim=1)


# ---------------------------------------------------------------------------
# 2. Re-parameterizable depthwise convolution
# ---------------------------------------------------------------------------

# Fixed edge-detector kernels. They are buffers, not parameters -- only their
# per-channel scale is learned, so each one costs C extra parameters.
_SOBEL_X = torch.tensor([[-1.0, 0.0, 1.0],
                         [-2.0, 0.0, 2.0],
                         [-1.0, 0.0, 1.0]])
_SOBEL_Y = _SOBEL_X.t().contiguous()
_LAPLACIAN = torch.tensor([[0.0, 1.0, 0.0],
                           [1.0, -4.0, 1.0],
                           [0.0, 1.0, 0.0]])


class RepConvDW(nn.Module):
    """Depthwise 3x3 conv, over-parameterised at training time.

    train : out = conv3x3(x) + conv1x1(x) + x + sum_k scale_k * fixed_k(x)
    infer : out = conv3x3_fused(x)                       <- after .fuse()

    Both forms compute the same function; fusing just precomputes the sum of
    the kernels. Verified numerically in the __main__ block at the bottom.
    """

    def __init__(self, channels, use_edge_branches=True):
        super().__init__()
        self.channels = channels
        self.use_edge_branches = use_edge_branches
        self.fused = False

        self.conv3 = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.conv1 = nn.Conv2d(channels, channels, 1, groups=channels, bias=False)

        if use_edge_branches:
            self.register_buffer("edge_kernels", torch.stack([_SOBEL_X, _SOBEL_Y, _LAPLACIAN]))
            # zero init -> the edge branches start switched off, so the block
            # begins life as a plain conv and learns how much edge prior it wants
            self.edge_scale = nn.Parameter(torch.zeros(3, channels, 1, 1))

    # -- the equivalent single 3x3 kernel -----------------------------------
    def _merged_kernel(self):
        w = self.conv3.weight.clone()                       # (C,1,3,3)
        b = self.conv3.bias.clone()

        # 1x1 branch -> put it in the centre tap of a 3x3
        w[:, :, 1, 1] += self.conv1.weight[:, :, 0, 0]

        # identity branch -> a 1 in the centre tap
        w[:, :, 1, 1] += 1.0

        # fixed edge branches, each scaled per channel
        if self.use_edge_branches:
            for i in range(self.edge_kernels.shape[0]):
                w += self.edge_scale[i].view(-1, 1, 1, 1) * self.edge_kernels[i]

        return w, b

    @torch.no_grad()
    def fuse(self):
        """Collapse every branch into `self.conv3`. Idempotent."""
        if self.fused:
            return
        w, b = self._merged_kernel()
        self.conv3.weight.copy_(w)
        self.conv3.bias.copy_(b)
        # branches are now baked in -- delete them so they cost nothing
        del self.conv1
        if self.use_edge_branches:
            del self.edge_scale
            del self.edge_kernels
        self.fused = True

    def forward(self, x):
        if self.fused:
            return self.conv3(x)
        w, b = self._merged_kernel()
        # One conv with the summed kernel == running every branch and adding.
        # Doing it this way keeps training fast too (a single conv call).
        return F.conv2d(x, w, b, padding=1, groups=self.channels)


# ---------------------------------------------------------------------------
# 3. NAFNet block using the re-parameterizable conv
# ---------------------------------------------------------------------------

class RepNAFBlock(nn.Module):
    """NAFNet block (see NAFBlock in src/models.py for the original) with two changes:
      * the 3x3 depthwise conv is a RepConvDW
      * `ffn_expand` is exposed so the feed-forward branch can be slimmed down,
        which is the main FLOP lever inside the block
    """

    def __init__(self, channels, dw_expand=2, ffn_expand=2, use_edge_branches=True):
        super().__init__()
        dw = channels * dw_expand
        ffn = int(channels * ffn_expand)
        ffn += ffn % 2                       # SimpleGate halves it, so keep it even

        self.norm1 = nn.GroupNorm(1, channels)
        self.conv1 = nn.Conv2d(channels, dw, 1)
        self.conv2 = RepConvDW(dw, use_edge_branches)
        self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(dw // 2, dw // 2, 1))
        self.conv3 = nn.Conv2d(dw // 2, channels, 1)

        self.norm2 = nn.GroupNorm(1, channels)
        self.conv4 = nn.Conv2d(channels, ffn, 1)
        self.conv5 = nn.Conv2d(ffn // 2, channels, 1)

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


class Down(nn.Module):
    """Halve the resolution, double the channels. A stride-2 conv is cheaper
    than pooling+conv and lets the network choose how to subsample."""

    def __init__(self, channels):
        super().__init__()
        self.op = nn.Conv2d(channels, channels * 2, 2, stride=2)

    def forward(self, x):
        return self.op(x)


class Up(nn.Module):
    """Double the resolution, halve the channels, via PixelShuffle.

    1x1 conv to 2C channels, then PixelShuffle(2) rearranges those into
    2C/4 = C/2 channels at 2x the size. No transposed conv, so no checkerboard
    artifacts -- which matter a lot when the metric includes LPIPS.
    """

    def __init__(self, channels):
        super().__init__()
        self.op = nn.Sequential(nn.Conv2d(channels, channels * 2, 1, bias=False),
                                nn.PixelShuffle(2))

    def forward(self, x):
        return self.op(x)


class SPARCNet(nn.Module):
    """U-shaped NAFNet with the v2 stem and re-parameterizable convs.

    Args:
        width         : channels at full resolution. Doubles at each level down.
        enc_blocks    : blocks per encoder level, e.g. (2, 2) -> two downsamples
        middle_blocks : blocks at the bottleneck (cheapest place to add depth)
        dec_blocks    : blocks per decoder level, mirrors enc_blocks
        ffn_expand    : 2.0 matches nafnet; 1.5 trims the block's biggest cost
        use_stem / use_edge_branches : the two ideas defined above

    Input size must be divisible by 2**len(enc_blocks). inference.py already
    reflect-pads to a multiple of 8, which covers up to three levels.
    """

    def __init__(self, width=32, enc_blocks=(2, 2), middle_blocks=6, dec_blocks=(2, 2),
                 scale=2, ffn_expand=2.0, use_stem=True, use_edge_branches=True):
        super().__init__()
        if len(enc_blocks) != len(dec_blocks):
            raise ValueError("enc_blocks and dec_blocks must have the same length")

        self.scale = scale
        self.num_levels = len(enc_blocks)
        self.stem = StatStem() if use_stem else None
        in_ch = StatStem.out_channels if use_stem else 1
        self.entry = nn.Conv2d(in_ch, width, 3, padding=1)

        def stack(n, c):
            return nn.Sequential(*[
                RepNAFBlock(c, ffn_expand=ffn_expand, use_edge_branches=use_edge_branches)
                for _ in range(n)
            ])

        # ---- encoder ----
        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        chan = width
        for n in enc_blocks:
            self.encoders.append(stack(n, chan))
            self.downs.append(Down(chan))
            chan *= 2

        # ---- bottleneck: 4x fewer pixels per level, so depth is cheap here ----
        self.middle = stack(middle_blocks, chan)

        # ---- decoder ----
        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for n in reversed(dec_blocks):
            self.ups.append(Up(chan))
            chan //= 2
            self.decoders.append(stack(n, chan))

        self.head = UpsampleHead(width, scale)      # zero-init -> starts at baseline

    def forward(self, x):
        base = F.interpolate(x, scale_factor=self.scale, mode="bilinear", align_corners=False)

        feat = self.entry(self.stem(x) if self.stem is not None else x)
        shortcut = feat

        skips = []
        for encoder, down in zip(self.encoders, self.downs):
            feat = encoder(feat)
            skips.append(feat)
            feat = down(feat)

        feat = self.middle(feat)

        for up, decoder, skip in zip(self.ups, self.decoders, reversed(skips)):
            feat = up(feat)
            feat = feat + skip                      # additive skip, as in NAFNet
            feat = decoder(feat)

        feat = feat + shortcut                      # global residual over the U
        return base + self.head(feat)

    @torch.no_grad()
    def fuse(self):
        """Fold every RepConvDW into a plain 3x3. Called automatically by
        inference.py and tools/benchmark.py before timing."""
        n = 0
        for m in self.modules():
            if isinstance(m, RepConvDW) and not m.fused:
                m.fuse()
                n += 1
        return n


def sparcnet(width=32, enc_blocks=(2, 2), middle_blocks=6, dec_blocks=(2, 2),
              scale=2, ffn_expand=2.0):
    """Balanced default: two downsamples, so the deepest blocks see ~4x the
    spatial context of `nafnet` while costing less per block."""
    return SPARCNet(width, tuple(enc_blocks), middle_blocks, tuple(dec_blocks),
                    scale, ffn_expand)


def sparcnet_wide(width=48, enc_blocks=(2, 2), middle_blocks=8, dec_blocks=(2, 2),
                   scale=2, ffn_expand=2.0):
    """More capacity at every level -- use only if SPARC-Net turns out to be capacity
    limited (i.e. if train loss is still falling when validation plateaus)."""
    return SPARCNet(width, tuple(enc_blocks), middle_blocks, tuple(dec_blocks),
                    scale, ffn_expand)


MODELS["sparcnet"] = sparcnet
MODELS["sparcnet_wide"] = sparcnet_wide

# Legacy aliases. Checkpoints store the model name they were trained under, so
# any weights produced before the rename still load without conversion.
MODELS["nafnet_v3"] = sparcnet
MODELS["nafnet_v3_wide"] = sparcnet_wide


if __name__ == "__main__":
    # python -m src.models_sparcnet
    import copy
    import time

    torch.manual_seed(0)
    x = torch.randn(2, 1, 128, 128) * 0.3 + 0.4

    for name in ("sparcnet", "sparcnet_wide"):
        model = MODELS[name]().eval()
        with torch.no_grad():
            before = model(x)
        fused = copy.deepcopy(model)
        n = fused.fuse()
        with torch.no_grad():
            after = fused(x)
        params = sum(p.numel() for p in fused.parameters())
        err = (before - after).abs().max().item()
        print(f"{name:16s} fused params {params:>9,d} | {n} convs fused | "
              f"max|diff| {err:.2e} | {tuple(x.shape)} -> {tuple(after.shape)}")
