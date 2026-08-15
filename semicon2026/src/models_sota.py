import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import MODELS, UpsampleHead


# ---------------------------------------------------------------------------
# Shared
# ---------------------------------------------------------------------------

class LayerNorm2d(nn.Module):
    """LayerNorm over the CHANNEL dim only, per spatial location -- the variant
    Restormer uses (not GroupNorm over C,H,W)."""

    def __init__(self, channels, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.eps = eps

    def forward(self, x):
        mu = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(var + self.eps) * self.weight + self.bias


class PixelShuffleDown(nn.Module):
    """Halve resolution, double channels (Restormer uses pixel-unshuffle)."""

    def __init__(self, channels):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(channels, channels // 2, 3, padding=1, bias=False),
                                  nn.PixelUnshuffle(2))

    def forward(self, x):
        return self.body(x)


class PixelShuffleUp(nn.Module):
    """Double resolution, halve channels."""

    def __init__(self, channels):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(channels, channels * 2, 3, padding=1, bias=False),
                                  nn.PixelShuffle(2))

    def forward(self, x):
        return self.body(x)


# ===========================================================================
# 1. RESTORMER
# ===========================================================================

class MDTA(nn.Module):
    """Multi-Dconv Head Transposed Attention.

    The key idea that makes Restormer usable on big images: instead of
    attention over PIXELS (cost O(HW^2), hopeless at 128x128 = 16k tokens), it
    computes attention across CHANNELS. The attention matrix is (C/heads x
    C/heads), so cost is LINEAR in the number of pixels while still mixing
    global information -- every channel's statistics are pooled over the whole
    image.
    """

    def __init__(self, channels, num_heads):
        super().__init__()
        self.num_heads = num_heads
        # learnable attention temperature, per head (as in the paper)
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Conv2d(channels, channels * 3, 1, bias=False)
        self.qkv_dw = nn.Conv2d(channels * 3, channels * 3, 3, padding=1,
                                groups=channels * 3, bias=False)
        self.project = nn.Conv2d(channels, channels, 1, bias=False)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv_dw(self.qkv(x)).chunk(3, dim=1)

        def heads(t):
            return t.reshape(b, self.num_heads, c // self.num_heads, h * w)

        q, k, v = heads(q), heads(k), heads(v)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature     # (B, heads, C/h, C/h)
        attn = attn.softmax(dim=-1)
        out = (attn @ v).reshape(b, c, h, w)
        return self.project(out)


class GDFN(nn.Module):
    """Gated-Dconv Feed-Forward Network: expand, depthwise, gate, project.
    The gate lets each location suppress channels that carry no useful
    information, which is what stops a transformer from over-smoothing."""

    def __init__(self, channels, expansion=2.66):
        super().__init__()
        hidden = int(channels * expansion)
        self.project_in = nn.Conv2d(channels, hidden * 2, 1, bias=False)
        self.dw = nn.Conv2d(hidden * 2, hidden * 2, 3, padding=1, groups=hidden * 2, bias=False)
        self.project_out = nn.Conv2d(hidden, channels, 1, bias=False)

    def forward(self, x):
        x1, x2 = self.dw(self.project_in(x)).chunk(2, dim=1)
        return self.project_out(F.gelu(x1) * x2)


class TransformerBlock(nn.Module):
    def __init__(self, channels, num_heads, expansion=2.66):
        super().__init__()
        self.norm1 = LayerNorm2d(channels)
        self.attn = MDTA(channels, num_heads)
        self.norm2 = LayerNorm2d(channels)
        self.ffn = GDFN(channels, expansion)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.ffn(self.norm2(x))


class Restormer(nn.Module):
    """Compact Restormer: U-shaped stack of MDTA/GDFN transformer blocks.

    Sizing: `dim` doubles at every level down, and heads double with it.
    num_blocks has one entry per level (encoder), the last being the bottleneck.
    Input size must divide by 2**(len(num_blocks)-1); inference.py pads to 8.
    """

    def __init__(self, dim=32, num_blocks=(2, 3, 4), num_heads=(1, 2, 4),
                 expansion=2.66, scale=2):
        super().__init__()
        if len(num_blocks) != len(num_heads):
            raise ValueError("num_blocks and num_heads must be the same length")
        self.scale = scale
        self.num_levels = len(num_blocks) - 1

        self.entry = nn.Conv2d(1, dim, 3, padding=1)

        def stack(n, c, heads):
            return nn.Sequential(*[TransformerBlock(c, heads, expansion) for _ in range(n)])

        self.encoders, self.downs = nn.ModuleList(), nn.ModuleList()
        chan = dim
        for i in range(self.num_levels):
            self.encoders.append(stack(num_blocks[i], chan, num_heads[i]))
            self.downs.append(PixelShuffleDown(chan))
            chan *= 2

        self.middle = stack(num_blocks[-1], chan, num_heads[-1])

        self.ups, self.reduces, self.decoders = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for i in range(self.num_levels - 1, -1, -1):
            self.ups.append(PixelShuffleUp(chan))
            chan //= 2
            # Restormer concatenates the skip then reduces, rather than adding
            self.reduces.append(nn.Conv2d(chan * 2, chan, 1, bias=False))
            self.decoders.append(stack(num_blocks[i], chan, num_heads[i]))

        self.head = UpsampleHead(dim, scale)          # zero-init -> starts at baseline

    def forward(self, x):
        base = F.interpolate(x, scale_factor=self.scale, mode="bilinear", align_corners=False)

        feat = self.entry(x)
        shortcut = feat
        skips = []
        for encoder, down in zip(self.encoders, self.downs):
            feat = encoder(feat)
            skips.append(feat)
            feat = down(feat)

        feat = self.middle(feat)

        for up, reduce, decoder, skip in zip(self.ups, self.reduces, self.decoders, reversed(skips)):
            feat = up(feat)
            feat = reduce(torch.cat([feat, skip], dim=1))
            feat = decoder(feat)

        return base + self.head(feat + shortcut)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

def _as_levels(value, name):
    """num_blocks/num_heads must be one entry PER LEVEL. The shared
    configs/default.yaml carries `num_blocks: 16` (an int, meaningful for
    nafnet), so give a clear message instead of a confusing TypeError."""
    if isinstance(value, int):
        raise ValueError(
            f"restormer expects a per-level sequence for '{name}', got the int {value}. "
            f"This usually means you ran `--set model.name=restormer` on top of "
            f"configs/default.yaml. Use the preset instead: "
            f"`python train.py --config configs/restormer.yaml`")
    return tuple(value)


def restormer(dim=32, num_blocks=(2, 3, 4), num_heads=(1, 2, 4), expansion=2.66, scale=2):
    return Restormer(dim, _as_levels(num_blocks, "num_blocks"),
                     _as_levels(num_heads, "num_heads"), expansion, scale)


MODELS["restormer"] = restormer


if __name__ == "__main__":
    # python -m src.models_sota
    torch.manual_seed(0)
    x = torch.randn(2, 1, 64, 64) * 0.3 + 0.4
    model = MODELS["restormer"]().eval()
    with torch.no_grad():
        y = model(x)
    params = sum(p.numel() for p in model.parameters())
    print(f"restormer  params={params:>10,d}  {tuple(x.shape)} -> {tuple(y.shape)}")
