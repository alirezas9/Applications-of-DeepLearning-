import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """
    Two consecutive  Conv(3×3) → [BN →] ReLU  blocks with same-padding.

    Padding=1 keeps spatial dimensions unchanged, so no cropping is needed
    in the skip connections (unlike the original U-Net paper).

    Args:
        in_channels  : input channel count.
        out_channels : output channel count (both convolutions share this).
        use_bn       : insert BatchNorm between Conv and ReLU (Q 1-6).
    """

    def __init__(self, in_channels: int, out_channels: int, use_bn: bool = False):
        super().__init__()
        layers = []
        for in_ch, out_ch in [(in_channels, out_channels),
                               (out_channels, out_channels)]:
            layers.append(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1,
                          padding=1, bias=not use_bn)
            )
            if use_bn:
                layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU(inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


def _make_up_block(in_ch: int, out_ch: int,
                   mode: str, use_bn: bool) -> nn.Module:
    """
    Build one upsampling block that doubles spatial resolution and
    halves the channel count  (in_ch → out_ch).

    Args:
        in_ch  : input channels (= feature * 2, from bottleneck / prev decoder).
        out_ch : output channels (= feature).
        mode   : 'bilinear'  →  Upsample(×2, bilinear) + Conv(3×3)
                 'convtranspose' →  ConvTranspose2d(stride=2)
        use_bn : passed to the Conv layer in bilinear mode.
    """
    if mode == 'convtranspose':
        return nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
    else:  # bilinear
        return nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1,
                      padding=1, bias=not use_bn),
        )


class UNet(nn.Module):
    """
    Encoder-decoder U-Net for dense semantic segmentation.

    Encoder: each stage runs DoubleConv → MaxPool(2×2).
             Channels: 3 → 64 → 128 → 256 → 512.
             Spatial : 256 → 128 → 64 → 32 → 16.

    Bottleneck: DoubleConv(512 → 1024) at 16×16.

    Decoder: each stage upsamples (×2) then runs DoubleConv.
             If skip_connections=True, encoder feature maps are concatenated
             along the channel axis before DoubleConv (no cropping needed
             because same-padding keeps encoder dims intact).

    Output: 1×1 Conv → (B, num_classes, H, W) logits.

    Args:
        in_channels     : RGB input → 3.
        num_classes     : number of segmentation classes (9 in this project).
        features        : channel counts at each encoder level.
        upsample_mode   : 'bilinear' | 'convtranspose'  (Q 1-3 config knob).
        skip_connections: True | False                   (Q 1-3 config knob).
        use_bn          : add BatchNorm to DoubleConv    (Q 1-6 only).
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 9,
        features: list = None,
        upsample_mode: str = 'bilinear',
        skip_connections: bool = True,
        use_bn: bool = False,
    ):
        super().__init__()
        if features is None:
            features = [64, 128, 256, 512]

        self.skip_connections = skip_connections
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        #  Encoder
        self.encoder = nn.ModuleList()
        ch = in_channels
        for f in features:
            self.encoder.append(DoubleConv(ch, f, use_bn=use_bn))
            ch = f                               # ch = 64 → 128 → 256 → 512

        #  Bottleneck 
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2,
                                     use_bn=use_bn)   # 512 → 1024

        #  Decoder 
        self.up_blocks = nn.ModuleList()   # upsampling ops (one per level)
        self.dec_convs = nn.ModuleList()   # DoubleConv after (optional) concat

        for f in reversed(features):      # 512 → 256 → 128 → 64
            in_ch = f * 2                 # channels coming INTO this decoder stage

            # Upsampling: in_ch → f  (halves channels, doubles spatial)
            self.up_blocks.append(
                _make_up_block(in_ch, f, mode=upsample_mode, use_bn=use_bn)
            )

            # DoubleConv input depends on whether skip is concatenated
            #   with skip   : f (upsampled) + f (skip) = f*2
            #   without skip: f (upsampled only)
            dec_in = f * 2 if skip_connections else f
            self.dec_convs.append(DoubleConv(dec_in, f, use_bn=use_bn))

        # ── Output head ────────────────────────────────────────────────
        self.final_conv = nn.Conv2d(features[0], num_classes, kernel_size=1)

    # ───────────────────────────────────────────────────────────────────
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, H, W) normalised input images.

        Returns:
            logits: (B, num_classes, H, W)  – same spatial size as input.
        """
        # ── Encoder ────────────────────────────────────────────────────
        skip_feats = []
        for enc in self.encoder:
            x = enc(x)
            skip_feats.append(x)   # save before pooling
            x = self.pool(x)

        # ── Bottleneck ─────────────────────────────────────────────────
        x = self.bottleneck(x)

        # ── Decoder ────────────────────────────────────────────────────
        skip_feats = skip_feats[::-1]   # deepest encoder output first

        for i, (up, dec) in enumerate(zip(self.up_blocks, self.dec_convs)):
            x = up(x)

            if self.skip_connections:
                skip = skip_feats[i]
                # Safety resize: handles odd input sizes where ConvTranspose2d
                # may produce dims that are off by 1. With 256×256 input
                # (power-of-two) this branch is never taken.
                if x.shape[2:] != skip.shape[2:]:
                    x = F.interpolate(x, size=skip.shape[2:],
                                      mode='bilinear', align_corners=False)
                x = torch.cat([skip, x], dim=1)   # concat on channel axis

            x = dec(x)

        return self.final_conv(x)


# ═══════════════════════════════════════════════════════════════════════════
# Config factory
# ═══════════════════════════════════════════════════════════════════════════

def build_model_from_config(cfg: dict) -> UNet:
    """
    Instantiate a UNet from the project config dict.

    Reads  cfg['model']:
        num_classes      int   – number of output classes
        base_channels    int   – first encoder stage output channels (64)
        upsample_mode    str   – 'bilinear' | 'convtranspose'
        skip_connections bool  – True | False
        use_bn           bool  – True | False  (default False)

    Args:
        cfg: full config dict loaded from config/config.yaml.

    Returns:
        UNet instance (on CPU; call .to(device) separately).
    """
    mcfg = cfg['model']
    base = mcfg['base_channels']                          # 64
    features = [base, base * 2, base * 4, base * 8]      # [64,128,256,512]

    return UNet(
        in_channels=3,
        num_classes=mcfg['num_classes'],
        features=features,
        upsample_mode=mcfg['upsample_mode'],
        skip_connections=mcfg['skip_connections'],
        use_bn=mcfg.get('use_bn', False),
    )


# ═══════════════════════════════════════════════════════════════════════════
# Quick test – all 4 Q1-3 configurations
# ═══════════════════════════════════════════════════════════════════════════

def test():
    """Verify output shape = input shape for every configuration."""
    configs = [
        ('bilinear',      True,  'Config A'),
        ('bilinear',      False, 'Config B'),
        ('convtranspose', True,  'Config C'),
        ('convtranspose', False, 'Config D'),
    ]
    x = torch.randn(2, 3, 256, 256)   # batch=2, RGB, 256×256

    print("Testing all 4 Q1-3 configurations …\n")
    for upsample_mode, skip, label in configs:
        model = UNet(
            in_channels=3, num_classes=9,
            upsample_mode=upsample_mode,
            skip_connections=skip,
            use_bn=False,
        )
        model.eval()
        with torch.no_grad():
            out = model(x)

        assert out.shape == (2, 9, 256, 256), \
            f"[{label}] Wrong output shape: {out.shape}"

        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"  {label}  upsample={upsample_mode:<13}  "
              f"skip={str(skip):<5}  "
              f"output={tuple(out.shape)}  "
              f"params={n_params:.1f}M  ✓")

    print("\nAll configurations passed.")


if __name__ == "__main__":
    test()