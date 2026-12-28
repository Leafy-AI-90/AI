"""MobileNetV3 + Pyramid. Adapted from Leafy-AI-90/AI leaf-click-v1 scripts/rice_transfer.py."""
import hashlib
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import mobilenet_v3_large

LAYER_IDS = (1, 3, 6, 12, 15)
DIGEST = "5c1a416349c4cf298f2a6a5e2600ed0ee55e604713578f5e74e6bc8bcaef7997"


def encoder(path):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != DIGEST:
            raise ValueError("Unexpected MobileNetV3-Large V2 weights")
    backbone = mobilenet_v3_large(weights=None)
    backbone.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return backbone.features[:16].eval().requires_grad_(False).to(memory_format=torch.channels_last)


def conv(i, o, k=3):
    return nn.Sequential(
        nn.Conv2d(i, o, k, padding=k // 2, bias=False), nn.BatchNorm2d(o), nn.SiLU()
    )


class Pyramid(nn.Module):
    """Use pooled high resolution detail and progressively coarser context."""

    def __init__(self):
        super().__init__()
        self.project = nn.ModuleList(conv(i, 16, 1) for i in [76, 24, 40, 112, 160])
        self.head = nn.Sequential(
            conv(80, 40, 1),
            conv(40, 32),
            nn.Dropout2d(0.08),
            nn.Conv2d(32, 16, 1),
            nn.PixelShuffle(4),
        )

    def forward(self, feats):
        maps = [F.pixel_unshuffle(feats[0], 2), *feats[1:]]
        projected = [p(x) for p, x in zip(self.project, maps, strict=True)]
        return self.head(
            torch.cat(
                [
                    F.interpolate(x, size=maps[0].shape[-2:], mode="bilinear", align_corners=False)
                    for x in projected
                ],
                1,
            )
        )


def features(enc, x):
    x = (x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]) / x.new_tensor(
        [0.229, 0.224, 0.225]
    )[None, :, None, None]
    z = F.avg_pool2d(x, 2)
    ans = []
    for i, layer in enumerate(enc):
        x = layer(x)
        if i in LAYER_IDS:
            ans.append(torch.cat([x, z], 1) if i == 1 else x)
    return ans


def turn(x, i):
    if i >= 4:
        x = x.flip(3)
    return torch.rot90(x, i % 4, (2, 3))
