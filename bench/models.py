"""14 prespecified lesion configurations. All expect RGB floats in [0,1]."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models
from torchvision.models.segmentation import lraspp_mobilenet_v3_large

LAYER_IDS = (1, 3, 6, 12, 15)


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
                    F.interpolate(
                        x, size=maps[0].shape[-2:], mode="bilinear", align_corners=False
                    )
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


ARCH = [
    "Frozen V3 Large / Pyramid",
    "Tuned V3 Large / Pyramid",
    "V3 Large / LR ASPP",
    "V3 Large / UNet",
    "V3 Large / DeepLabV3Plus",
    "ResNet34 / UNet",
    "EfficientNet B0 / UNet",
    "V4 Conv Small / UNet",
    "V4 Conv Medium / FPN",
    "EfficientViT B1 / multiscale fusion",
    "MiT B0 / SegFormer",
    "MiT B1 / SegFormer",
    "ConvNeXt Tiny / UNet",
    "DINOv2 Small / linear probe",
]


class Challenger(nn.Module):
    def __init__(self, i, pretrained=True):
        super().__init__()
        self.i = i
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
        )
        weights = (
            models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        )
        if i in (0, 1):
            self.encoder = models.mobilenet_v3_large(weights=weights).features[:16]
            self.head = Pyramid()
        elif i == 2:
            self.net = lraspp_mobilenet_v3_large(
                weights=None, weights_backbone=weights, num_classes=1
            )
        elif i in (9, 13):
            import timm

            if i == 9:
                self.encoder = timm.create_model(
                    "efficientvit_b1", features_only=True, pretrained=pretrained
                )
                self.proj = nn.ModuleList(
                    conv(c, 32, 1) for c in self.encoder.feature_info.channels()[-3:]
                )
                self.head = nn.Sequential(conv(96, 48), nn.Conv2d(48, 1, 1))
            else:
                self.encoder = timm.create_model(
                    "vit_small_patch14_dinov2.lvd142m",
                    pretrained=pretrained,
                    dynamic_img_size=True,
                    num_classes=0,
                )
                self.head = nn.Conv2d(self.encoder.num_features, 1, 1)
        else:
            import segmentation_models_pytorch as smp

            name = {
                3: "tu-mobilenetv3_large_100",
                4: "tu-mobilenetv3_large_100",
                5: "resnet34",
                6: "efficientnet-b0",
                7: "tu-mobilenetv4_conv_small",
                8: "tu-mobilenetv4_conv_medium",
                10: "mit_b0",
                11: "mit_b1",
                12: "tu-convnext_tiny",
            }[i]
            cls = {
                4: smp.DeepLabV3Plus,
                8: smp.FPN,
                10: smp.Segformer,
                11: smp.Segformer,
            }.get(i, smp.Unet)
            self.net = cls(
                encoder_name=name,
                encoder_weights=(True if name.startswith("tu-") else "imagenet")
                if pretrained
                else None,
                classes=1,
            )
        if i in (0, 13):
            self.encoder.requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        if self.i in (0, 13):
            self.encoder.eval()
        return self

    def forward(self, rgb):
        if self.i in (0, 1):
            return self.head(features(self.encoder, rgb))
        x = (rgb - self.mean) / self.std
        if self.i == 2:
            return self.net(x)["out"]
        if self.i == 9:
            z = self.encoder(x)[-3:]
            out = self.head(
                torch.cat(
                    [
                        F.interpolate(
                            p(t),
                            size=z[0].shape[-2:],
                            mode="bilinear",
                            align_corners=False,
                        )
                        for p, t in zip(self.proj, z)
                    ],
                    1,
                )
            )
        elif self.i == 13:
            side = (x.shape[-1] // 14) * 14
            z = self.encoder.forward_features(
                F.interpolate(x, (side, side), mode="bilinear", align_corners=False)
            )
            out = self.head(
                z[:, self.encoder.num_prefix_tokens :]
                .transpose(1, 2)
                .reshape(x.shape[0], -1, side // 14, side // 14)
            )
        else:
            return self.net(x)
        return F.interpolate(
            out, size=x.shape[-2:], mode="bilinear", align_corners=False
        )


if __name__ == "__main__":
    import gc

    torch.set_num_threads(2)
    for i, name in enumerate(ARCH):
        net = Challenger(i, False).eval()
        with torch.no_grad():
            y = net(torch.rand(1, 3, 256, 256))
            assert y.shape == (1, 1, 256, 256) and torch.isfinite(y).all()
        print(
            i,
            name,
            sum(p.numel() for p in net.parameters() if p.requires_grad),
            flush=True,
        )
        del net
        gc.collect()
