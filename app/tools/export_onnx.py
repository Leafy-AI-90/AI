"""Export a trusted Leafy Pyramid checkpoint for offline import in Leafy AI."""

import argparse
import datetime
import json
import zipfile
from pathlib import Path

import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large


# Mirror scripts/rice_transfer.py and rice_round2.py at b017ee0. No training
# imports so app builds and the exporter remain independent of the research tree.
def conv(inputs, outputs, size=3):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, size, padding=size // 2, bias=False),
        nn.BatchNorm2d(outputs),
        nn.SiLU(),
    )


class Pyramid(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.ModuleList(conv(ch, 16, 1) for ch in [76, 24, 40, 112, 160])
        self.head = nn.Sequential(
            conv(80, 40, 1),
            conv(40, 32),
            nn.Dropout2d(0.08),
            nn.Conv2d(32, 16, 1),
            nn.PixelShuffle(4),
        )

    def forward(self, features):
        maps = [F.pixel_unshuffle(features[0], 2), *features[1:]]
        layers = [
            F.interpolate(proj(t), size=(64, 64), mode="bilinear", align_corners=False)
            for proj, t in zip(self.project, maps, strict=True)
        ]
        return self.head(torch.cat(layers, 1))


class Leafy(nn.Module):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder, self.decoder = encoder, decoder

    def forward(self, rgb):
        # Keep normalization and the external interface at float32.
        x = (rgb - rgb.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]) / (
            rgb.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        )
        x = x.to(self.encoder[0][0].weight.dtype)
        detail = F.avg_pool2d(x, 2)
        features = []
        for i, layer in enumerate(self.encoder):
            x = layer(x)
            if i in (1, 3, 6, 12, 15):
                features.append(torch.cat([x, detail], 1) if i == 1 else x)
        return self.decoder(features).float().sigmoid()


def restore(path, encoder_path):
    state = torch.load(path, weights_only=True, map_location="cpu")
    decoder = Pyramid()
    decoder.load_state_dict(state.get("decoder", state))
    if "encoder" in state or encoder_path:
        encoder = mobilenet_v3_large(weights=None).features[:16]
        weights = (
            torch.load(encoder_path, map_location="cpu", weights_only=True)
            if encoder_path
            else state["encoder"]
        )
        encoder.load_state_dict(weights)
    else:
        encoder = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.IMAGENET1K_V2).features[:16]
    return Leafy(encoder, decoder).eval()


def export(model, folder, version, trained, threshold):
    folder.mkdir(parents=True, exist_ok=True)
    graph = folder / "model.onnx"
    torch.set_num_threads(2)
    probe = torch.rand(1, 3, 256, 256, generator=torch.Generator().manual_seed(42))
    with torch.no_grad():
        expected = model(probe)
        torch.onnx.export(
            model.half(),
            probe,
            str(graph),
            opset_version=17,
            input_names=["rgb"],
            output_names=["probability"],
            dynamo=False,
            external_data=False,
        )
    onnx.checker.check_model(str(graph))
    session = ort.InferenceSession(str(graph), providers=["CPUExecutionProvider"])
    (output,) = session.run(["probability"], {"rgb": probe.numpy()})
    torch.testing.assert_close(torch.from_numpy(output), expected, atol=0.02, rtol=0.02)
    meta = folder / "metadata.json"
    meta.write_text(
        json.dumps(
            dict(
                version=version,
                trained=trained.isoformat(),
                threshold=threshold,
                format="leafy-rgb-v1",
            ),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    with zipfile.ZipFile(folder / "leafy-model.zip", "w", zipfile.ZIP_STORED) as archive:
        for item in (graph, meta):
            archive.write(item, item.name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("--encoder", type=Path, help="Optional features[:16] state dict")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--version", required=True)
    cli.add_argument("--trained", type=datetime.date.fromisoformat, required=True)
    cli.add_argument("--threshold", type=float, required=True)
    args = cli.parse_args()
    if not 0 < args.threshold < 1 or not args.version.strip() or len(args.version) > 64:
        cli.error("Provide a threshold between 0 and 1 and a version of 1–64 characters")
    export(
        restore(args.checkpoint, args.encoder), args.out, args.version, args.trained, args.threshold
    )
