"""Offline pilot inference on one image. No diagnostic thresholds."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from rice_pilot import network
from torchvision import models

from leafy_ai.vision import image_transform, sha256


def predict(task, photo, folder, output):
    image = ImageOps.exif_transpose(Image.open(photo)).convert("RGB")
    output.mkdir(parents=True, exist_ok=False)
    with torch.inference_mode():
        if task == "rice":
            info = json.loads((folder / "pilot.json").read_text())
            net = network()
            net.load_state_dict(
                torch.load(folder / "rice.pt", map_location="cpu", weights_only=True)
            )
            x = np.asarray(image.resize((128, 128))).copy()
            p = net.eval()((torch.from_numpy(x).permute(2, 0, 1)[None] / 127.5) - 1).sigmoid()[0, 0]
            mask = Image.fromarray((p.numpy() >= info["threshold"]).astype("uint8") * 255).resize(
                image.size, Image.Resampling.NEAREST
            )
            mask.save(output / "mask.png")
            Image.composite(
                Image.blend(image, Image.new("RGB", image.size, "#ff1670"), 0.5), image, mask
            ).save(output / "overlay.png")
        else:
            info = json.loads((folder / "model.json").read_text())
            if sha256(folder / "mobile.pt") != info["checkpoint"]:
                raise ValueError("Unexpected model file")
            labels = sorted(info["class_to_idx"], key=info["class_to_idx"].get)
            net = models.mobilenet_v3_large(weights=None, num_classes=len(labels))
            net.load_state_dict(
                torch.load(folder / "mobile.pt", map_location="cpu", weights_only=True)
            )
            x = image_transform(size=info["size"])(image)
            scores = net.eval()(x[None]).softmax(1)[0]
            ranks = {labels[i]: float(scores[i]) for i in scores.argsort(descending=True)}
            (output / "archive_scores.json").write_text(json.dumps(ranks, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["rice", "plantvillage", "archive"])
    parser.add_argument("photo", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    predict(args.task, args.photo, args.folder, args.output)
