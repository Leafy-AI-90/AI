"""One image, one seed. Return a whole-plant union mask at the evaluation resolution."""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from safetensors.torch import load_file

from data import ROOT, WEIGHTS
from model import Pyramid, encoder, features


@torch.no_grad()
def predict(image, decoder):
    rgb = np.array(image.convert("RGB").resize((256, 256)))
    x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255
    enc = encoder(WEIGHTS)
    net = Pyramid().to(memory_format=torch.channels_last)
    net.load_state_dict(load_file(decoder))
    prob = net.eval()(features(enc, x)).sigmoid()[0, 0]
    return Image.fromarray((prob.numpy() >= 0.85).astype("uint8") * 255)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path)
    parser.add_argument("mask", type=Path, help="New 256 px PNG path")
    parser.add_argument("--seed", choices=range(3), type=int, default=0)
    parser.add_argument("--run", type=Path, default=ROOT/"runs/bok_v1")
    parser.add_argument("--upright", action="store_true", help="Apply EXIF orientation for phone inputs.")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.mask.suffix.lower() != ".png":
        parser.error("Mask must be a PNG")
    with Image.open(args.photo) as im:
        result = predict(ImageOps.exif_transpose(im) if args.upright else im,
                         args.run/f"seed_{args.seed}/decoder.safetensors")
    with args.mask.open("xb") as output:
        result.save(output, "PNG")
    print("Foreground pixels", result.histogram()[255], "of", 256**2)
