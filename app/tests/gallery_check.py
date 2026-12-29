"""Pipe transient quality samples to Node. No source photos are changed."""
import sys
from pathlib import Path

from PIL import Image, ImageFilter, ImageOps

paths = sorted(Path(sys.argv[1]).glob("*.jpg"))
if not paths:
    raise SystemExit("No .jpg photographs")
for path in paths:
    with Image.open(path) as source:
        photo = ImageOps.exif_transpose(source).convert("RGB").resize((240, 320))
        for sample in (
            photo,
            photo.filter(ImageFilter.GaussianBlur(4)),
            photo.point(lambda value: value * 0.04),
            photo.point(lambda value: 246 + value * 0.03),
        ):
            sys.stdout.buffer.write(sample.tobytes())
