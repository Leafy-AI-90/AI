"""Single canonical path. Full-resolution decode, honor EXIF orientation, convert to RGB."""
from PIL import Image,ImageOps
def read_rgb(path):
 with Image.open(path) as original:
  return ImageOps.exif_transpose(original).convert('RGB')
