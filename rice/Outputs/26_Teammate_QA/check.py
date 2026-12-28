"""Test our locally built package. Requires Python with Pillow and Node.js."""
import base64
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image, ImageOps

if not __debug__:
    raise RuntimeError("Run without -O so checks are enabled")

here = Path(__file__).resolve().parent
default = Path.home() / "Downloads" / "Leafy_Annotation_Review.zip"
archive = Path(sys.argv[1]) if len(sys.argv) > 1 else default
raw = archive.read_bytes()
print(f"Archive {archive.name} ({len(raw):,} bytes)\nSHA-256 {sha256(raw).hexdigest()}")
# Match local path forms including JSON-escaped backslashes and file URLs.
private = re.compile(rb"(?i)(?:[a-z]:[\\/]+(?:users|documents and settings)[\\/]|[\\/]users[\\/]|/home/[^/]+/|file://)")
embedded = re.compile(rb'data:image/(jpeg|png);base64,([A-Za-z0-9+/=]+)')
with ZipFile(BytesIO(raw)) as zf:
    assert sorted(zf.namelist()) == ["Review.html", "START_HERE.txt"]
    assert not zf.comment and not any(f.comment for f in zf.infolist())
    assert zf.testzip() is None
    guide, html = (zf.read(n) for n in ("START_HERE.txt", "Review.html"))
    assert "Review.html" in guide.decode("utf-8-sig")
    assert not private.search(guide) and not private.search(embedded.sub(b"", html))
print("PASS ZIP allowlist, integrity, UTF-8 guide and no local user paths in either file")

sizes = {}
formats = []
for match in embedded.finditer(html):
    photo = base64.b64decode(match[2], validate=True)
    digest = sha256(photo).hexdigest()
    assert digest not in sizes and not private.search(photo)
    with Image.open(BytesIO(photo)) as im:
        assert im.format.lower() == match[1].decode("ascii")
        formats.append(im.format)
        sizes[digest] = ImageOps.exif_transpose(im).size
assert len(sizes) == 85, len(sizes)
assert formats.count("JPEG") == 71 and formats.count("PNG") == 14
print("PASS 71 JPEGs and 14 PNGs decoded with matching MIME types and EXIF orientation applied", flush=True)
# Relocate the HTML to a unique path containing spaces. No relative inputs
# accompany the page. Only the test harness can read the canonical reference.
with TemporaryDirectory(prefix="Isolated review ", dir=here) as tmp:
    relocated = Path(tmp) / "Moved review.html"
    relocated.write_bytes(html)
    subprocess.run(["node", str(here / "test_ui.cjs"), str(relocated)],
                   cwd=tmp, input=json.dumps(sizes), text=True, check=True)

