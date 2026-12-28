"""Generate proportional review proxies. Polygon positions refer to these pixels."""
from PIL import Image,ImageOps
from pathlib import Path
for path in sorted(Path('photos').glob('*.jpg')):
    file=Path('queue')/path.name
    if file.exists(): continue
    try:
        with Image.open(path) as source:
            p=ImageOps.exif_transpose(source).convert('RGB')
            p.thumbnail((700,700), Image.Resampling.LANCZOS)
            p.save(file, quality=95,subsampling=0)
    except (ValueError,OSError) as err:
        print(path,err)
