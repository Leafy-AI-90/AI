"""Build portable offline review screen from local images and optional masks."""

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
FIELDS = "image_id photo source source_url licence crop plant_id leaf_id day angle sample_id duplicate_group leaf_mask_path spot_mask_path source_label treatment_n_pct tissue_n tissue_n_unit chlorophyll chlorophyll_unit reference_method reviewer_status".split()
TAGS = ["yellowing", "visible_spots", "blur", "glare"]
FIELDS.extend(prefix + t for prefix in ["proposed_", "approved_"] for t in TAGS)


def encode(im):
    buf = io.BytesIO()
    im.thumbnail((720, 720))
    im.save(buf, format="JPEG", quality=91)
    return base64.b64encode(buf.getvalue()).decode()


def review(frame, out):
    if frame.image_id.duplicated().any() or frame.image_id.eq("").any():
        raise ValueError("Require unique image IDs")
    items = []
    for row in frame.fillna("").to_dict("records"):
        im = ImageOps.exif_transpose(Image.open(ROOT / row["photo"])).convert("RGB")
        overlay = im.copy()
        for key, color in [("leaf_mask_path", "#00dab2"), ("spot_mask_path", "#ff1670")]:
            if row.get(key):
                mask = Image.open(ROOT / row[key]).convert("L")
                if mask.size != im.size:
                    raise ValueError("Check mask alignment")
                overlay = Image.composite(
                    Image.blend(overlay, Image.new("RGB", im.size, color), 0.5), overlay, mask
                )
        items.append(dict(info=row, photo=encode(im), marked=encode(overlay)))
    if not items:
        raise ValueError("No photos")
    template = (ROOT / "scripts/review.html").read_text(encoding="utf8")
    out.write_text(
        template.replace("/*ROWS*/", json.dumps(items).replace("<", r"\u003c")), encoding="utf8"
    )


def practice(frame, out):
    """Fit full chart first, then restrict leaf selection to supplied crop rectangle."""
    from scipy.ndimage import laplace

    from leafy_ai.colour_correction import apply_ccm, detect_patches, fit_ccm, reference_linear_rgb
    from leafy_ai.segmentation import leaf_mask

    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for j, r in enumerate(frame.to_dict("records")):
        im = ImageOps.exif_transpose(Image.open(ROOT / r["photo"])).convert("RGB")
        patches = detect_patches(np.asarray(im))
        x, y, w, h = [int(r[k]) for k in ["x", "y", "width", "height"]]
        if min(x, y) < 0 or min(w, h) <= 0 or x + w > im.width or y + h > im.height:
            raise ValueError("Bad leaf ROI")
        rgb = np.asarray(im)[y : y + h, x : x + w]
        if patches is not None:
            fit = fit_ccm(patches, reference_linear_rgb())
            rgb = apply_ccm(rgb, fit.matrix)
            r["chart_rmse"] = fit.rmse
        else:
            r["chart_rmse"] = ""
        mask = leaf_mask(rgb, largest_only=True)
        if not mask.any():
            raise ValueError(f"Empty mask for {r['image_id']}")
        lum = rgb.astype(float).mean(-1)
        r["sharpness"] = float(laplace(lum)[mask].var())
        r["glare_fraction"] = float((rgb[mask].min(1) > 248).mean())
        r["leaf_fraction"] = float(mask.mean())
        r["proposed_glare"] = "present" if r["glare_fraction"] > 0.01 else "uncertain"
        r["proposed_blur"] = "uncertain"
        r["proposed_visible_spots"] = "uncertain"
        red, green, blue = rgb[mask].astype(float).T
        r["yellow_fraction"] = float(((red > 0.92 * green) & (green > 1.4 * blue)).mean())
        r["proposed_yellowing"] = (
            "present" if patches is not None and r["yellow_fraction"] > 0.1 else "uncertain"
        )
        r["tissue_n"] = r["chlorophyll"] = ""
        r["source"] = "practice"
        full = np.zeros((im.height, im.width), np.uint8)
        full[y : y + h, x : x + w] = mask * 255
        path = out / f"{j}_mask.png"
        Image.fromarray(full).save(path)
        r["leaf_mask_path"] = str(path)
        Image.fromarray(np.where(mask[:, :, None], rgb, 0)).save(out / f"{j}_leaf.png")
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--practice", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/review")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(columns=FIELDS).to_csv(out / "annotations.csv", index=False)
    if args.csv:
        f = pd.read_csv(args.csv, dtype=str, keep_default_na=False)
        if args.practice:
            f = practice(f, out / "masks")
    else:
        f = pd.concat(
            [pd.read_csv(ROOT / f"runs/rice/{s}_spot.csv") for s in ["train", "validation"]]
        )
        f = f.rename(
            columns={"pair": "image_id", "mask": "spot_mask_path", "group_id": "duplicate_group"}
        )
        f["source"] = "Sethy 2020 / Zinsou & Houndji 2025"
        f["source_url"] = (
            "https://doi.org/10.17632/fwcj7stb8r.1 | https://doi.org/10.17632/92jc6w6mcy.1"
        )
        f["licence"] = "CC BY 4.0"
        f["crop"] = "rice"
        f["proposed_visible_spots"] = "present"
        f = f.reindex(columns=FIELDS, fill_value="")
    f.to_csv(out / "queue.csv", index=False)
    review(f, out / "review.html")


if __name__ == "__main__":
    main()
