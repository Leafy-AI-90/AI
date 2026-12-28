"""Fetch pinned public data without copying images into Git."""

import argparse
import hashlib
import shutil
import subprocess
import zipfile
from pathlib import Path

from common import rows


def fetch(url, target):
    if target.exists():
        return
    temp = target.with_suffix(".part")
    subprocess.run(
        ["curl", "-fLsS", "--retry", "3", "-A", "Leafy", "-o", str(temp), url],
        check=True,
    )
    temp.rename(target)


def verify(path, digest):
    with path.open("rb") as h:
        if (
            hashlib.file_digest(h, "md5" if len(digest) == 32 else "sha256").hexdigest()
            != digest
        ):
            raise ValueError(f"Archive digest mismatch: {path}")


def extract(path, ids, folder, pattern=""):
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as z:
        found = set()
        for name in z.namelist():
            i = Path(name).stem
            if i in ids and pattern in name and name.lower().endswith(".jpg"):
                if i in found:
                    raise ValueError(i)
                (folder / (i + ".jpg")).write_bytes(z.read(name))
                found.add(i)
        if ids != found:
            raise ValueError(sorted(ids - found)[:5])


def rice():
    d = Path("downloads")
    d.mkdir(exist_ok=True)
    inner = d / "RiceLeafDiseaseBD.zip"
    if not inner.exists():
        outer = d / "ricebd.zip"
        fetch("https://data.mendeley.com/public-api/zip/86s4jzj2m4/download/3", outer)
        with zipfile.ZipFile(outer) as z:
            (key,) = [n for n in z.namelist() if n.endswith("RiceLeafDiseaseBD.zip")]
            with z.open(key) as src, inner.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    verify(inner, "00999f0aa30d7063fe32befefd51317b9a7cb0f8fdf0ed1e1df165eebf47110e")
    pd = d / "paddy.zip"
    fetch(
        "https://www.kaggle.com/api/v1/datasets/download/gouranshagarwal/paddy-disease",
        pd,
    )
    verify(pd, "fb061518cafbcc8d36e1179bb1b70a7c")
    ids = {
        r["photo"]
        for r in rows("data/rice_round2_split.csv")
        if r["source"] in ("ricebd", "paddydoctor")
    }
    ids.update(
        r["photo_id"] for r in rows("leaf/base/split.csv") if r["source"] != "bokchoy"
    )
    extract(
        inner,
        {i for i in ids if i.startswith("blast_")},
        Path("photos"),
        "Original images/",
    )
    extract(pd, {i for i in ids if i.startswith("PDD")}, Path("photos"))


def bok():
    z = Path("bok.zip")
    fetch(
        "https://data.mendeley.com/public-files/datasets/84z7hs67fm/files/d3bb4be7-10e0-4de1-9cb9-97f7a3c0f499/file_downloaded",
        z,
    )
    verify(z, "0f7bee36bddab4fcd1a35b40de8bc14d18a1ba3f35c6f397691455c650d07160")
    extract(
        z,
        {
            r["photo_id"]
            for r in rows("leaf/base/split.csv")
            if r["source"] == "bokchoy"
        },
        Path("Bok_Choy_Dataset/images"),
        "/images/",
    )


def triage():
    d = Path("labels")
    d.mkdir(exist_ok=True)
    for f, sha in [
        ("outlines", "2b3b1cb9fe7c09935cebdeff41ec1289084f5ba4"),
        ("uncertain", "cb5c94175aa510752900647583aa230ab85a75eb"),
        ("backlog_triage", "ac8e7ae8aa1bf9bce7ccdb892ad09fc56595ccf5"),
    ]:
        path = d / (f + ".csv")
        fetch(
            "https://raw.githubusercontent.com/Leafy-AI-90/AI/e743441a5557071a19bb0234a77105161f860f76/data/astra_outlines_round2/"
            + path.name,
            path,
        )
        b = path.read_bytes()
        if hashlib.sha1(("blob %d\0" % len(b)).encode() + b).hexdigest() != sha:
            raise ValueError(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("sources", nargs="+", choices=["rice", "bok", "triage"])
    for key in p.parse_args().sources:
        globals()[key]()
