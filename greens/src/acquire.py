"""Retrieve pinned inputs once. No automatic replacement of an existing file."""
import argparse
import hashlib
import json
import pathlib
import shutil
import tempfile
import subprocess
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
RELEASE = "https://data.mendeley.com/public-api/zip/84z7hs67fm/download/1"
OFFICIAL = "https://data.mendeley.com/public-api/datasets/84z7hs67fm/files?folder_id=root&version=1"
ZIP = ROOT / "data/raw/Bok_Choy_Dataset.zip"
CHECKPOINT = ROOT / "weights/mobilenet_v3_large-5c1a4163.pth"
ZSHA = "0f7bee36bddab4fcd1a35b40de8bc14d18a1ba3f35c6f397691455c650d07160"
WSHA = "5c1a416349c4cf298f2a6a5e2600ed0ee55e604713578f5e74e6bc8bcaef7997"


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected checksum for {path.name}")
    print("Verified", path.name)


def acquire(path, expected, url):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        verify(path, expected)
        return
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        download = pathlib.Path(tmp) / "release"
        subprocess.run(["curl", "-fsSL", "--retry", "2", "-o", str(download), url], check=True)
        if path == ZIP:
            with zipfile.ZipFile(download) as archive:
                member, = [p for p in archive.namelist() if p.endswith("/" + ZIP.name)]
                download = pathlib.Path(tmp) / ZIP.name
                with archive.open(member) as src, download.open("xb") as out:
                    shutil.copyfileobj(src, out)
        verify(download, expected)
        download.rename(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-publisher", action="store_true")
    args = parser.parse_args()
    if args.verify_publisher:
        metadata = json.loads(subprocess.check_output(["curl", "-fsSL", OFFICIAL]))
        item, = [v for v in metadata if v["filename"] == ZIP.name]
        if item["content_details"]["sha256_hash"] != ZSHA:
            raise ValueError("Publisher checksum changed")
    acquire(ZIP, ZSHA, RELEASE)
    acquire(CHECKPOINT, WSHA, "https://download.pytorch.org/models/" + CHECKPOINT.name)
