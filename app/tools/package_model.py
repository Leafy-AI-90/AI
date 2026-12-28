"""Package an already exported ONNX graph without any training dependencies."""
import argparse
import json
import zipfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    meta = json.loads(args.metadata.read_text(encoding="utf-8"))
    if meta.get("format") not in {"leafy-rgb-v1", "leafy-rgb-v2"}:
        parser.error("Unknown metadata format")
    if meta["format"] == "leafy-rgb-v2" and meta.get("role") not in {"leaf", "lesion"}:
        parser.error("Expected role leaf or lesion")
    if args.metadata.stat().st_size >= 4096 or args.graph.stat().st_size + args.metadata.stat().st_size + 512 >= 32 * 1024**2:
        parser.error("Metadata must be under 4096 bytes and package under 32 MiB")
    with zipfile.ZipFile(args.destination, "x", compression=zipfile.ZIP_STORED) as archive:
        archive.write(args.graph, "model.onnx")
        archive.write(args.metadata, "metadata.json")


if __name__ == "__main__":
    main()
