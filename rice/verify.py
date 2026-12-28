"""Verify archived rice research files without loading model code or weights."""

import ast
import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def rows(path: str) -> list[dict[str, str]]:
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def main() -> None:
    files = rows("MANIFEST.csv")
    names = set()
    digests = set()
    for record in files:
        name = record["path"]
        path = (ROOT / name).resolve()
        if name in names or not path.is_relative_to(ROOT):
            raise ValueError(f"Invalid archive entry {name}")
        names.add(name)
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != record["sha256"] or len(data) != int(record["bytes"]):
            raise ValueError(f"Integrity mismatch in {name}")
        digests.add(digest)
        if path.suffix == ".py":
            ast.parse(data, filename=name)
    section = "Outputs/34_Benchmark/"
    alerts = {
        (r["model"], r["label"]): int(r["alerts"])
        for r in rows(section + "alert_counts.csv")
    }
    for entry in rows(section + "grouped_counts.csv"):
        key = "split_" + entry["split"]
        for label in ("Healthy", "Blast"):
            if alerts[key, label] != int(entry[label.lower()]):
                raise ValueError(f"Grouped count mismatch in {key}")
    print(f"Verified {len(names)} paths and {len(digests)} distinct hashes.")


if __name__ == "__main__":
    main()
