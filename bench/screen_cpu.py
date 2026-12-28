"""Sequential development screen for a CPU workspace with cached weights."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ORDER = [0, 2, 1, 7, 9, 10, 3, 4, 6, 8, 5, 11, 12, 13]


def screen(root):
    root.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ, HF_HUB_OFFLINE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"
    )
    for i in ORDER:
        folder = root / f"A{i}"
        if folder.exists():
            if not (folder / "run.json").exists():
                print("Incomplete directory, retained:", folder, flush=True)
                continue
            cfg = json.loads((folder / "run.json").read_text())["config"]
            assert (
                cfg["arch"] == i
                and not cfg["pilot"]
                and cfg["epochs"] == 3
                and cfg["batch"] == 2
                and cfg["seed"] == 0
                and cfg["lr"] == 0.0003
            )
            continue
        if shutil.disk_usage(root).free < 500 * 1024**2:
            raise RuntimeError("Insufficient disk for next run")
        with (root / f"A{i}.log").open("a") as stream:
            print("Starting", i, flush=True)
            result = subprocess.run(
                [
                    sys.executable,
                    "bench/train.py",
                    "--out",
                    str(folder),
                    "--arch",
                    str(i),
                    "--epochs",
                    "3",
                    "--batch",
                    "2",
                    "--lr",
                    "0.0003",
                ],
                check=False,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
            print("Exit", i, result.returncode, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    screen(p.parse_args().root)
