"""Create an experimental app v2 bundle after checking the ONNX session."""

import argparse
import datetime
import json
import zipfile
from pathlib import Path

import numpy as np
import onnxruntime as ort


def pack(folder):
    data = json.loads((folder / "validation.json").read_text())
    a = data["config"]
    assert a["crop"] == "rice" and not a["control"] and data["rows"]
    n = a["size"]
    graph = folder / "model.onnx"
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(graph), so, providers=["CPUExecutionProvider"])
    assert {i.name: i.shape for i in sess.get_inputs()} == {
        "rgb": [1, 3, n, n],
        "click": [1, 2],
    }
    assert [i.name for i in sess.get_outputs()] == ["probability"]
    x = np.random.default_rng(42).random((1, 3, n, n), dtype="f")
    results = []
    for pt in (0.15, 0.8):
        p = sess.run(None, {"rgb": x, "click": np.array([[pt, 0.5]], "f")})[0]
        assert p.shape == (1, 1, n, n) and p.min() >= 0 and p.max() <= 1
        results.append(p)
    assert not np.array_equal(*results)
    date = datetime.date.fromtimestamp((folder / "new.pt").stat().st_mtime)
    meta = {
        "format": "leafy-rgb-v2",
        "role": "leaf",
        "version": ("wide-" if a.get("context") else "")
        + f"rice-tap-pilot-{n}-s{a['seed']}",
        "trained": date.isoformat(),
        "mode": "frame",
        "size": n,
        "threshold": 0.5,
        "click": "click",
        "input": "rgb",
        "output": "probability",
    }
    with zipfile.ZipFile(
        folder / "RiceTapPilot.zip", "x", compression=zipfile.ZIP_DEFLATED
    ) as z:
        z.write(graph, "model.onnx")
        z.writestr("metadata.json", json.dumps(meta))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    pack(p.parse_args().folder)
