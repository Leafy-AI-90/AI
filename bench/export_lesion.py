"""Experimental leaf selection app import. Never package smoke tests."""

import argparse
import datetime
import json
import zipfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from models import Challenger
from torch import nn


def export(folder, threshold):
    run = json.loads((folder / "run.json").read_text())
    config = run["config"]
    if config["pilot"] or not run["validation"] or not 0 < threshold < 1:
        raise ValueError("Require completed development run and threshold")
    n = config["size"]
    i = config["arch"]
    net = Challenger(i, False)
    net.load_state_dict(
        torch.load(folder / "new.pt", map_location="cpu", weights_only=True)
    )
    graph = nn.Sequential(net, nn.Sigmoid()).eval()
    torch.set_num_threads(2)
    inputs = [
        torch.rand(1, 3, n, n, generator=torch.Generator().manual_seed(42)),
        torch.zeros(1, 3, n, n),
    ]
    path = folder / "model.onnx"
    if path.exists():
        raise FileExistsError(path)
    torch.onnx.export(
        graph,
        inputs[0],
        path,
        input_names=["rgb"],
        output_names=["probability"],
        opset_version=17,
        dynamo=False,
    )
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    for x in inputs:
        y = session.run(None, {"rgb": x.numpy()})[0]
        np.testing.assert_allclose(y, graph(x).detach().numpy(), atol=3e-5)
        assert y.min() >= 0 and y.max() <= 1
    meta = {
        "version": f"rice-lesion-pilot-A{i}-s{config['seed']}",
        "trained": datetime.date.fromtimestamp(
            (folder / "new.pt").stat().st_mtime
        ).isoformat(),
        "format": "leafy-rgb-v2",
        "mode": "tiles",
        "size": n,
        "role": "lesion",
        "threshold": threshold,
        "overlap": config["overlap"],
        "blend": "hann" if config["overlap"] else "uniform",
    }
    with zipfile.ZipFile(
        folder / "RiceLesionPilot.zip", "x", compression=zipfile.ZIP_DEFLATED
    ) as z:
        z.write(path, "model.onnx")
        z.writestr("metadata.json", json.dumps(meta))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--threshold", required=True, type=float)
    a = p.parse_args()
    export(a.folder, a.threshold)
