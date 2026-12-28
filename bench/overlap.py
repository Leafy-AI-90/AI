"""Compare tile stitching on exactly the same weights and dev frames."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from models import Challenger
from train import evaluate

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("--overlap", type=int, default=64)
    parser.add_argument("--frames", type=Path, default=Path("frames"))
    args = parser.parse_args()
    run = json.loads((args.base / "run.json").read_text())
    cfg = SimpleNamespace(**run["config"])
    assert not cfg.pilot and 0 < args.overlap <= cfg.size * 7 // 8
    cfg.overlap = args.overlap
    cfg.frames = args.frames
    records = json.loads((args.frames / "frames.json").read_text())
    valid = [r for r in records if r["split"] == "val"]
    assert {(r["id"], r["group"]) for r in valid} == {
        (r[0], r[2]) for r in run["validation"]
    }
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(1)
    net = Challenger(cfg.arch, False)
    net.load_state_dict(
        torch.load(args.base / "new.pt", weights_only=True, map_location="cpu")
    )
    net.to(device, memory_format=torch.channels_last)
    result = evaluate(net, cfg, valid, device)
    with args.result.open("x") as f:
        json.dump(
            {
                "config": vars(cfg),
                "validation_frames": len(valid),
                "validation": result,
                "weights": str(args.base / "new.pt"),
            },
            f,
            default=str,
        )
