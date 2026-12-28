"""Exploratory inference from a photograph using the two frozen reference networks."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from regional import filter_mask

HERE = Path(__file__).resolve().parent
# The prior network imports RicePilot/Training/fit.py by its short name.
sys.path[:] = [p for p in sys.path if Path(p).resolve() != HERE]
sys.path.insert(0, str(HERE.parent / "Training"))
from live import load_arm, model, forward, read_image, inp, Image, filtered, alert, policy, torch


@torch.inference_mode()
def predict(im, grid=512):
    lock = json.loads((HERE / "lock.json").read_text())
    for name in ["regional.py", "frozen.json"]:
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != lock["sha256"][name]:
            raise ValueError("Verifier hash mismatch")
    e, head = load_arm("A")[:2]
    features = []

    def collect(module, args):
        features.extend(x[0].numpy() for x in args[0])

    hook = head.register_forward_pre_hook(collect)
    try:
        raw = forward(e, head, inp(im, 512)[None])[0, 0].numpy()
    finally:
        hook.remove()
    e2, h2 = model("res256")[:2]
    context = forward(e2, h2, inp(im, 256)[None])[0, 0].numpy()
    before = filtered(raw, context, im, 128)[0]
    native = filtered(raw, context, im, 512)[0] if grid == 512 else None
    prob = policy.project(raw, 128)
    screen = filter_mask(im, before, prob, features)
    pred = screen if grid == 128 else filter_mask(im, before, prob, features, native)
    assert np.array_equal(pred, before if grid == 128 else native) or not pred.any()
    return pred, dict(experiment="Regional_embeddings", grid=grid, pixels=int(pred.sum()),
                      baseline_alert=bool(alert(before)), alert=bool(alert(screen)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("photo", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--decode", choices=["native", "screen"], default="native")
    p.add_argument("--grid", choices=[128, 512], type=int, default=512)
    args = p.parse_args()
    if args.output.suffix.lower() != ".png" or args.output.exists():
        p.error("Provide an unused PNG output path")
    mask, stats = predict(read_image(args.photo, args.decode), args.grid)
    with args.output.open("xb") as stream:
        Image.fromarray(mask.astype(np.uint8) * 255).save(stream, format="PNG")
    print(json.dumps(dict(**stats, decode=args.decode)))
