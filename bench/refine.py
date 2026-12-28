"""Small paired prompt correction study. Never alter original weights."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from common import partition, rows
from leaf_click import ClickNet, Prob, data
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt
from torch.nn import functional as F


class WideContext(torch.nn.Module):
    """Extend spatial context on 16 by 16 features, starting from identity."""

    def __init__(self):
        super().__init__()
        self.residual = torch.nn.Sequential(
            torch.nn.Conv2d(48, 48, 3, padding=2, dilation=2),
            torch.nn.ReLU(),
            torch.nn.Conv2d(48, 48, 3, padding=4, dilation=4),
        )
        torch.nn.init.zeros_(self.residual[-1].weight)
        torch.nn.init.zeros_(self.residual[-1].bias)

    def forward(self, x):
        return x + self.residual(x)


def run(a):
    torch.set_num_threads(1)
    cfg = json.loads((a.base / "validation.json").read_text())["config"]
    assert cfg["size"] == 256 and cfg["crop"] == "rice" and not cfg["control"]
    rng = random.Random(42)
    torch.manual_seed(42)
    out = a.out
    out.mkdir(exist_ok=False)
    split = partition()
    replay = data(argparse.Namespace(size=256, crop="rice", photos=a.photos))
    train = [r for r in replay if r[3] == "train"]
    val = [r for r in replay if r[3] == "val"]
    pairs = []
    audit = {"blast_106", "blast_17"}
    held = {split[i][1] for i in audit}
    for r in rows("bench/paired_blades.csv"):
        i = r["photo_id"]
        assert split[i][0] == "train" and all(t[0] != i for t in replay)
        if i in audit:
            continue
        assert split[i][1] not in held
        im = Image.open(a.photos / (i + ".jpg")).convert("RGB")
        m = Image.new("L", im.size)
        ImageDraw.Draw(m).polygon(json.loads(r["polygon"]), 1)
        y = np.asarray(m.resize((256, 256), 0))
        d = distance_transform_edt(np.pad(y, 1))[1:-1, 1:-1]
        pts = (np.argwhere(d >= 0.4 * d.max())[:, ::-1] + 0.5) / 256
        pairs.append(
            (
                i,
                r["spot_number"],
                "ricebd",
                *split[i],
                np.asarray(im.resize((256, 256))),
                y,
                pts,
            )
        )
    assert len(pairs) == 8
    net = ClickNet(256).to(memory_format=torch.channels_last)
    net.load_state_dict(
        torch.load(a.base / "new.pt", map_location="cpu", weights_only=True)
    )
    if a.context:
        net.down[-1] = torch.nn.Sequential(net.down[-1], WideContext())
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr)

    def batch(items, randomizer):
        x = (
            torch.tensor(np.stack([r[5] for r in items])).permute(0, 3, 1, 2).float()
            / 255
        )
        y = torch.tensor(np.stack([r[6] for r in items]))[:, None].float()
        c = torch.tensor(
            np.stack([randomizer.choice(r[7]) for r in items]), dtype=torch.float32
        )
        return x, y, c

    for step in range(a.steps):
        j = rng.randrange(4) * 2
        assert pairs[j][0] == pairs[j + 1][0]
        x, y, c = batch(pairs[j : j + 2] + rng.sample(train, 4), rng)
        if rng.random() < 0.5:
            x, y = x.flip(3), y.flip(3)
            c[:, 0] = 1 - c[:, 0]
        opt.zero_grad()
        z = net(x, c)
        p = z.sigmoid()
        dice = 1 - (2 * (p * y).sum((1, 2, 3)) + 1) / ((p + y).sum((1, 2, 3)) + 1)
        wrong = (p[:2] * y[:2].flip(0)).sum() / y[:2].sum()
        loss = (
            F.binary_cross_entropy_with_logits(z, y) + dice.mean() + a.penalty * wrong
        )
        loss.backward()
        opt.step()
        if step % 10 == 0:
            print(step, flush=True)
    net.eval()
    torch.save(net.state_dict(), out / "new.pt")
    scores = []
    with torch.no_grad():
        for repeat in range(3):
            for r in val:
                x, y, c = batch([r], random.Random(replay.index(r) * 10 + repeat))
                p = net(x, c).sigmoid() >= 0.5
                scores.append(
                    [
                        *r[:5],
                        repeat,
                        int((p & y.bool()).sum()),
                        int((p | y.bool()).sum()),
                    ]
                )
    cfg.update(
        correction_steps=a.steps,
        context=a.context,
        penalty=a.penalty,
        lr=a.lr,
        correction_subjects=sorted({r[0] for r in pairs}),
        diagnostic_only=sorted(audit),
    )
    (out / "validation.json").write_text(json.dumps({"config": cfg, "rows": scores}))
    wrapper = Prob(net).eval()
    graph = out / "model.onnx"
    torch.onnx.export(
        wrapper,
        (x, c),
        graph,
        input_names=["rgb", "click"],
        output_names=["probability"],
        dynamo=False,
        opset_version=17,
    )
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(graph), options)
    for pt in (c, torch.tensor([[0.25, 0.75]])):
        got = sess.run(None, {"rgb": x.numpy(), "click": pt.numpy()})[0]
        np.testing.assert_allclose(got, wrapper(x, pt).detach().numpy(), atol=2e-5)
    print("ONNX parity passed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--context", action="store_true")
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--penalty", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=0.0007)
    for k in ("photos", "base", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    run(p.parse_args())
