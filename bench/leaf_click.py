"""Compare matched selected object models with and without a spatial prompt."""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from common import partition, rows
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt
from torch import nn
from torch.nn import functional as F


def block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1, bias=False),
        nn.BatchNorm2d(o),
        nn.ReLU(),
        nn.Conv2d(o, o, 3, padding=1, bias=False),
        nn.BatchNorm2d(o),
        nn.ReLU(),
    )


class ClickNet(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.register_buffer("axis", (torch.arange(n) + 0.5) / n)
        self.down = nn.ModuleList(
            [block(6, 12), block(12, 20), block(20, 32), block(32, 48)]
        )
        self.up = nn.ModuleList([block(80, 32), block(52, 20), block(32, 12)])
        self.out = nn.Conv2d(12, 1, 1)

    def forward(self, rgb, click):
        d = (self.axis[None, None, None, :] - click[:, 0, None, None, None]) ** 2 + (
            self.axis[None, None, :, None] - click[:, 1, None, None, None]
        ) ** 2
        x = torch.cat([rgb, torch.exp(-d * 500), torch.exp(-d * 32), d], 1)
        skips = []
        for layer in self.down:
            x = layer(F.avg_pool2d(x, 2))
            skips.append(x)
        for layer, y in zip(self.up, skips[-2::-1]):
            x = layer(torch.cat([F.interpolate(x, scale_factor=2), y], 1))
        return F.interpolate(
            self.out(x), scale_factor=2, mode="bilinear", align_corners=False
        )


def data(a):
    s = partition()
    group = defaultdict(list)
    for r in rows("leaf/leaf_outlines_v2.csv"):
        i = r["photo_id"]
        if (
            (r["source_dataset"] == "bokchoy") != (a.crop == "bok")
            or i not in s
            or s[i][0] == "locked"
        ):
            continue
        group[i, r["spot_number"]].append(r)
    cache = {}
    out = []
    for (i, k), parts in group.items():
        r = parts[0]
        if i not in cache:
            with Image.open(Path(a.photos) / (i + ".jpg")) as im:
                assert im.size == (int(r["width_px"]), int(r["height_px"]))
                cache[i] = np.asarray(im.convert("RGB").resize((a.size, a.size)))
        m = Image.new("L", (int(r["width_px"]), int(r["height_px"])))
        for p in parts:
            ImageDraw.Draw(m).polygon(json.loads(p["polygon"]), 1)
        y = np.asarray(m.resize((a.size, a.size), Image.Resampling.NEAREST))
        if not y.any():
            raise ValueError((i, k, "empty"))
        dist = distance_transform_edt(y)
        pts = (np.argwhere(dist >= max(1, dist.max() * 0.35))[:, ::-1] + 0.5) / a.size
        out.append((i, k, r["source_dataset"], *s[i], cache[i], y, pts))
    return out


def run(a):
    torch.set_num_threads(2)
    folder = Path(a.out)
    folder.mkdir(parents=True, exist_ok=False)
    items = data(a)
    print(Counter((r[2], r[3]) for r in items), flush=True)
    train = [j for j, r in enumerate(items) if r[3] == "train"]
    val = [j for j, r in enumerate(items) if r[3] == "val"]
    assert (
        train and val and not {items[j][4] for j in train} & {items[j][4] for j in val}
    )
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    model = ClickNet(a.size).to(dev, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)

    def batch(ids, epoch, training):
        x = (
            torch.from_numpy(np.stack([items[j][5] for j in ids]))
            .permute(0, 3, 1, 2)
            .to(dev)
            .float()
            / 255
        )
        y = (
            torch.from_numpy(np.stack([items[j][6] for j in ids]))[:, None]
            .to(dev)
            .float()
        )
        pts = np.stack(
            [
                (rng if training else random.Random(j * 10 + epoch)).choice(items[j][7])
                for j in ids
            ]
        )
        c = torch.tensor(pts, dtype=torch.float32, device=dev)
        if training and rng.random() < 0.5:
            x, y = x.flip(3), y.flip(3)
            c[:, 0] = 1 - c[:, 0]
        if a.control:
            c.fill_(0.5)
        return x, y, c

    for e in range(a.epochs):
        model.train()
        rng.shuffle(train)
        for j in range(0, len(train), 12):
            x, y, c = batch(train[j : j + 12], e, True)
            opt.zero_grad()
            z = model(x, c)
            p = z.sigmoid()
            loss = (
                F.binary_cross_entropy_with_logits(z, y)
                + 1
                - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
            )
            loss.backward()
            opt.step()
        sched.step()
        print(e + 1, float(loss.detach()), flush=True)
    model.eval()
    scores = []
    with torch.no_grad():
        for repeat in range(3):
            for j in range(0, len(val), 12):
                ids = val[j : j + 12]
                x, y, c = batch(ids, repeat, False)
                p = model(x, c).sigmoid() >= 0.5
                for i, h, t in zip(ids, p, y.bool()):
                    scores.append(
                        [*items[i][:5], repeat, int((h & t).sum()), int((h | t).sum())]
                    )
    (folder / "validation.json").write_text(
        json.dumps({"config": vars(a), "rows": scores})
    )
    torch.save(model.state_dict(), folder / "new.pt")
    if not a.control and a.export:
        import onnxruntime as ort

        graph = folder / "model.onnx"
        model.cpu()
        wrapper = Prob(model).eval()
        inputs = (x[:1].cpu(), c[:1].cpu())
        torch.onnx.export(
            wrapper,
            inputs,
            graph,
            input_names=["rgb", "click"],
            output_names=["probability"],
            dynamo=False,
            opset_version=17,
        )
        sess = ort.InferenceSession(str(graph), providers=["CPUExecutionProvider"])
        for pt in (inputs[1], torch.tensor([[0.25, 0.75]])):
            got = sess.run(None, {"rgb": inputs[0].numpy(), "click": pt.numpy()})[0]
            np.testing.assert_allclose(
                got, wrapper(inputs[0], pt).detach().numpy(), atol=2e-5
            )
        print("ONNX parity passed")


class Prob(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, rgb, click):
        return self.model(rgb, click).sigmoid()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--photos", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--crop", choices=["rice", "bok"], default="rice")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--control", action="store_true")
    p.add_argument("--export", action="store_true")
    run(p.parse_args())
