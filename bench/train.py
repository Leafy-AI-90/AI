"""Round 2 development benchmark. Run from repository root."""

import argparse
import json
import random
import resource
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from models import ARCH, Challenger
from torch.nn import functional as F


def patch(a, x, y, n):
    z = a[y : y + n, x : x + n]
    out = np.zeros((n, n, 4), dtype=np.uint8)
    out[:, :, 3] = 255
    out[: len(z), : z.shape[1]] = z
    return out


def open_frame(root, r):
    return np.load(root / (r["id"] + ".npy"), mmap_mode="r")


def sample(root, r, n, rng, jitter):
    a = open_frame(root, r)
    h, w = a.shape[:2]
    size = round(n * rng.uniform(0.6, 1.6)) if jitter else n
    if rng.random() < 0.75:
        cx, cy = rng.choice(r["centres"])
        x, y = [
            int(np.clip(c - rng.uniform(0.2, 0.8) * size, 0, max(0, d - size)))
            for c, d in ((cx, w), (cy, h))
        ]
    else:
        x, y = rng.randrange(max(1, w - size + 1)), rng.randrange(max(1, h - size + 1))
    t = (
        torch.from_numpy(np.rot90(patch(a, x, y, size), rng.randrange(4)).copy())
        .permute(2, 0, 1)
        .float()
    )
    if jitter:
        t = torch.cat(
            [
                F.interpolate(
                    t[None, :3], (n, n), mode="bilinear", align_corners=False
                )[0]
                * rng.uniform(0.75, 1.22),
                F.interpolate(t[None, 3:], (n, n), mode="nearest")[0],
            ]
        )
    return t


def objective(z, m, kind):
    k = m != 255
    t = (m == 1).float()
    p = z.sigmoid() * k
    tp = (p * t).sum()
    ce = F.binary_cross_entropy_with_logits(
        z, t, weight=k.float(), pos_weight=z.new_tensor(3.0), reduction="sum"
    ) / k.sum().clamp_min(1)
    if kind == "tversky":
        return (
            ce + 1 - (tp + 1) / (tp + 0.3 * (p.sum() - tp) + 0.7 * (t.sum() - tp) + 1)
        )
    return ce + 1 - (2 * tp + 1) / (p.sum() + t.sum() + 1)


@torch.no_grad()
def evaluate(net, a, valid, device):
    net.eval()
    n = a.size
    step = n - a.overlap
    v = np.maximum(0.001, np.sin(np.pi * (np.arange(n) + 0.5) / n) ** 2)

    def starts(length):
        return range(0, max(0, length - n) + step, step)

    weight = np.outer(v, v) if a.overlap else np.ones((n, n), "f")
    result = []
    for r in valid:
        f = open_frame(a.frames, r)
        h, w = f.shape[:2]
        prob = np.zeros((h, w), "f")
        norm = np.zeros_like(prob)
        coords = [(x, y) for y in starts(h) for x in starts(w)]
        for j in range(0, len(coords), a.batch):
            chunk = coords[j : j + a.batch]
            rgb = np.stack([patch(f, x, y, n)[:, :, :3] for x, y in chunk])
            pred = (
                net(torch.from_numpy(rgb).permute(0, 3, 1, 2).to(device).float() / 255)
                .sigmoid()[:, 0]
                .cpu()
                .numpy()
            )
            for (x, y), z in zip(chunk, pred):
                sl = np.s_[y : y + n, x : x + n]
                b, c = prob[sl].shape
                prob[sl] += (z * weight)[:b, :c]
                norm[sl] += weight[:b, :c]
        assert norm.min() > 0
        prob /= norm
        m = f[:, :, 3]
        for threshold in (0.3, 0.5, 0.7, 0.85):
            fg = prob >= threshold
            result.append(
                [
                    r["id"],
                    r["source"],
                    r["group"],
                    threshold,
                    int(((m == 1) & fg).sum()),
                    int(((m == 0) & fg).sum()),
                    int(((m == 1) & ~fg).sum()),
                ]
            )
    return result


def run(a):
    assert 0 <= a.overlap < a.size and a.size % 32 == 0 and a.batch >= 2
    a.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    records = json.loads((a.frames / "frames.json").read_text())
    train = [r for r in records if r["split"] == "train"]
    valid = [r for r in records if r["split"] == "val"]
    assert {r["group"] for r in train}.isdisjoint({r["group"] for r in valid})
    rng.shuffle(train)
    rng.shuffle(valid)
    if a.pilot:
        train = train[:16]
        valid = [
            next(r for r in valid if r["source"] == src)
            for src in ("ricebd", "paddydoctor")
        ]
    net = Challenger(a.arch).to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    history = []
    for e in range(a.epochs):
        net.train()
        rng.shuffle(train)
        losses = []
        for j in range(0, len(train), a.batch):
            group = train[j : j + a.batch]
            if len(group) == 1:
                group = group + [train[0]]
            t = torch.stack(
                [sample(a.frames, r, a.size, rng, a.jitter) for r in group]
            ).to(device)
            opt.zero_grad(set_to_none=True)
            z = net((t[:, :3] / 255).clamp(0, 1))
            loss = objective(z, t[:, 3:], a.loss)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        history.append(float(np.mean(losses)))
        sched.step()
        print(ARCH[a.arch], e + 1, len(train), history[-1], flush=True)
    torch.save(net.state_dict(), a.out / "new.pt")
    timings = []
    net.eval()
    with torch.no_grad():
        for _ in range(12):
            start = time.perf_counter()
            net(t[:1, :3] / 255).cpu()
            timings.append(time.perf_counter() - start)
    result = evaluate(net, a, valid, device)
    meta = {
        "config": vars(a),
        "name": ARCH[a.arch],
        "device": device,
        "torch": torch.__version__,
        "training_frames": len(train),
        "validation_frames": len(valid),
        "parameters": sum(p.numel() for p in net.parameters()),
        "trainable": sum(p.numel() for p in net.parameters() if p.requires_grad),
        "bytes": (a.out / "new.pt").stat().st_size,
        "median_seconds": statistics.median(timings[2:]),
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "gpu_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
        "training_loss": history,
        "columns": ["id", "source", "group", "threshold", "tp", "fp", "fn"],
        "validation": result,
    }
    (a.out / "run.json").write_text(json.dumps(meta, default=str))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--frames", type=Path, default=Path("frames"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arch", type=int, choices=range(14), default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--size", type=int, choices=[256, 384, 512], default=256)
    p.add_argument("--overlap", type=int, default=0)
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument("--loss", choices=["dice", "tversky"], default="dice")
    p.add_argument("--jitter", action="store_true")
    p.add_argument("--pilot", action="store_true")
    run(p.parse_args())
