"""Three fixed seeds. No validation feedback. Run from greens/ using python src/train.py."""
import argparse
import csv
import json
import time
from pathlib import Path

import torch
import torchvision
from safetensors.torch import save_file
from torch.nn import functional as F

from data import ROOT, WEIGHTS, prepare
from model import Pyramid, encoder, features, turn


def run(dest):
    torch.set_num_threads(4)
    dest.mkdir(parents=True, exist_ok=False)
    ids, x, y = prepare()
    train = torch.tensor([i for i, r in enumerate(ids) if r[1] == "train"])
    valid = torch.tensor([i for i, r in enumerate(ids) if r[1] == "val"])
    with (dest / "split.csv").open("w", newline="") as f:
        csv.writer(f).writerows([["photo_id","split","plant_count","positive_px","mask_sha256"], *ids])
    enc = encoder(WEIGHTS)
    print(torch.__version__, torchvision.__version__, len(train), len(valid), flush=True)
    for seed in range(3):
        folder = dest / f"seed_{seed}"
        folder.mkdir()
        history = []
        torch.manual_seed(seed)
        net = Pyramid().to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 24, 6e-5)
        start = time.time()
        for epoch in range(24):
            total = 0.0
            net.train()
            for idx in train[torch.randperm(len(train))].split(8):
                a = (0, 5, 2, 7)[torch.randint(4, ()).item()]
                t = turn(y[idx].float(), a)
                f = features(
                    enc,
                    turn(x[idx].float() / 255, a).contiguous(
                        memory_format=torch.channels_last
                    ),
                )
                out = net(f)
                p = out.sigmoid()
                ce = F.binary_cross_entropy_with_logits(
                    out, t, pos_weight=torch.tensor(3.0)
                )
                dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)
                opt.zero_grad(set_to_none=True)
                (ce + dice).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5)
                opt.step()
                total += float((ce + dice).detach()) * len(idx)
            sched.step()
            record = {"seed": seed, "epoch": epoch + 1, "loss": total / len(train),
                      "elapsed_s": round(time.time() - start, 2)}
            history.append(record)
            print(json.dumps(record), flush=True)
            (folder / "history.json").write_text(json.dumps(history, indent=2))
        net.eval()
        save_file({k: v.contiguous() for k, v in net.state_dict().items()}, folder / "decoder.safetensors")
        with torch.no_grad(), (folder / "counts.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["photo_id", "tp", "fp", "fn"])
            for idx in valid.split(8):
                pred = net(features(enc, x[idx].float() / 255)).sigmoid() >= 0.85
                for i, p, t in zip(idx, pred, y[idx].bool(), strict=True):
                    writer.writerow([ids[i][0], int((p & t).sum()), int((p & ~t).sum()), int((~p & t).sum())])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "runs/bok_v1")
    run(parser.parse_args().out)
