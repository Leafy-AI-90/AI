"""Fast checks on real split metadata and synthetic image geometry."""

import importlib.util
from collections import Counter
from pathlib import Path

import torch
from common import partition, rows


def check():
    s = partition()
    groups = {}
    for split, g in s.values():
        assert groups.setdefault(g, split) == split
    for r in rows("data/rice_round2_split.csv"):
        if r["split"] == "holdout":
            assert s[r["photo"]][0] == "locked"
    print(Counter(v[0] for v in s.values()))
    if importlib.util.find_spec("leaf_click"):
        from leaf_click import ClickNet

        net = ClickNet(128).eval()
        x = torch.rand(1, 3, 128, 128)
        with torch.no_grad():
            z = net(x, torch.tensor([[0.1, 0.2]]))
            y = net(x, torch.tensor([[0.8, 0.6]]))
        assert z.shape == (1, 1, 128, 128) and not torch.equal(z, y)
    if importlib.util.find_spec("train") and Path("bench/train.py").exists():
        import numpy as np
        from train import objective, patch

        a = patch(np.zeros((13, 17, 4), "u1"), 14, 11, 8)
        assert (a[:, :, 3] == 0).sum() == 6 and (a[:, :, 3] == 255).sum() == 58
        for name in ("dice", "tversky"):
            logits = torch.zeros((1, 1, 1, 3), requires_grad=True)
            loss = objective(logits, torch.tensor([[[[255.0, 0.0, 1.0]]]]), name)
            loss.backward()
            assert (
                logits.grad.flatten()[0] == 0
                and logits.grad.flatten()[1] > 0
                and logits.grad.flatten()[2] < 0
            )
    print("Checks passed")


if __name__ == "__main__":
    torch.set_num_threads(1)
    check()
