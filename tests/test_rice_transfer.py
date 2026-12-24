"""Synthetic checks plus review metadata only. No external data access."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def rice(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import rice_compare
    import rice_transfer

    return rice_transfer, rice_compare


def test_views_and_sizes(rice):
    mod, _ = rice
    x = torch.arange(2 * 3 * 12 * 13).reshape(2, 3, 12, 13)
    for i in range(8):
        assert torch.equal(mod.undo(mod.turn(x, i), i), x)
    with torch.inference_mode():
        skips = [
            torch.zeros(1, c, s, s)
            for c, s in zip([19, 24, 40, 112, 160], [32, 16, 8, 4, 2], strict=True)
        ]
        for cls in (mod.Decoder, mod.Pyramid):
            assert cls().eval()(skips).shape == (1, 1, 64, 64)


def test_counts(rice):
    _, mod = rice
    ref = np.zeros((10, 10), bool)
    ref[1:3, 1:3] = True
    ref[6:9, 6:9] = True
    pr = np.zeros_like(ref)
    pr[1:2, 1:3] = True
    pr[8, 1] = True
    assert mod.counts(ref, pr) == dict(components=2, found=1, proposed=2)
    assert mod.counts(ref, np.zeros_like(ref)) == dict(components=2, found=0, proposed=0)
    assert mod.counts(pr, pr)["found"] == 2


def test_review_metadata(rice):
    mod, _ = rice
    df = pd.read_csv(ROOT / "data/rice_refinement.csv")
    assert df.action.value_counts().to_dict() == dict(skip=18, trace=6, source=6, exclude=8)
    v = pd.read_csv(ROOT / "data/rice_review.csv").query('split=="validation"')
    assert not set(df.sha256) & set(v.sha256)
    for poly in df[df.action == "trace"].polygons_xy_360:
        assert mod.draw_mask(poly).getextrema() == (0, 255)
    with pytest.raises(ValueError):
        mod.draw_mask("0 0 2 3 361 10")


def test_guard_families(rice, tmp_path, monkeypatch):
    mod, _ = rice
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "runs/rice").mkdir(parents=True)
    df = pd.DataFrame(
        [dict(pair="old", split="validation", family="same", group_id=1, sha256="old")]
    )
    add = pd.DataFrame(
        [dict(pair="new", split="train", family="same", group_id=2, sha256="new", usable=True)]
    )
    add.to_csv(tmp_path / "runs/rice/pairs.csv", index=False)
    add[["pair", "sha256"]].assign(action="source").to_csv(
        tmp_path / "data/rice_refinement.csv", index=False
    )
    with pytest.raises(ValueError, match="overlapping"):
        mod.refine(df)
    df[["pair", "sha256"]].assign(action="exclude").to_csv(
        tmp_path / "data/rice_refinement.csv", index=False
    )
    with pytest.raises(ValueError, match="Never remove"):
        mod.refine(df)
