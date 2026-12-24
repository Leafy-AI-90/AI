"""Public pilots must keep repeated observations and validation records together."""

from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name,counts", [("greens", (59, 24)), ("lettuce", (142, 61))])
def test_public_groups(monkeypatch, name, counts):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from train_public import verify

    frame = pd.read_csv(ROOT / f"data/{name}_review.csv").query('review=="foliage"').copy()
    assert tuple(frame.split.value_counts()[["train", "validation"]]) == counts
    assert frame.sha256.is_unique
    verify(frame, name)
    i = frame.query('split=="validation"').index[0]
    frame.loc[i, "group_id"] = frame.query('split=="train"').group_id.iloc[0]
    with pytest.raises(ValueError, match="overlap"):
        verify(frame, name)


def test_outlines(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from leaf_crop import crop

    df = pd.read_csv(ROOT / "data/leaf_outlines.csv")
    assert df.id.is_unique
    records = pd.read_csv(ROOT / "data/greens_review.csv").query("review=='foliage'")
    assert set(df.id) <= set(records.id)
    for s in df.vertices_xy_200:
        _, mask, _ = crop(Image.new("RGB", (300, 200)), list(map(int, s.split())))
        assert mask.getextrema() == (0, 255)
    with pytest.raises(ValueError):
        crop(Image.new("RGB", (10, 10)), [0, 0, 2, 2, 300, -2])


def test_rice_extension():
    old = pd.read_csv(ROOT / "data/rice_review.csv")
    new = pd.read_csv(ROOT / "data/rice_extra.csv")
    assert len(new) == 140 and new.use_for_pilot.sum() == 94
    assert set(new.split) == {"train"}
    assert not set(new.sha256) & set(old.sha256)
    assert new.sha256.is_unique


def test_yellow_labels():
    table = pd.read_csv(ROOT / "data/lettuce_review.csv")
    accepted = table[table.visible_yellow.isin(["yellow_visible", "no_clear_yellow"])]
    assert len(accepted) == 186 and accepted.review.eq("foliage").all()
    assert accepted.groupby("group_id").split.nunique().max() == 1
