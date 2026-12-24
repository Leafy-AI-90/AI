"""Synthetic fixtures exercise data boundaries only."""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image


def script(name):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).parents[1] / "scripts" / (name + ".py")
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def fixture():
    m = script("choy_phone")
    data = []
    lab = []
    for i in range(10):
        for d in [7, 14]:
            keys = dict(
                plant_id=f"P{i}", day=d, date=f"session{d}", leaf_id=f"L{d}", sample_id=f"P{i}_{d}"
            )
            lab.append(
                dict(
                    **keys,
                    treatment_n_pct=i // 5,
                    tissue_n=i + d,
                    tissue_n_unit="fixture",
                    reference_method="fixture",
                )
            )
            for k in range(3):
                data.append(
                    dict(
                        **keys,
                        angle=k,
                        source="study",
                        reviewer_status="Accept",
                        **dict.fromkeys(m.RGB, i + k),
                    )
                )
    return m, pd.DataFrame(data), pd.DataFrame(lab)


def test_angles_and_folds():
    m, x, y = fixture()
    pred, stats = m.evaluate(x, y)
    assert len(pred) == 20 and pred.fold.nunique() == 5
    assert pred.groupby("plant_id").fold.nunique().eq(1).all()
    assert len(stats) == 2 and stats.n.eq(10).all()
    with pytest.raises(ValueError):
        m.evaluate(x.iloc[1:], y)
    with pytest.raises(ValueError):
        m.evaluate(x.assign(source="practice"), y)
    with pytest.raises(ValueError):
        m.evaluate(x, y.assign(date="wrong"))
    with pytest.raises(ValueError):
        m.evaluate(x, y.assign(tissue_n=None))


def test_mask_screen(tmp_path):
    m = script("phone_review")
    p = tmp_path / "x.png"
    Image.new("RGB", (10, 10)).save(p)
    data = pd.DataFrame([dict(image_id="</script>", photo=str(p), spot_mask_path=str(p))])
    m.review(data, tmp_path / "page.html")
    assert r"\u003c/script>" in (tmp_path / "page.html").read_text()
    with pytest.raises(ValueError):
        m.review(pd.concat([data, data]), tmp_path / "no.html")


def test_rice_transform_groups():
    import numpy as np

    m = script("rice_pairs")
    x, y = np.random.default_rng(3).normal(size=(2, 12, 12, 3))
    z = m.groups(pd.DataFrame({"sha256": ["a", "b", "c", "c"]}), [x, np.rot90(x), y, y])
    assert z[0] == z[1] and z[2] == z[3] and z[0] != z[2]
