"""External checks use synthetic inputs and never load remote files."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from leafy_ai.vision import sha256


@pytest.fixture
def external(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import rice_external

    photo = tmp_path / "photo.png"
    raw = tmp_path / "raw.png"
    mask = tmp_path / "mask.png"
    Image.new("RGB", (2, 1)).save(photo)
    Image.fromarray(np.array([[82, 0]], dtype=np.uint8)).save(raw)
    Image.fromarray(np.array([[255, 0]], dtype=np.uint8)).save(mask)
    row = dict(
        id="PS75",
        source="PS",
        split="validation",
        image=photo.name,
        raw_mask=raw.name,
        binary_mask=mask.name,
        image_sha256=sha256(photo),
        mask_sha256=sha256(raw),
    )
    pd.DataFrame(
        [
            row,
            dict(row, id="PS03", split="test", image="never.png"),
            dict(row, id="RB07", source="RB", split="train", image="skip.png"),
        ]
    ).to_csv(tmp_path / "masks.csv", index=False)
    return rice_external


def test_source_validation_only(external, tmp_path):
    assert external.validation(tmp_path).id.tolist() == ["PS75"]


def test_wrong_binary(external, tmp_path):
    Image.new("L", (2, 1)).save(tmp_path / "mask.png")
    with pytest.raises(ValueError, match="Binary mask mismatch"):
        external.validation(tmp_path)


def test_wrong_raw(external, tmp_path):
    Image.new("L", (2, 1)).save(tmp_path / "raw.png")
    with pytest.raises(ValueError, match="checksum mismatch"):
        external.validation(tmp_path)


def test_path_outside(external, tmp_path):
    with pytest.raises(ValueError, match="outside"):
        external.local(tmp_path, "../example.png")
