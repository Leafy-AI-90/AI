"""Checks for portable run verification."""

import hashlib
from pathlib import Path

import pytest


def test_handoff_integrity(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from rice_handoff import verify

    path = tmp_path / "test.csv"
    path.write_bytes(b"id")
    index = tmp_path / "SHA256SUMS.txt"
    digest = hashlib.sha256(b"id").hexdigest()
    index.write_text(f"{digest}  test.csv\n")
    verify(tmp_path)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Checksum"):
        verify(tmp_path)
    index.write_text(f"{digest}  ../outside\n")
    with pytest.raises(ValueError, match="Unexpected"):
        verify(tmp_path)
