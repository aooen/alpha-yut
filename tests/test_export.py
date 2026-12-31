"""Verify the portable file format independently of the native loader."""

import hashlib
import struct
import sys

import numpy as np
import pytest

from yut import export, train
from yut.ai import DEFAULT_MODEL


def test_torch_free_export_layout_and_roundtrip(tmp_path, monkeypatch):
    def forbidden():
        pytest.fail("Unexpected call to the training runtime")

    monkeypatch.setattr(train, "check_training_runtime", forbidden)
    binary = tmp_path / "native" / "model.bin"
    npz = tmp_path / "python" / "model.npz"
    export.main(["--from-npz", str(DEFAULT_MODEL), "--bin", str(binary), "--npz", str(npz)])
    payload = binary.read_bytes()
    assert len(payload) == 160420
    with np.load(DEFAULT_MODEL, allow_pickle=False) as data:
        games = int(data["games"])
        assert struct.unpack("<8sIIIIQ", payload[:32]) == (b"ALPHAYUT", 1, 384, 96, 32, games)
        flat = np.concatenate([data[k].flatten() for k in ("w1", "b1", "w2", "b2", "w3", "b3")])
        np.testing.assert_array_equal(np.frombuffer(payload[32:], dtype="<f4"), flat)

    new = tmp_path / "second.bin"
    count, digest = export.export(npz, new, from_npz=True)
    assert count == games and digest == hashlib.sha256(payload).hexdigest()
    assert new.read_bytes() == payload
    assert "torch" not in sys.modules


def test_guard_precedes_import(tmp_path, monkeypatch):
    def guard():
        raise SystemExit("blocked")

    monkeypatch.setattr(train, "check_training_runtime", guard)
    with pytest.raises(SystemExit, match="blocked"):
        export.read_checkpoint(tmp_path / "unused.pt")
    assert "torch" not in sys.modules


@pytest.mark.parametrize(
    "name,invalid",
    [
        ("format", 2),
        ("games", -1),
        ("games", 123.4),
        ("w1", np.zeros((384, 96), dtype="f4")),
        ("b1", np.zeros(96, dtype="f8")),
        ("w3", np.zeros(32, dtype="f4")),
        ("b3", np.array([np.nan], dtype="f4")),
        ("b3", np.array([np.inf], dtype="f4")),
        ("extra", 1),
    ],
)
def test_invalid_model_preserves_existing_output(tmp_path, name, invalid):
    with np.load(DEFAULT_MODEL, allow_pickle=False) as data:
        weights = dict(data)
    weights[name] = invalid
    source = tmp_path / "bad.npz"
    np.savez(source, **weights)
    dest = tmp_path / "current.bin"
    dest.write_bytes(b"untouched")
    with pytest.raises(ValueError):
        export.export(source, dest, from_npz=True)
    assert dest.read_bytes() == b"untouched"


def test_aliasing_paths_are_forbidden(tmp_path):
    same = tmp_path / "input"
    with pytest.raises(ValueError, match="distinct"):
        export.export(same, same, from_npz=True)
    with pytest.raises(ValueError, match="distinct"):
        export.export(DEFAULT_MODEL, same, same, from_npz=True)
