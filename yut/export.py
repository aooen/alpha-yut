"""Export the EMA model for the Python extension and the standalone C++ coach."""

from __future__ import annotations

import argparse
import hashlib
import pickle
import struct
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import _core
from .ai import FORMAT, KEYS, save

# Binary v1 is independent of PyTorch, NumPy, native padding and host byte order.
HEADER = struct.Struct("<8sIIIIQ")
MAGIC = b"ALPHAYUT"
BINARY_VERSION = 1
D, H1, H2 = _core.dims
SHAPES = ((H1, D), (H1,), (H2, H1), (H2,), (1, H2), (1,))


def read_checkpoint(path: Path):
    from .train import check_training_runtime

    check_training_runtime()
    try:
        import torch
    except ModuleNotFoundError as exc:
        raise ValueError("Checkpoint export needs PyTorch. Install the train extra.") from exc

    state = torch.load(path, weights_only=True, map_location="cpu")
    if not isinstance(state, dict):
        raise ValueError("Expected a training checkpoint")
    target = state.get("target")
    if not isinstance(target, (list, tuple)) or len(target) != len(KEYS):
        raise ValueError("Expected six EMA target tensors")
    if not all(isinstance(t, torch.Tensor) and t.dtype == torch.float32 for t in target):
        raise ValueError("Expected float32 EMA target tensors")
    return state["format"], state["games"], [t.detach().numpy() for t in target]


def read_npz(path: Path):
    with np.load(path, allow_pickle=False) as data:
        expected = {"format", "games", *KEYS}
        if len(data.files) != len(expected) or set(data.files) != expected:
            raise ValueError("Unexpected NPZ keys")
        return data["format"], data["games"], [data[k] for k in KEYS]


def integer(value, name):
    field = np.asarray(value)
    if field.shape != () or field.dtype.kind not in "iu":
        raise ValueError(f"{name} must be a scalar integer")
    return int(field)


def export(source: Path, binary: Path, npz: Path | None = None, *, from_npz=False):
    """Write a validated C-order copy of the six tensors, in model parameter order."""
    paths = [source, binary] if npz is None else [source, binary, npz]
    if len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("Input and output files must be distinct")
    version, games, arrays = (read_npz if from_npz else read_checkpoint)(source)
    if integer(version, "format") != FORMAT:
        raise ValueError("Incompatible training model format")
    games = integer(games, "games")
    if not 0 <= games < 2**64:
        raise ValueError("Game count must fit uint64")
    for key, shape, a in zip(KEYS, SHAPES, arrays, strict=True):
        if a.dtype.kind != "f" or a.itemsize != 4 or a.shape != shape:
            raise ValueError(f"{key} must be float32 with shape {shape}")
        if not np.isfinite(a).all():
            raise ValueError(f"Non-finite values in {key}")
    arrays = [np.ascontiguousarray(a, dtype="<f4") for a in arrays]
    payload = HEADER.pack(MAGIC, BINARY_VERSION, D, H1, H2, games)
    payload += b"".join(a.tobytes() for a in arrays)
    binary.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=binary.parent) as staging:
        tmp = Path(staging) / "model.bin"
        tmp.write_bytes(payload)
        if npz is not None:
            npz.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=npz.parent) as folder:
                weights = Path(folder) / "model.npz"
                save(weights, arrays, games)
                weights.replace(npz)
        tmp.replace(binary)
    return games, hashlib.sha256(payload).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint", type=Path, help="training checkpoint with EMA weights")
    group.add_argument("--from-npz", type=Path, help="export directly from the inference NPZ")
    parser.add_argument("--bin", type=Path, required=True, help="standalone coach output")
    parser.add_argument("--npz", type=Path, help="optional Python inference output")
    args = parser.parse_args(argv)
    try:
        games, digest = export(
            args.checkpoint or args.from_npz, args.bin, args.npz, from_npz=args.from_npz is not None
        )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        EOFError,
        pickle.UnpicklingError,
        zipfile.BadZipFile,
    ) as exc:
        parser.error(str(exc))
    print(f"{args.bin}  games={games}  sha256={digest}")


if __name__ == "__main__":
    main()
