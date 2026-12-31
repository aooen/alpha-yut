"""Audit both training phases and CPU resumption with python -m scripts.verify_training."""

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from yut import _core
from yut.ai import DEFAULT_MODEL, FORMAT, KEYS, load
from yut.export import export
from yut.game import State
from yut.train import Config, check_training_runtime, make_model, train


def audit_checkpoints(torch, root):
    def log(name):
        path = root / "benchmarks" / f"{name}.jsonl"
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    base_session, tune_session = log("sessions")
    training, validation = log("train"), log("validation")
    assert base_session["end"] == tune_session["start"] == 3000
    assert tune_session["end"] == len(training) == 3080
    assert tune_session["reset_best"] is True
    assert tune_session["config"] == {
        **base_session["config"],
        "iterations": 3080,
        "eval_every": 20,
    }
    assert base_session["config"]["games"] == 1024

    # Count all mini-batches including the short one at the end of each step.
    # A fresh optimizer at the rules change would lose the base AdamW steps.
    updates, previous = 0, 0
    checkpoints = []
    for session, name in ((base_session, "base-3072000.pt"), (tune_session, "checkpoint.pt")):
        start, end = session["start"], session["end"]
        state = torch.load(root / "artifacts" / name, weights_only=True, map_location="cpu")
        assert state["format"] == FORMAT and state["config"] == session["config"]
        cfg = Config(**state["config"])
        cfg.validate()
        assert state["step"] == cfg.iterations == end
        assert state["games"] == end * cfg.games == training[end - 1]["games"]
        assert state["positions"] == training[end - 1]["positions"]
        assert state["best"] == max(
            row["results"]["risk"]["rate"] for row in validation if start < row["step"] <= end
        )
        for row in training[start:end]:
            updates += math.ceil((row["positions"] - previous) / cfg.batch)
            previous = row["positions"]
        opt = state["optimizer"]
        (group,) = opt["param_groups"]
        assert math.isclose(group["lr"], cfg.schedule(end)[0], rel_tol=1e-12)
        assert len(opt["state"]) == len(state["target"]) == len(KEYS)
        for slot in opt["state"].values():
            assert int(slot["step"]) == updates
        make_model(torch).load_state_dict(state["model"], strict=True)
        for target, online in zip(state["target"], state["model"].values(), strict=True):
            assert target.shape == online.shape
            assert torch.isfinite(target).all() and torch.isfinite(online).all()
        print(f"PASS · {name} · {state['games']:,} games · {updates:,} AdamW updates")
        checkpoints.append(state)
    base, shipped = checkpoints
    assert shipped["games"] - base["games"] == 81_920
    assert any(
        not torch.equal(a, b) for a, b in zip(base["target"], shipped["target"], strict=True)
    )
    return shipped


def main():
    if not __debug__:
        raise RuntimeError("Run verification without Python optimization flags")
    check_training_runtime()
    import torch

    root = Path(__file__).resolve().parents[1]
    shipped = audit_checkpoints(torch, root)
    with np.load(DEFAULT_MODEL, allow_pickle=False) as weights:
        assert shipped["games"] == int(weights["games"]) == 3153920
        for key, param in zip(KEYS, shipped["target"], strict=True):
            np.testing.assert_array_equal(weights[key], param.numpy())
    # Cross-check the trained model beyond the opening moves.
    release = make_model(torch)
    with torch.no_grad():
        for param, source in zip(release.parameters(), shipped["target"], strict=True):
            param.copy_(source)
        native = load()
        states = [State.make([p, p, 30], rolls=[4, 2]) for p in range(1, 30)]
        inputs = np.stack([_core.encode(s.raw) for s in states])
        answers = release(torch.from_numpy(inputs).float()).sigmoid().flatten().numpy()
        delta = max(abs(a - native.value(s.raw)) for s, a in zip(states, answers, strict=True))
        assert delta < 2e-6
        print(
            "PASS · shipped PyTorch checkpoint and exported model match · max delta", float(delta)
        )

    cfg = Config(
        iterations=6,
        games=64,
        batch=1024,
        eval_every=3,
        eval_games=1000,
        eval_depth=1,
        eval_bonus=0,
    )
    with TemporaryDirectory() as tmp:
        binary = Path(tmp) / "reexport.bin"
        export(root / "artifacts/checkpoint.pt", binary)
        assert binary.read_bytes() == (root / "artifacts/alpha-yut.bin").read_bytes()
        whole, split = (Path(tmp) / name for name in ("whole", "split"))
        train(cfg, whole, None, "cpu", 2)
        train(cfg, split, None, "cpu", 2, stop_after=3)
        train(cfg, split, split / "last.pt", "cpu", 2)
        with np.load(whole / "last.npz") as a, np.load(split / "last.npz") as b:
            for key in a.files:
                np.testing.assert_array_equal(a[key], b[key])
        pt = torch.load(split / "last.pt", weights_only=True, map_location="cpu")
        assert pt["step"] == 6 and pt["games"] == 384
        model = make_model(torch)
        with torch.no_grad():
            for dst, src in zip(model.parameters(), pt["target"], strict=True):
                dst.copy_(src)
            net = load(split / "last.npz")
            states = [
                State.make(),
                State.make([5, 5, 30], [3, 4], rolls=[4, 3]),
                State.make(["방@C2"], ["출@D2"], turn=1, rolls=[-1, 4]),
            ]
            inputs = np.stack([_core.encode(s.raw) for s in states])
            torch_p = model(torch.from_numpy(inputs).float()).sigmoid().flatten().numpy()
            native_p = [net.value(s.raw) for s in states]
            np.testing.assert_allclose(torch_p, native_p, atol=2e-6, rtol=0)
        print(
            "PASS · resumed and uninterrupted weights identical · Torch/C++ max delta",
            float(np.abs(torch_p - native_p).max()),
        )


if __name__ == "__main__":
    main()
