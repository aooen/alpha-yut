"""Small CPU integration test. Run with python -m scripts.verify_training."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from yut import _core
from yut.ai import DEFAULT_MODEL, KEYS, load
from yut.game import State
from yut.train import Config, check_training_runtime, make_model, train


def main():
    check_training_runtime()
    import torch

    root = Path(__file__).resolve().parents[1]
    shipped = torch.load(root / "artifacts/checkpoint.pt", weights_only=True, map_location="cpu")
    with np.load(DEFAULT_MODEL, allow_pickle=False) as weights:
        assert shipped["games"] == int(weights["games"]) == 3072000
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
