"""Fast checks on the delivered weights and runtime boundary."""

import ctypes
import json

import numpy as np
import pytest

from yut.ai import DEFAULT_MODEL, Agent, load, matches
from yut.cli import main
from yut.train import check_training_runtime


def test_pretrained_model_in_the_package(capsys):
    with np.load(DEFAULT_MODEL, allow_pickle=False) as f:
        assert int(f["games"]) == 3072000
    net = load()
    first = Agent.model(net, 1, 1)
    checked = matches(first, Agent("risk"), 2000, 652112, 2)
    assert checked[:, 0].mean() >= 0.60
    main(
        [
            "coach",
            "--me",
            "[01]×2,[05],[방]@C2",
            "--opp",
            "[출]@D2,[08]×2",
            "--rolls",
            "윷,개",
            "--json",
        ]
    )
    report = json.loads(capsys.readouterr().out)
    assert len(report["choices"]) == 6
    assert report["best"]["src"] == 1
    assert report["best"]["roll"] == 4
    assert report["best"]["probability"] == pytest.approx(0.7404, abs=0.0001)


def test_macos_sandbox_check_precedes_torch_loading(monkeypatch):
    class Profile:
        def sandbox_check(self, *args):
            return 1

    monkeypatch.setattr("sys.platform", "darwin")
    monkeypatch.setattr(ctypes, "CDLL", lambda name: Profile())
    with pytest.raises(SystemExit, match="PyTorch 초기화"):
        check_training_runtime()
