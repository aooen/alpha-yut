"""Offline audit of saved game-level records, computed statistics and training counts."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from yut.ai import BASELINES, DEFAULT_MODEL, Agent, load, matches
from yut.benchmark import summarize
from yut.calibration import reliability
from yut.game import PROBS
from yut.positions import estimate, wilson

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks"


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def verify(replay):
    net = load()
    digest = hashlib.sha256(DEFAULT_MODEL.read_bytes()).hexdigest()
    validation = read_rows(BENCH / "validation.jsonl")
    sessions = read_rows(BENCH / "sessions.jsonl")
    training = read_rows(BENCH / "train.jsonl")
    cfg = sessions[-1]["config"]
    assert len(training) == cfg["iterations"]
    for i, row in enumerate(training, 1):
        assert row["step"] == i and row["games"] == i * cfg["games"]
        assert np.isfinite(row["loss"]) and row["loss"] > 0
    with np.load(DEFAULT_MODEL, allow_pickle=False) as data:
        assert int(data["games"]) == training[-1]["games"]
    assert validation[-1]["games"] == training[-1]["games"]
    with (BENCH / "learning.csv").open(encoding="utf-8") as stream:
        flat = list(csv.DictReader(stream))
    assert len(flat) == len(validation)
    for row, csv_row in zip(validation, flat, strict=True):
        assert int(csv_row["step"]) == row["step"]
        for bot in BASELINES:
            assert int(csv_row[f"{bot}_wins"]) == row["results"][bot]["wins"]
        assert set(row["results"]) == set(BASELINES)
        for val in row["results"].values():
            assert val["games"] >= 1000 and val["wins"] == val["first_wins"] + val["second_wins"]
            assert np.isclose(val["rate"], (val["first"] + val["second"]) / 2)
    final = json.loads((BENCH / "final.json").read_text(encoding="utf-8"))
    assert final["seed"] not in {row["seed"] for row in validation}
    assert final["sha256"] == digest
    for name in BASELINES:
        rows = np.load(BENCH / "raw" / f"{name}.npy", allow_pickle=False)
        assert rows.shape[1] == 10 and len(rows) >= 1000
        assert set(rows[:, 0]) <= {0, 1}
        assert np.all(rows[:, 1:3] > 0) and np.all(rows[:, 3:] >= 0)
        if replay:
            policy = Agent.model(net, final["depth"], final["bonus"])
            games = min(replay, len(rows))
            rerun = matches(policy, Agent(name), games, final["seed"])
            np.testing.assert_array_equal(rows[:games], rerun)
        actual = summarize(rows)
        expected = {k: v for k, v in final["results"][name].items() if k != "seconds"}
        assert expected == actual
        print(f"{name:>7}  {actual['wins']}/{actual['games']}  {actual['rate']:.3%}")
        freq = rows[:, 4:].sum(axis=0)
        p = np.array([float(v) for v in PROBS.values()])
        z = (freq - freq.sum() * p) / np.sqrt(freq.sum() * p * (1 - p))
        assert abs(z).max() < 6
    assert final["results"]["risk"]["paired_ci95"][0] >= 0.60
    comparison = json.loads((BENCH / "comparison.json").read_text(encoding="utf-8"))
    assert comparison["sha256"] == digest and comparison["seed"] == final["seed"]
    for fname in ("positions", "positions_full"):
        table = json.loads((BENCH / f"{fname}.json").read_text(encoding="utf-8"))
        assert len(table["rows"]) == 6
        for r in table["rows"]:
            assert r["empirical"] == r["wins"] / r["games"]
            np.testing.assert_allclose(wilson(r["wins"], r["games"]), r["ci95"])
            fresh = estimate(
                net,
                r["me"],
                r["opp"],
                r["turn"],
                table["depth"],
                table["bonus"],
                0,
                r["seed"],
                1,
                table["sim_depth"],
                table["sim_bonus"],
            )
            assert abs(fresh["probability"] - r["probability"]) < 1e-5
            if fname == "positions_full":
                assert table["sim_depth"] == table["depth"] and table["sim_bonus"] == table["bonus"]
                assert r["controlled_ci95"][0] <= r["controlled"] <= r["controlled_ci95"][1]
    cal = json.loads((BENCH / "calibration.json").read_text(encoding="utf-8"))
    assert cal["sha256"] == digest
    rows = np.load(BENCH / "raw" / "calibration.npy", allow_pickle=False)
    observed = rows[rows[:, 3] >= 0]
    assert len(rows) == cal["games"] and len(observed) == cal["samples"]
    for i, name in ((1, "network"), (2, "search")):
        assert reliability(observed[:, i], observed[:, 3]) == cal[name]
    print(f"PASS · {len(validation)} evaluations · {len(observed):,} win predictions · {digest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--replay", type=int, default=0, help="봇별로 처음 N판을 재실행하고 원본과 대조합니다."
    )
    args = parser.parse_args()
    if args.replay < 0 or args.replay % 2:
        parser.error("--replay must be nonnegative and even")
    verify(args.replay)
