"""Audit the released training logs, portable weights and game records without Torch."""

import argparse
import csv
import hashlib
import json
import math
import struct
from dataclasses import replace
from pathlib import Path

import numpy as np

from yut.ai import BASELINES, DEFAULT_MODEL, FORMAT, KEYS, Agent, load, matches
from yut.benchmark import summarize
from yut.calibration import reliability
from yut.cli import parse_side
from yut.game import PROBS
from yut.positions import EXAMPLES, estimate, wilson
from yut.train import Config

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks"
HOLDOUT_SEED = 6209173
CALIBRATION_SEED = 991024


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def verify_schedule():
    base, tune = read_rows(BENCH / "sessions.jsonl")
    old = Config(**base["config"])
    new = Config(**tune["config"])
    old.validate()
    new.validate()
    assert (base["start"], base["end"], old.iterations) == (0, 3000, 3000)
    assert (old.games, old.eval_every, old.eval_games) == (1024, 150, 3000)
    assert tune["start"] == base["end"] and tune["end"] == new.iterations
    assert new == replace(old, iterations=old.iterations + 80, eval_every=20)
    assert tune["reset_best"] is True

    training = read_rows(BENCH / "train.jsonl")
    assert len(training) == new.iterations
    assert training[base["end"] - 1]["games"] == 3_072_000
    assert training[-1]["games"] == 3_153_920
    # The original 3,000 steps used the old cosine horizon. The extension
    # recomputes the schedule only for the 80 new steps, using the global index.
    evaluation_steps = {}
    seeds = {old.seed}
    last_positions = 0
    for step, row in enumerate(training, 1):
        cfg = old if step <= base["end"] else new
        assert row["step"] == step and row["games"] == step * cfg.games
        assert row["positions"] > last_positions
        last_positions = row["positions"]
        assert math.isfinite(row["loss"]) and row["loss"] > 0
        lr, epsilon, td_lambda, exact = cfg.schedule(step)
        for name, expected in (("lr", lr), ("epsilon", epsilon), ("td_lambda", td_lambda)):
            assert math.isclose(row[name], expected, rel_tol=1e-12), (step, name)
        assert row["exact"] is exact
        seeds.add(int(np.random.default_rng([cfg.seed, step]).integers(0, 2**63)))
        if step in (1, cfg.iterations) or step % cfg.eval_every == 0:
            evaluation_steps[step] = cfg

    assert not seeds.intersection({old.eval_seed, HOLDOUT_SEED, CALIBRATION_SEED})
    seeds.add(old.eval_seed)
    validation = read_rows(BENCH / "validation.jsonl")
    assert [r["step"] for r in validation] == list(evaluation_steps)
    with (BENCH / "learning.csv").open(encoding="utf-8") as stream:
        flat = list(csv.DictReader(stream))
    for row, csv_row in zip(validation, flat, strict=True):
        cfg = evaluation_steps[row["step"]]
        assert row["games"] == training[row["step"] - 1]["games"]
        for key in ("seed", "depth", "bonus"):
            assert row[key] == int(csv_row[key]) == getattr(cfg, "eval_" + key)
        assert int(csv_row["step"]) == row["step"]
        assert int(csv_row["selfplay_games"]) == row["games"]
        assert set(row["results"]) == set(BASELINES)
        for bot, val in row["results"].items():
            assert val["games"] == cfg.eval_games
            assert val["wins"] == val["first_wins"] + val["second_wins"]
            assert val["rate"] == val["wins"] / cfg.eval_games
            for seat in ("first", "second"):
                assert val[seat] == val[f"{seat}_wins"] / (cfg.eval_games // 2)
            for key in ("games", "wins", "first", "second", "rate"):
                assert float(csv_row[f"{bot}_{key}"]) == round(val[key], 8)
    print(f"PASS · {len(training):,} updates · {len(validation)} evaluations")
    return seeds


def verify_binary():
    # Independently reconstruct the wire format to catch accidental layout changes.
    with np.load(DEFAULT_MODEL, allow_pickle=False) as model:
        assert int(model["format"]) == FORMAT and int(model["games"]) == 3_153_920
        header = struct.pack("<8sIIIIQ", b"ALPHAYUT", 1, 384, 96, 32, int(model["games"]))
        payload = b"".join(model[k].astype("<f4", copy=False).tobytes() for k in KEYS)
    assert len(header + payload) == 160420
    assert (ROOT / "artifacts/alpha-yut.bin").read_bytes() == header + payload
    return hashlib.sha256(DEFAULT_MODEL.read_bytes()).hexdigest()


def verify_series(report, pairs, digest, replay):
    assert report["sha256"] == digest and report["seed"] == HOLDOUT_SEED
    assert report["results"].keys() == pairs.keys()
    for name, (a, b) in pairs.items():
        rows = np.load(BENCH / "raw" / f"{name}.npy", allow_pickle=False)
        assert rows.shape == (20_000, 10) and rows.dtype.kind in "iu"
        assert set(rows[:, 0]) <= {0, 1}
        assert np.all(rows[:, 1:3] > 0) and np.all(rows[:, 3:] >= 0)
        if replay:
            games = min(replay, len(rows))
            rerun = matches(a, b, games, report["seed"])
            np.testing.assert_array_equal(rows[:games], rerun, err_msg=name)
        actual = summarize(rows)
        expected = {k: v for k, v in report["results"][name].items() if k != "seconds"}
        assert expected == actual, name
        print(f"{name:>24}  {actual['wins']}/{actual['games']}  {actual['rate']:.3%}")
        freq = rows[:, 4:].sum(axis=0)
        p = np.array([float(v) for v in PROBS.values()])
        z = (freq - freq.sum() * p) / np.sqrt(freq.sum() * p * (1 - p))
        assert abs(z).max() < 6


def verify_positions(net, reserved_seeds):
    for fname, games, policy in (("positions", 50_000, (1, 1)), ("positions_full", 2500, (2, 2))):
        table = json.loads((BENCH / f"{fname}.json").read_text(encoding="utf-8"))
        assert (table["depth"], table["bonus"]) == (2, 2)
        assert (table["sim_depth"], table["sim_bonus"]) == policy
        assert len(table["rows"]) == len(EXAMPLES) * 2
        for i, r in enumerate(table["rows"]):
            assert r["games"] == games and 0 <= r["wins"] <= games
            assert r["turn"] == i % 2 and r["seed"] not in reserved_seeds
            reserved_seeds.add(r["seed"])
            assert sorted(p.code for p in parse_side(r["me"])) == sorted(
                p.code for p in parse_side(EXAMPLES[i // 2])
            )
            assert [p.code for p in parse_side(r["opp"])] == [0] * 4
            assert r["empirical"] == r["wins"] / games
            np.testing.assert_allclose(wilson(r["wins"], games), r["ci95"])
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
                *policy,
            )
            assert abs(fresh["probability"] - r["probability"]) < 1e-5
            if fname == "positions_full":
                assert r["controlled_ci95"][0] <= r["controlled"] <= r["controlled_ci95"][1]


def verify(replay):
    if not __debug__:
        raise RuntimeError("Run verification without Python optimization flags")
    net = load()
    digest = verify_binary()
    training_seeds = verify_schedule()
    final = json.loads((BENCH / "final.json").read_text(encoding="utf-8"))
    comparison = json.loads((BENCH / "comparison.json").read_text(encoding="utf-8"))
    cal = json.loads((BENCH / "calibration.json").read_text(encoding="utf-8"))
    assert len({final["seed"], cal["seed"]}) == 2
    assert not training_seeds.intersection({final["seed"], cal["seed"]})
    assert (final["depth"], final["bonus"]) == (2, 2)
    policy = Agent.model(net, final["depth"], final["bonus"])
    verify_series(final, {name: (policy, Agent(name)) for name in BASELINES}, digest, replay)
    assert final["results"]["risk"]["paired_ci95"][0] >= 0.60
    risk = Agent("risk")
    pairs = {
        "risk_vs_random": (risk, Agent("random")),
        "risk_vs_greedy": (risk, Agent("greedy")),
        "value_only_vs_risk": (Agent.model(net, 0, 0), risk),
        "depth1_bonus1_vs_risk": (Agent.model(net, 1, 1), risk),
        "depth2_bonus1_vs_risk": (Agent.model(net, 2, 1), risk),
    }
    verify_series(comparison, pairs, digest, replay)
    verify_positions(net, training_seeds | {final["seed"], cal["seed"]})

    assert cal["sha256"] == digest and cal["seed"] == CALIBRATION_SEED
    assert (cal["depth"], cal["bonus"], cal["sim_depth"], cal["sim_bonus"]) == (2, 2, 1, 1)
    rows = np.load(BENCH / "raw" / "calibration.npy", allow_pickle=False)
    assert rows.shape == (100_000, 4) and cal["games"] == len(rows)
    assert np.isin(rows[:, 0], np.arange(1, 41)).all()
    valid = rows[:, 3] >= 0
    observed = rows[valid]
    assert (rows[~valid, 1:] == -1).all()
    assert np.isin(observed[:, 3], [0, 1]).all()
    assert ((observed[:, 1:3] >= 0) & (observed[:, 1:3] <= 1)).all()
    assert len(observed) == cal["samples"]
    for i, name in ((1, "network"), (2, "search")):
        assert reliability(observed[:, i], observed[:, 3]) == cal[name]
    print(f"PASS · {len(observed):,} win predictions · {digest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--replay", type=int, default=0, help="Replay the first N games of every matchup."
    )
    args = parser.parse_args()
    if args.replay < 0 or args.replay % 2:
        parser.error("--replay must be nonnegative and even")
    verify(args.replay)
