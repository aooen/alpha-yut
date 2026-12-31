"""Measure search contribution and baseline strength without changing any policy."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from yut.ai import DEFAULT_MODEL, DEFAULT_THREADS, Agent, load, matches
from yut.benchmark import summarize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=6209173)
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--raw-dir", type=Path)
    args = parser.parse_args()
    if args.games < 1000 or args.games % 2 or args.seed < 0:
        parser.error("use even games >= 1000 and a nonnegative seed")
    net = load()
    risk = Agent("risk")
    pairs = {
        "risk_vs_random": (risk, Agent("random")),
        "risk_vs_greedy": (risk, Agent("greedy")),
        "value_only_vs_risk": (Agent.model(net, 0, 0), risk),
        "depth1_bonus1_vs_risk": (Agent.model(net, 1, 1), risk),
        "depth2_bonus1_vs_risk": (Agent.model(net, 2, 1), risk),
    }
    results = {}
    for label, (a, b) in pairs.items():
        data = matches(a, b, args.games, args.seed, args.threads)
        if args.raw_dir:
            args.raw_dir.mkdir(parents=True, exist_ok=True)
            np.save(args.raw_dir / f"{label}.npy", data, allow_pickle=False)
        results[label] = stats = summarize(data)
        print(label, f"{stats['rate']:.3%}", flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                {
                    "seed": args.seed,
                    "sha256": hashlib.sha256(DEFAULT_MODEL.read_bytes()).hexdigest(),
                    "results": results,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
