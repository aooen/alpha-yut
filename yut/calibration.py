"""Reliability of pre-throw win probabilities against independent self-play outcomes."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import _core
from .ai import DEFAULT_MODEL, DEFAULT_THREADS, load
from .positions import wilson


def reliability(pred, outcome):
    groups = []
    weighted_gap = 0
    bins = np.minimum((pred * 10).astype(int), 9)
    for i in range(10):
        mask = bins == i
        n = int(mask.sum())
        if not n:
            continue
        estimate = float(pred[mask].mean())
        wins = int(outcome[mask].sum())
        rate = wins / n
        weighted_gap += n * abs(estimate - rate)
        groups.append(
            {
                "bin": i,
                "n": n,
                "probability": estimate,
                "wins": wins,
                "observed": rate,
                "ci95": wilson(wins, n),
            }
        )
    return {
        "brier": float(np.mean((pred - outcome) ** 2)),
        "ece": weighted_gap / len(pred),
        "bins": groups,
    }


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="yut calibration", description="자가 대국 승률 예측 신뢰도 검증"
    )
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--games", type=int, default=100000)
    p.add_argument("--seed", type=int, default=991024)
    p.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    p.add_argument("--depth", type=int, choices=range(3), default=2)
    p.add_argument("--bonus", type=int, choices=range(4), default=2)
    p.add_argument("--sim-depth", type=int, choices=range(3), default=1)
    p.add_argument("--sim-bonus", type=int, choices=range(4), default=1)
    p.add_argument("--output", type=Path)
    p.add_argument("--raw", type=Path)
    args = p.parse_args(argv)
    if not (1 <= args.games <= 10_000_000 and 0 <= args.seed < 2**64 and 1 <= args.threads <= 128):
        p.error("대국 수, 난수 시드 또는 스레드 수가 범위를 벗어났습니다.")
    try:
        net = load(args.model)
    except (ValueError, KeyError, OSError) as exc:
        p.error(str(exc))
    data = _core.calibration(
        net,
        args.games,
        args.seed,
        args.threads,
        args.depth,
        args.bonus,
        args.sim_depth,
        args.sim_bonus,
    )
    if args.raw:
        args.raw.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.raw, data, allow_pickle=False)
    samples = data[data[:, 3] >= 0]
    if not len(samples):
        p.error("선택한 턴까지 진행한 대국이 없습니다. --games를 늘려주세요.")
    y = samples[:, 3]
    results = {
        "games": args.games,
        "samples": len(y),
        "seed": args.seed,
        "depth": args.depth,
        "bonus": args.bonus,
        "sim_depth": args.sim_depth,
        "sim_bonus": args.sim_bonus,
        "sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
        "network": reliability(samples[:, 1], y),
        "search": reliability(samples[:, 2], y),
    }
    print(f"독립 대국 {args.games:,}판 중 던지기 전 상태 {len(y):,}개")
    for name in ("network", "search"):
        item = results[name]
        print(f"{name}  Brier {item['brier']:.5f}  ECE {item['ece']:.3%}")
    for b in results["search"]["bins"]:
        print(
            f"{b['bin'] * 10:2d}~{b['bin'] * 10 + 10:3d}%   {b['n']:6,d}개  "
            f"예측 {b['probability']:6.2%}   실측 {b['observed']:6.2%}"
        )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
