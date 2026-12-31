"""Balanced, paired evaluation, separate from the training RNG."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .ai import BASELINES, DEFAULT_MODEL, DEFAULT_THREADS, Agent, load, matches
from .game import ROLL_NAME


def summarize(data: np.ndarray) -> dict:
    wins = data[:, 0]
    if len(wins) < 4 or len(wins) % 2:
        raise ValueError("expected at least two complete pairs")
    paired = wins.reshape(-1, 2).mean(axis=1)
    mean = float(paired.mean())
    half_width = 1.95996398454 * float(paired.std(ddof=1)) / len(paired) ** 0.5
    return {
        "games": len(wins),
        "wins": int(wins.sum()),
        "first_wins": int(wins[::2].sum()),
        "second_wins": int(wins[1::2].sum()),
        "first": float(wins[::2].mean()),
        "second": float(wins[1::2].mean()),
        "rate": mean,
        "paired_ci95": [max(0, mean - half_width), min(1, mean + half_width)],
        "avg_turns": float(data[:, 1].mean()),
        "avg_moves": float(data[:, 2].mean()),
        "avg_caught": float(data[:, 3].mean()),
        "throws": dict(zip(ROLL_NAME.values(), data[:, 4:].sum(axis=0).tolist())),
    }


def benchmark(net, games, seed, depth, bonus, threads, raw_dir=None, opponents=BASELINES):
    if games < 1000 or games % 2:
        raise ValueError("봇당 1,000판 이상의 짝수가 필요합니다.")
    result = {}
    for name in opponents:
        start = time.perf_counter()
        data = matches(Agent.model(net, depth, bonus), Agent(name), games, seed, threads)
        stats = summarize(data)
        stats["seconds"] = round(time.perf_counter() - start, 4)
        result[name] = stats
        if raw_dir:
            raw_dir.mkdir(parents=True, exist_ok=True)
            np.save(raw_dir / f"{name}.npy", data, allow_pickle=False)
        lo, hi = stats["paired_ci95"]
        print(
            f"{name:>7}  {stats['wins']:>6}/{games}  평균 {stats['rate']:7.3%}  "
            f"선공 {stats['first']:6.2%}  후공 {stats['second']:6.2%}  "
            f"95% CI [{lo:.2%}, {hi:.2%}]",
            flush=True,
        )
    return result


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="yut benchmark", description="자리 교환 방식으로 세 봇과 대전합니다."
    )
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--games", type=int, default=20000, help="상대마다 치를 판수")
    p.add_argument("--seed", type=int, default=6209173)
    p.add_argument("--depth", type=int, default=2, choices=(0, 1, 2))
    p.add_argument("--bonus", type=int, default=2, choices=range(4))
    p.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    p.add_argument("--output", type=Path)
    p.add_argument("--raw-dir", type=Path)
    p.add_argument("--opponents", nargs="+", choices=BASELINES, default=BASELINES)
    args = p.parse_args(argv)
    if not (1 <= args.games <= 10_000_000 and 0 <= args.seed < 2**64 and 1 <= args.threads <= 128):
        p.error("대국 수, 난수 시드 또는 스레드 수가 범위를 벗어났습니다.")
    try:
        net = load(args.model)
    except (ValueError, KeyError, OSError) as exc:
        p.error(str(exc))
    if args.games < 1000 or args.games % 2:
        p.error("--games는 1,000 이상의 짝수여야 합니다.")
    metrics = benchmark(
        net,
        args.games,
        args.seed,
        args.depth,
        args.bonus,
        args.threads,
        args.raw_dir,
        args.opponents,
    )
    if args.output:
        record = {
            "seed": args.seed,
            "depth": args.depth,
            "bonus": args.bonus,
            "sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
            "results": metrics,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
