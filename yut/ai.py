"""Torch-free inference. The net estimates P(side to move wins)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import _core
from .game import Move, State

DEFAULT_MODEL = Path(__file__).with_name("model.npz")
DEFAULT_THREADS = max(1, min(6, (os.cpu_count() or 2) - 1))
BASELINES = ("random", "greedy", "risk")
KEYS = ("w1", "b1", "w2", "b2", "w3", "b3")
FORMAT = 1


def load(path=DEFAULT_MODEL) -> _core.Net:
    with np.load(path, allow_pickle=False) as file:
        if int(file["format"]) != FORMAT:
            raise ValueError("지원하지 않는 모델 형식입니다.")
        return _core.Net([file[key] for key in KEYS])


def save(path: Path, arrays, games: int):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as stream:
        np.savez(stream, format=FORMAT, games=games, **dict(zip(KEYS, arrays, strict=True)))
    tmp.replace(path)


@dataclass(frozen=True)
class Analysis:
    value: float
    options: tuple[tuple[Move, float], ...]
    leaves: int
    cache_hits: int


def analyze(net, state: State, depth=2, bonus=2) -> Analysis:
    value, options, leaves, hits = net.analyze(state.raw, depth, bonus)
    ranking = [(Move(src, r), p) for src, r, p in options]
    ranking.sort(key=lambda item: -item[1])
    return Analysis(value, tuple(ranking), leaves, hits)


@dataclass(frozen=True)
class Agent:
    name: str
    net: _core.Net | None = None
    depth: int = 0
    bonus: int = 0

    @classmethod
    def model(cls, net, depth=2, bonus=2):
        return cls("model", net, depth, bonus)

    def choose(self, state: State, seed=0) -> Move:
        if not state.legal():
            raise ValueError("no decision available")
        if self.name in BASELINES:
            return Move(*_core.choose(state.raw, self.name, seed))
        if self.name == "model" and self.net is not None:
            return analyze(self.net, state, self.depth, self.bonus).options[0][0]
        raise ValueError(f"invalid bot {self.name}")


def matches(
    a: Agent, b: Agent, games: int, seed: int, threads=DEFAULT_THREADS, initial: State | None = None
) -> np.ndarray:
    """Columns: A won, turns, decisions, caught pieces, counts of -1,1,2,3,4,5.

    Without initial, play pairs with A first then second, sharing a seed per pair.
    With initial, play independent games from that state, A is always side 0.
    """
    if initial is None and games % 2:
        raise ValueError("선·후공을 맞추려면 짝수 판수가 필요합니다.")
    return _core.matches(
        a.net,
        a.name,
        a.depth,
        a.bonus,
        b.net,
        b.name,
        b.depth,
        b.bonus,
        games,
        seed,
        threads,
        None if initial is None else initial.raw,
    )
