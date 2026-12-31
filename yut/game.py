"""Immutable Python API for the same C++ transitions used by search and self-play."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

from . import _core

WEIGHTS = dict(zip(_core.steps, _core.weights))
PROBS = {roll: Fraction(n, 625) for roll, n in WEIGHTS.items()}
ROLL_NAME = {-1: "빽도", 1: "도", 2: "개", 3: "걸", 4: "윷", 5: "모"}
SQUARES = (
    "대기",
    *(f"{i:02d}" for i in range(1, 20)),
    "출",
    "A1",
    "A2",
    "방",
    "B1",
    "B2",
    "C1",
    "C2",
    "D1",
    "D2",
    "완주",
)
_IDS = {s: i for i, s in enumerate(SQUARES)}
_SQUARE = tuple(_core.squares)
_VIA = {
    23: "A2",
    20: "19",
    15: "14",
    28: "C2",
    29: "C2",
    31: "C2",
    32: "A2",
    33: "A2",
    34: "D2",
    35: "D2-A2",
    **dict.fromkeys(range(36, 41), "B2"),
    41: "19-B2",
}
_CODES = {(_SQUARE[c], via): c for c, via in _VIA.items()}
_CODES[20, "B2"] = 41
bucket = _core.bucket


def classify(sticks: Iterable[int]) -> int:
    """Return the roll for four sticks, marked stick first. 1 = flat face up."""
    bits = tuple(sticks)
    if len(bits) != 4 or any(b not in (0, 1) for b in bits):
        raise ValueError("four binary stick values required")
    return (5, -1 if bits[0] else 1, 2, 3, 4)[sum(bits)]


def parse_square(value: int | str) -> int:
    name = str(value).strip().upper()
    if (name.startswith("[") and name.endswith("]")) or (
        name.startswith("(") and name.endswith(")")
    ):
        name = name[1:-1].strip()
    if name in _IDS:
        return _IDS[name]
    if name.isdecimal() and 0 <= int(name) <= 30:
        return int(name)
    raise ValueError(f"잘못된 칸 ID {value!r}")


def label(square: int) -> str:
    return f"[{SQUARES[square]}]"


@dataclass(frozen=True, slots=True)
class Piece:
    code: int

    def __post_init__(self):
        if not 0 <= self.code < len(_SQUARE):
            raise ValueError(f"invalid route code {self.code}")

    @classmethod
    def parse(cls, value: int | str | Piece) -> Piece:
        if isinstance(value, cls):
            return value
        name, sep, via = str(value).partition("@")
        pos = parse_square(name)
        if not sep:
            return cls(pos)
        try:
            return cls(_CODES[pos, via.upper()])
        except KeyError as exc:
            raise ValueError(f"{label(pos)} 진입 경로 오류 {via!r}") from exc

    @property
    def square(self) -> int:
        return _SQUARE[self.code]

    @property
    def via(self) -> str | None:
        return _VIA.get(self.code)

    def __str__(self):
        return label(self.square) + (f"@{self.via}" if self.via else "")


def advance(start: int | str | Piece, roll: int) -> Piece:
    return Piece(_core.advance(Piece.parse(start).code, roll))


@dataclass(frozen=True, slots=True, order=True)
class Move:
    src: int
    roll: int


@dataclass(frozen=True, slots=True)
class State:
    raw: _core.Game

    @classmethod
    def make(cls, side0=(), side1=(), *, turn=0, rolls=(), needs_throw=None) -> State:
        sides = []
        for pieces in (side0, side1):
            codes = [Piece.parse(p).code for p in pieces]
            if len(codes) > 4:
                raise ValueError("각 편의 말은 4개까지 입력할 수 있습니다.")
            sides.append(codes + [0] * (4 - len(codes)))
        rolls = list(rolls)
        rolling = not rolls if needs_throw is None else needs_throw
        return cls(_core.make_game(sides, turn, rolls, rolling))

    @property
    def turn(self) -> int:
        return self.raw.turn

    @property
    def needs_throw(self) -> bool:
        return self.raw.rolling

    @property
    def rolls(self) -> tuple[int, ...]:
        return tuple(self.raw.rolls)

    @property
    def winner(self) -> int | None:
        return None if self.raw.winner == -1 else self.raw.winner

    def side(self, player: int) -> tuple[Piece, ...]:
        return tuple(Piece(c) for c in self.raw.sides[player])

    def count(self, player: int, square: int | str) -> int:
        pos = parse_square(square)
        return sum(p.square == pos for p in self.side(player))

    def legal(self) -> tuple[Move, ...]:
        return tuple(Move(*m) for m in self.raw.legal())

    def throw(self, roll: int) -> State:
        return State(self.raw.throw(roll))

    def play(self, move: Move) -> State:
        return State(self.raw.play(move.src, move.roll))

    def destination(self, move: Move) -> Piece:
        if move not in self.legal():
            raise ValueError("illegal move")
        start = next(p for p in self.side(self.turn) if p.square == move.src)
        return advance(start, move.roll)
