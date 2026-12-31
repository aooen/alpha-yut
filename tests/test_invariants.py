"""Cross-check the native table against paths written as independent sequences."""

from collections import Counter
from random import Random

import pytest

from yut.game import Move, Piece, State, advance, bucket

OUTSIDE = list(range(21))
AB = [5, 21, 22, 23, 24, 25, 36, 37, 38, 39, 40, 41]
AD = [23, 32, 33, 35]
CD = [10, 26, 27, 31, 28, 29, 34]


def test_every_route_and_roll():
    routes = (OUTSIDE, AB, CD, AD)
    forward = {start: path[i + 1 :] + [30] * 5 for path in routes for i, start in enumerate(path)}
    back = {start: path[i - 1] for path in routes for i, start in enumerate(path) if i > 0}
    back[1] = 20
    assert set(forward) == set(range(42)) - {30}
    for start, path in forward.items():
        p = Piece(start)
        assert Piece.parse(str(p)) == p
        for delta in range(1, 6):
            assert advance(p, delta).code == path[delta - 1]
        if start:
            assert advance(p, -1).code == back[start]


def test_unlimited_bonus_throws_and_early_win():
    s = State.make([20, 20, 30, 30])
    for _ in range(120):
        s = s.throw(5)
    assert s.needs_throw and len(s.rolls) == 120
    s = s.throw(3)
    assert len(s.legal()) == 2
    assert s.play(Move(20, 3)).winner == 0


def test_conservation_and_legal_choices_in_full_games():
    rng = Random(9192)
    seen_rolls = Counter()
    n_caught = 0
    n_stacks = 0
    for _ in range(160):
        state = State.make()
        for _ in range(1500):
            sides = [state.side(i) for i in range(2)]
            taken = {}
            for i, side in enumerate(sides):
                assert len(side) == 4
                for p in side:
                    if p.square not in (0, 30):
                        assert taken.setdefault(p.square, (p, i)) == (p, i)
            if state.winner is not None:
                assert all(p.square == 30 for p in sides[state.winner])
                assert not state.legal() and not state.rolls
                break
            who = state.turn
            me = sides[who]
            if state.needs_throw:
                assert not state.legal()
                roll = bucket(rng.randrange(625))
                seen_rolls[roll] += 1
                new = state.throw(roll)
                if (
                    roll == -1
                    and not any(r > 0 for r in state.rolls)
                    and not any(p.square not in (0, 30) for p in me)
                ):
                    assert new.turn == 1 - who and not new.rolls
                else:
                    assert new.turn == who
                    assert new.needs_throw == (roll in (4, 5))
                    assert Counter(new.rolls) == Counter((*state.rolls, roll))
                state = new
                continue
            choices = {
                Move(p.square, r)
                for p in me
                for r in state.rolls
                if p.square != 30 and not (p.square == 0 and r < 0)
            }
            assert choices == set(state.legal()) and len(choices) == len(state.legal())
            move = rng.choice(state.legal())
            dest = state.destination(move)
            new = state.play(move)
            moving = 1 if move.src == 0 else state.count(who, move.src)
            captured = 0 if dest.square == 30 else state.count(1 - who, dest.square)
            joined = state.count(who, dest.square)
            n_stacks += bool(joined and dest.square != 30)
            n_caught += captured
            assert new.count(who, dest.square) == joined + moving
            assert new.count(1 - who, 0) == state.count(1 - who, 0) + captured
            if captured:
                assert new.turn == who and new.needs_throw
            if new.winner is None and new.turn == who:
                assert Counter(new.rolls) == Counter(state.rolls) - Counter([move.roll])
            if new.turn != who:
                assert not new.rolls and new.needs_throw
            state = new
        else:
            pytest.fail("game did not terminate")
    assert n_caught > 400 and n_stacks > 300 and min(seen_rolls.values()) > 100
