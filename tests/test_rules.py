"""Specification tests. Probabilities are enumerated, not estimated by sampling."""

from collections import Counter
from fractions import Fraction
from itertools import product
from math import prod

import pytest

from yut.game import (
    PROBS,
    WEIGHTS,
    Move,
    Piece,
    State,
    advance,
    bucket,
    classify,
    parse_square,
)


def test_distribution_over_every_stick_configuration():
    numerators = Counter()
    for sticks in product((0, 1), repeat=4):
        n = sum(sticks)
        expected = (5, -1 if sticks[0] else 1, 2, 3, 4)[n]
        assert classify(sticks) == expected
        numerators[expected] += prod(3 if v else 2 for v in sticks)
    assert dict(numerators) == WEIGHTS == {5: 16, 1: 72, -1: 24, 2: 216, 3: 216, 4: 81}
    assert sum(PROBS.values()) == 1
    assert PROBS == {k: Fraction(n, 625) for k, n in numerators.items()}
    assert Counter(bucket(i) for i in range(625)) == numerators
    for bad in (-1, 625):
        with pytest.raises(ValueError):
            bucket(bad)


@pytest.mark.parametrize(
    "start,steps,end",
    [
        (0, 1, 1),
        (0, 5, 5),
        ("04", 2, "06"),
        (9, 3, 12),
        ("[05]", 1, "A1"),
        (5, 2, "A2"),
        (5, 3, "방@A2"),
        (5, 4, "B1"),
        (5, 5, "B2"),
        ("A2", 3, "B2"),
        ("A1", 5, "15@B2"),
        (10, 1, "C1"),
        (10, 2, "C2"),
        (10, 3, "방@C2"),
        (10, 4, "D1"),
        (10, 5, "D2"),
        ("C1", 5, "출@D2"),
        ("방@A2", 1, "D1@A2"),
        ("방@C2", 2, "D2"),
        ("방@C2", 3, "출@D2"),
        ("방@A2", 4, 30),
        (15, 5, "출@19"),
        (19, 1, 20),
        (19, 2, 30),
        (20, 1, 30),
        ("D2", 2, 30),
        (18, 5, 30),
        ("01", -1, "출@19"),
        ("A1", -1, 5),
        ("C1", -1, 10),
        ("방@A2", -1, "A2"),
        ("방@C2", -1, "C2"),
        ("B1", -1, "방@A2"),
        ("D1", -1, "방@C2"),
        ("출@D2", -1, "D2"),
        ("출@19", -1, 19),
        ("15@B2", -1, "B2"),
        (15, -1, 14),
    ],
)
def test_routes(start, steps, end):
    assert advance(start, steps) == Piece.parse(end)


def test_backtracking_remembers_nested_branches():
    p = advance(advance(5, 3), 3)
    for dest in ("D2@A2", "D1@A2", "방@A2", "A2", "A1", "05"):
        p = advance(p, -1)
        assert p == Piece.parse(dest)
    p = advance(advance("A1", 5), 5)
    for dest in ("19@B2", "18@B2", "17@B2", "16@B2", "15@B2", "B2", "B1", "방@A2", "A2"):
        p = advance(p, -1)
        assert p == Piece.parse(dest)


def test_no_splitting_a_stack_and_reserve_starts_one_at_a_time():
    s = State.make([2, 2], rolls=[2])
    assert set(s.legal()) == {Move(0, 2), Move(2, 2)}
    assert s.play(Move(0, 2)).count(0, 2) == 3
    t = s.play(Move(2, 2))
    assert (t.count(0, 4), t.count(0, 0)) == (2, 2)
    assert t.turn == 1 and t.needs_throw
    assert s.count(0, 2) == 2  # transitions are immutable


def test_merge_uses_incoming_route_and_capture_uses_physical_square():
    t = State.make(["방@A2", "C2"], rolls=[1, -1]).play(Move(27, 1))
    assert t.count(0, "방") == 2
    assert t.play(Move(23, -1)).count(0, "C2") == 2
    s = State.make(["A2", "A2"], ["방@C2"] * 3, rolls=[1])
    t = s.play(Move(22, 1))
    assert t.count(0, "방") == 2 and t.count(1, 0) == 4
    assert t.needs_throw and t.turn == 0 and not t.rolls


def test_capture_keeps_unspent_moves_and_adds_exactly_one_throw():
    s = State.make([2], [4, 4, 8], rolls=[2, 4])
    t = s.play(Move(2, 2))
    assert t.needs_throw and t.turn == 0 and t.rolls == (4,)
    assert t.count(1, 0) == 3 and not t.legal()
    t = t.throw(3)
    assert not t.needs_throw and sorted(t.rolls) == [3, 4]
    t = t.play(Move(4, 4))
    assert t.needs_throw and t.rolls == (3,) and t.turn == 0
    t = t.throw(2).play(Move(8, 3)).play(Move(0, 2))
    assert t.turn == 1 and not t.rolls and t.needs_throw


def test_multiple_bonus_throws_are_bankable_and_can_be_reordered():
    s = State.make().throw(4).throw(5)
    assert s.needs_throw and not s.legal() and len(s.rolls) == 2
    s = s.throw(1)
    assert set(s.legal()) == {Move(0, 4), Move(0, 5), Move(0, 1)}
    a = s.play(Move(0, 5)).play(Move(5, 1))
    b = s.play(Move(0, 1)).play(Move(1, 5))
    assert a.count(0, "A1") == 1 and b.count(0, "06") == 1
    assert a.turn == b.turn == 0 and a.rolls == b.rolls == (4,)
    assert a.play(Move(21, 4)).turn == 1
    s = State.make().throw(4).throw(4).throw(2)
    assert len(s.legal()) == 2 and s.play(Move(0, 4)).rolls.count(4) == 1


@pytest.mark.parametrize("bonus", [4, 5])
@pytest.mark.parametrize("turn", [0, 1])
def test_bank_forward_then_backdo_with_no_active_pieces(bonus, turn):
    state = State.make([30] * 3, [30] * 3, turn=turn).throw(bonus).throw(-1)
    assert state.turn == turn and not state.needs_throw
    assert state.rolls == (-1, bonus) and state.legal() == (Move(0, bonus),)
    with pytest.raises(ValueError):
        state.play(Move(0, -1))
    deployed = state.play(Move(0, bonus))
    assert deployed.turn == turn and deployed.legal() == (Move(bonus, -1),)
    end = deployed.play(Move(bonus, -1))
    assert end.count(turn, bonus - 1) == 1 and end.turn == 1 - turn
    assert end.needs_throw and not end.rolls


def test_bank_two_bonuses_capture_and_backdo():
    state = State.make([], [5, 5]).throw(4).throw(5).throw(-1)
    assert set(state.legal()) == {Move(0, 4), Move(0, 5)}
    deployed = state.play(Move(0, 5))
    assert deployed.count(1, 0) == 4 and deployed.needs_throw
    assert deployed.rolls == (-1, 4) and deployed.turn == 0
    back = deployed.throw(-1).play(Move(5, -1)).play(Move(4, -1))
    assert back.count(0, 3) == 1 and back.rolls == (4,)


def test_backdo_only_pass_capture_and_unusable_remainder():
    for s in (State.make(), State.make([30, 30, 30]), State.make(rolls=[-1], needs_throw=True)):
        t = s.throw(-1)
        assert t.turn == 1 and t.needs_throw and not t.rolls
    t = State.make([1], ["출@D2"] * 2).throw(-1)
    assert t.legal() == (Move(1, -1),)
    t = t.play(Move(1, -1))
    assert t.count(1, 0) == 4 and t.count(0, 20) == 1 and t.needs_throw and t.turn == 0
    t = State.make([20], rolls=[-1, 1]).play(Move(20, 1))
    assert t.turn == 1 and t.needs_throw and not t.rolls


def test_winning_stack_ends_game_immediately_even_with_remaining_moves():
    s = State.make([], [30, 30, 19, 19], turn=1, rolls=[2, 4])
    t = s.play(Move(19, 2))
    assert t.winner == 1 and not t.legal() and not t.rolls and not t.needs_throw
    assert t.count(1, 30) == 4
    with pytest.raises(ValueError):
        t.throw(1)


def test_invalid_positions_and_actions_do_not_change_state():
    s = State.make([1])
    for action in (
        lambda: State.make([1], [1]),
        lambda: State.make(["방@A2", "방@C2"]),
        lambda: State.make([0] * 5),
        lambda: State.make([30] * 4, [30] * 4),
        lambda: State.make(turn=2),
        lambda: State.make(rolls=[0]),
        lambda: s.throw(6),
        lambda: s.throw(2).throw(1),
        lambda: s.play(Move(1, 1)),
        lambda: s.throw(1).play(Move(2, 1)),
        lambda: s.throw(1).play(Move(1, 2)),
        lambda: advance(30, -1),
        lambda: advance(0, -1),
        lambda: advance(1, 0),
        lambda: Piece.parse("A1@C2"),
        lambda: parse_square("31"),
    ):
        with pytest.raises(ValueError):
            action()
    assert s.turn == 0 and s.needs_throw and s.count(0, 1) == 1
