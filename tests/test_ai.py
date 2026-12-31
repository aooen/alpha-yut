import json
import sys

import numpy as np
import pytest

from yut import _core
from yut.ai import BASELINES, Agent, analyze, load, matches, save
from yut.benchmark import summarize
from yut.cli import main
from yut.game import PROBS, Move, State, advance
from yut.positions import estimate, wilson


@pytest.fixture(scope="module")
def arrays():
    d, h, k = _core.dims
    shapes = [(h, d), (h,), (k, h), (k,), (1, k), (1,)]
    rng = np.random.default_rng(404)
    return [rng.normal(scale=0.14, size=s).astype("f") for s in shapes]


@pytest.fixture(scope="module")
def net(arrays):
    return _core.Net(arrays)


def test_features_and_sparse_math_match_dense_numpy(arrays, net):
    w1, b1, w2, b2, w3, b3 = arrays
    cases = [
        State.make(),
        State.make(["방@C2"] * 2 + [30], ["출@D2", 3], rolls=[4, 2]),
        State.make([4, 11, 15, 30], [1, 1, 1, 1], turn=1).throw(5),
        State.make([2], [3, 4, 5], rolls=[4, -1, 4, 1, 3]),
    ]
    for state in cases:
        x = _core.encode(state.raw)
        assert x.shape == (384,) and set(np.unique(x)) == {0, 1}
        assert x[383] == state.turn and x[382] == state.needs_throw
        for pos in range(31):
            assert x[pos * 4 : pos * 4 + 4].sum() == state.count(state.turn, pos)
        h = np.maximum(w1 @ x + b1, 0)
        y = np.maximum(w2 @ h + b2, 0)
        p = 1 / (1 + np.exp(-(w3 @ y + b3)))
        assert p.item() == pytest.approx(net.value(state.raw), abs=2e-6)
    x = _core.encode(State.make(["방@A2"]).raw)
    y = _core.encode(State.make(["방@C2"]).raw)
    assert not np.array_equal(x, y)
    np.testing.assert_array_equal(
        _core.encode(State.make([17, 4, 17], rolls=[1, 4]).raw),
        _core.encode(State.make([17, 17, 4], rolls=[4, 1]).raw),
    )


def reference(net, s, depth, bonus, fresh=True):
    if s.winner is not None:
        return float(s.winner == s.turn)
    if depth <= 0 or len(s.rolls) > 4 or (s.needs_throw and not fresh and bonus == 0):
        return net.value(s.raw)

    def score(child, left):
        changed = child.turn != s.turn
        value = reference(net, child, depth - int(changed), left, changed)
        return 1 - value if changed else value

    if s.needs_throw:
        return sum(float(p) * score(s.throw(r), bonus - int(not fresh)) for r, p in PROBS.items())
    return max(score(s.play(m), bonus) for m in s.legal())


@pytest.mark.parametrize(
    "state,depth,bonus",
    [
        (State.make(), 2, 1),
        (State.make([1, 1, 5], [20, 7], rolls=[-1]), 2, 1),
        (State.make([2, 7], [4, 6], rolls=[2, 4]), 1, 2),
        (State.make([7, 9], [5, "방@A2"], rolls=[4, 2], turn=1), 2, 1),
        (State.make([19, 30, 30, 30], [20], rolls=[1, 3]), 2, 1),
    ],
)
def test_expectimax_all_orders_parent_perspective_and_exact_chance(net, state, depth, bonus):
    result = analyze(net, state, depth, bonus)
    assert result.value == pytest.approx(reference(net, state, depth, bonus), abs=1e-6)
    assert {m for m, q in result.options} == set(state.legal())
    for m, value in result.options:
        child = state.play(m)
        changed = child.turn != state.turn
        target = reference(net, child, depth - int(changed), bonus, changed)
        assert value == pytest.approx(1 - target if changed else target, abs=1e-6)


def test_known_immediate_win_and_backdo(net):
    s = State.make([19, 30, 30, 30], [20], rolls=[1, 3])
    assert analyze(net, s, 2, 1).options[0] == (Move(19, 3), 1.0)
    s = State.make([1], [20], rolls=[-1])
    assert Agent.model(net).choose(s) == Move(1, -1)
    for name in BASELINES:
        assert Agent(name).choose(s) in s.legal()


def test_danger_uses_marked_backdo_stack_union_and_via():
    enemy = ["방@C2", 2, 2, 0]
    state = State.make([], enemy)
    for target in range(1, 30):
        expected = sum(
            prob
            for r, prob in PROBS.items()
            if any(advance(p, r).square == target for p in enemy if p or r > 0)
        )
        assert _core.danger(state.raw, 0, target) == pytest.approx(float(expected))
    assert _core.danger(state.raw, 0, 27) == pytest.approx(24 / 625)
    assert _core.danger(state.raw, 0, 22) == 0


def test_rng_independent_of_thread_scheduling(net):
    a, b = Agent.model(net, 1, 0), Agent("random")
    seq = matches(a, b, 128, 3, 1)
    par = matches(a, b, 128, 3, 4)
    np.testing.assert_array_equal(seq, par)
    s = summarize(par)
    assert s["first_wins"] + s["second_wins"] == s["wins"]
    assert s["rate"] == (s["first"] + s["second"]) / 2
    assert s["paired_ci95"][0] <= s["rate"] <= s["paired_ci95"][1]
    with pytest.raises(ValueError):
        matches(a, b, 3, 38)


def test_td_targets_reproducible_bounded_and_include_real_outcomes(net):
    for expected in (True, False):
        x, y = _core.selfplay(net, 20, 1001, 1, 0.1, 0.7, expected)
        u, v = _core.selfplay(net, 20, 1001, 4, 0.1, 0.7, expected)
        np.testing.assert_array_equal(x, u)
        np.testing.assert_array_equal(y, v)
        assert x.shape[0] == len(y) and x.shape[1] == 384
        assert y.min() >= 0 and y.max() == 1 and np.isfinite(y).all()
    _, y = _core.selfplay(net, 20, 1001, 2, 0, 1, False)
    assert set(np.unique(y)) == {0, 1}


def test_npz_and_cli(tmp_path, arrays, capsys):
    path = tmp_path / "model.npz"
    save(path, arrays, 123)
    net = load(path)
    main(
        [
            "coach",
            "--model",
            str(path),
            "--me",
            "[01]×2,방@C2",
            "--opp",
            "출@D2,02",
            "--rolls",
            "-1,2",
            "--json",
        ]
    )
    report = json.loads(capsys.readouterr().out)
    assert len(report["choices"]) == 5 and report["best"] == report["choices"][0]
    assert [m["probability"] for m in report["choices"]] == sorted(
        (m["probability"] for m in report["choices"]), reverse=True
    )
    assert any(m["captured"] and m["src"] == 1 and m["roll"] == -1 for m in report["choices"])
    main(["coach", "--model", str(path), "--me", "", "--rolls", "빽도"])
    assert "턴이 끝났습니다" in capsys.readouterr().out
    main(["coach", "--model", str(path), "--me", "01", "--rolls", "윷", "--throw-due"])
    assert "추가 던지기" in capsys.readouterr().out
    main(["positions", "--model", str(path), "--json"])
    rows = json.loads(capsys.readouterr().out)["rows"]
    assert len(rows) == 6
    for turn in (0, 1):
        result = estimate(net, "완주×4", "", turn, 1, 0, 50, 10, 2, 0, 0)
        assert result["probability"] == result["empirical"] == 1
    lo, hi = wilson(50, 100)
    assert lo < 0.5 < hi
    assert "torch" not in sys.modules


def test_malformed_weights_rejected_without_native_crash(arrays):
    with pytest.raises(ValueError):
        _core.Net(arrays[:2])
    with pytest.raises(ValueError):
        _core.Net([arrays[0][:, :-1], *arrays[1:]])
    with pytest.raises(ValueError):
        _core.Net([*arrays[:-1], np.array([np.nan])])


def test_calibration_observes_only_pregame_selected_turns(net):
    from yut.calibration import reliability

    raw = _core.calibration(net, 512, 920, 2, 1, 0, 0, 0)
    assert raw.shape == (512, 4)
    assert np.all((raw[:, 0] >= 1) & (raw[:, 0] <= 40))
    rows = raw[raw[:, 3] >= 0]
    assert 0 < len(rows) < len(raw)
    assert np.all((rows[:, 1:] >= 0) & (rows[:, 1:] <= 1))
    for col in (1, 2):
        data = reliability(rows[:, col], rows[:, 3])
        assert sum(b["n"] for b in data["bins"]) == len(rows)
        assert 0 <= data["ece"] <= 1 and 0 <= data["brier"] <= 1
    perfect = reliability(np.array([0.0, 1.0, 1.0]), np.array([0, 1, 1]))
    assert perfect["brier"] == perfect["ece"] == 0


def test_coach_input_and_ties(tmp_path, arrays, capsys):
    from yut.cli import parse_side
    from yut.game import Piece

    assert parse_side("(C1) × 2 [방]@C2") == [Piece(26), Piece(26), Piece(31)]
    path = tmp_path / "equal.npz"
    save(path, [np.zeros_like(w) for w in arrays], 0)
    main(["coach", "--model", str(path), "--me", "01", "--rolls", "개", "--depth", "0"])
    assert capsys.readouterr().out.count("공동 최선 수") == 2
    for bad in ("31", "01]", "A0", "A1@C2", "01×5", "01×4,02", "[03"):
        with pytest.raises(ValueError):
            parse_side(bad)


def test_rollout_control_preserves_decisions_and_is_zero_for_constant_critic(arrays):
    net = _core.Net([np.zeros_like(w) for w in arrays])
    s = State.make(["출@D2", "방@C2"], [19, 7], turn=1)
    bot = Agent.model(net, 0, 0)
    data = _core.rollouts(net, s.raw, 80, 273, 2, 0, 0)
    outcomes = matches(bot, bot, 80, 273, 1, s)[:, 0]
    np.testing.assert_array_equal(data[:, 0], outcomes)
    np.testing.assert_array_equal(data[:, 1], outcomes)


def test_learned_control_reduces_rollout_variance():
    net = load()
    s = State.make([6] * 4)
    bot = Agent.model(net, 1, 1)
    data = _core.rollouts(net, s.raw, 512, 123, 2, 1, 1)
    outcomes = matches(bot, bot, 512, 123, 2, s)[:, 0]
    np.testing.assert_array_equal(data[:, 0], outcomes)
    assert data[:, 1].var() < data[:, 0].var()
    assert abs(data[:, 1].mean() - data[:, 0].mean()) < 0.06
