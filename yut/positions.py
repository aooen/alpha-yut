"""Evaluate fixed pre-throw situations from the user's point of view."""

from __future__ import annotations

import argparse
import json
import math

from . import _core
from .ai import DEFAULT_THREADS, Agent, analyze, load, matches
from .cli import add_model_options, error_message, parse_side, show_side
from .game import State

EXAMPLES = ("[06]×4", "[10]×3,[02]", "[07]×3,[05]")


def wilson(wins, n):
    z = 1.95996398454
    p = wins / n
    center = p + z * z / (2 * n)
    delta = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [(center - delta) / (1 + z * z / n), (center + delta) / (1 + z * z / n)]


def estimate(
    net, me, opp, turn, depth, bonus, rollouts, seed, threads, sim_depth, sim_bonus, control=False
):
    state = State.make(parse_side(me), parse_side(opp), turn=turn)
    value = analyze(net, state, depth, bonus).value
    row = {
        "me": show_side(state.side(0)),
        "opp": show_side(state.side(1)),
        "turn": turn,
        "probability": value if turn == 0 else 1 - value,
    }
    if rollouts:
        if control:
            data = _core.rollouts(net, state.raw, rollouts, seed, threads, sim_depth, sim_bonus)
            # Do not clip individual observations. The added term has mean zero
            # conditionally on the trajectory up to every throw, not per game.
            mean = float(data[:, 1].mean())
            half = 1.95996398454 * float(data[:, 1].std(ddof=1)) / math.sqrt(rollouts)
            row.update(controlled=mean, controlled_ci95=[mean - half, mean + half])
        else:
            bot = Agent.model(net, sim_depth, sim_bonus)
            data = matches(bot, bot, rollouts, seed, threads, state)
        wins = int(data[:, 0].sum())
        row.update(
            wins=wins,
            games=rollouts,
            empirical=wins / rollouts,
            ci95=wilson(wins, rollouts),
            seed=seed,
        )
    return row


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="yut positions", description="던지기 전 국면에서 내 편의 승률을 계산합니다."
    )
    add_model_options(p)
    p.add_argument("--me", help="생략하면 요청하신 세 예시를 비교합니다.")
    p.add_argument("--opp", default="", help="기본값은 전부 대기")
    p.add_argument("--turn", choices=("me", "opp", "both"), default="both")
    p.add_argument("--rollouts", type=int, default=0, help="국면별 반복 대국 수")
    p.add_argument(
        "--control", action="store_true", help="던지기 운을 보정한 반복 대국 추정값도 표시합니다."
    )
    p.add_argument("--sim-depth", type=int, choices=range(3), default=1)
    p.add_argument("--sim-bonus", type=int, choices=range(4), default=1)
    p.add_argument("--seed", type=int, default=130205)
    p.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    a = p.parse_args(argv)
    if a.control and a.rollouts < 2:
        p.error("--control 사용 시 --rollouts를 2 이상 지정해 주세요.")
    if not (0 <= a.rollouts <= 10_000_000 and 0 <= a.seed < 2**64 - 5 and 1 <= a.threads <= 128):
        p.error("대국 수, 난수 시드 또는 스레드 수가 범위를 벗어났습니다.")
    try:
        net = load(a.model)
        rows = []
        for i, me in enumerate(EXAMPLES if a.me is None else (a.me,)):
            for turn in {"me": (0,), "opp": (1,), "both": (0, 1)}[a.turn]:
                rows.append(
                    estimate(
                        net,
                        me,
                        a.opp,
                        turn,
                        a.depth,
                        a.bonus,
                        a.rollouts,
                        a.seed + i * 2 + turn,
                        a.threads,
                        a.sim_depth,
                        a.sim_bonus,
                        a.control,
                    )
                )
    except (ValueError, OSError, KeyError) as exc:
        p.error(error_message(exc))
    if a.json:
        print(
            json.dumps(
                {
                    "depth": a.depth,
                    "bonus": a.bonus,
                    "sim_depth": a.sim_depth,
                    "sim_bonus": a.sim_bonus,
                    "rows": rows,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    print(f"상대 {rows[0]['opp']}  ·  던지기 전 내 승률")
    for row in rows:
        turn = "내 차례" if not row["turn"] else "상대 차례"
        text = f"{row['me']}  /  {turn}  {row['probability']:.2%}"
        if a.rollouts:
            lo, hi = row["ci95"]
            text += f"  /  {a.rollouts:,}판 실측 {row['empirical']:.2%}  (95% CI {lo:.2%}~{hi:.2%})"
            if a.control:
                lo, hi = row["controlled_ci95"]
                text += f"  /  보정 {row['controlled']:.2%}  (95% CI {lo:.2%}~{hi:.2%})"
        print(text)


if __name__ == "__main__":
    main()
