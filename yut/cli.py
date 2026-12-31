"""Console coach using the same action values as the playing agent."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

from .ai import DEFAULT_MODEL, analyze, load
from .game import ROLL_NAME, Piece, State, label

_ROLL = {name: r for r, name in ROLL_NAME.items()} | {str(r): r for r in ROLL_NAME}
_ROLL["백도"] = -1


def tokens(text: str):
    return [s for s in re.split(r"[\s,，]+", text.strip()) if s]


def parse_side(text: str) -> list[Piece]:
    pieces = []
    for token in tokens(re.sub(r"\s*([*×xX])\s*", r"\1", text)):
        match = re.fullmatch(r"([^×*xX]+)(?:[×*xX]([1-4]))?", token)
        if not match:
            raise ValueError(f"말 표기 오류 {token!r} (입력 예시 [06]×2,방@C2)")
        piece = Piece.parse(match[1])
        pieces.extend([piece] * int(match[2] or 1))
    if len(pieces) > 4:
        raise ValueError("한 편에 말은 4개까지입니다.")
    return pieces


def parse_rolls(text: str) -> list[int]:
    try:
        return [_ROLL[token] for token in tokens(text)]
    except KeyError as exc:
        raise ValueError(f"알 수 없는 윷 결과 {exc.args[0]!r}") from exc


def show_side(side):
    return " ".join(f"{p}×{n}" if n > 1 else str(p) for p, n in Counter(side).items())


def add_model_options(parser):
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="학습된 .npz 파일")
    parser.add_argument(
        "--depth",
        type=int,
        choices=range(3),
        default=2,
        help="탐색할 턴 수. 0이면 이동 직후의 가치만 계산합니다.",
    )
    parser.add_argument(
        "--bonus",
        type=int,
        choices=range(4),
        default=2,
        help="한 탐색 경로에서 추가로 전개할 던지기 횟수",
    )
    parser.add_argument("--json", action="store_true", help="기계 판독용 JSON 출력")


def coach_report(net, state, depth, bonus):
    analysis = analyze(net, state, depth, bonus)
    options = []
    for move, prob in analysis.options:
        dest = state.destination(move)
        n = state.count(0, move.src) if move.src else 1
        captured = state.count(1, dest.square) if dest.square != 30 else 0
        joined = state.count(0, dest.square) if dest.square != 30 else 0
        options.append(
            {
                "src": move.src,
                "roll": move.roll,
                "dest": dest.square,
                "via": dest.via,
                "destination": str(dest),
                "moved": n,
                "captured": captured,
                "joined": joined,
                "finished": n if dest.square == 30 else 0,
                "probability": prob,
            }
        )
    return {
        "me": show_side(state.side(0)),
        "opp": show_side(state.side(1)),
        "rolls": list(state.rolls),
        "turn": state.turn,
        "needs_throw": state.needs_throw,
        "winner": state.winner,
        "probability": analysis.value if state.turn == 0 else 1 - analysis.value,
        "best": options[0] if options else None,
        "choices": options,
        "optimal": [item for item in options if abs(item["probability"] - analysis.value) < 1e-12],
        "depth": depth,
        "bonus": bonus,
        "leaves": analysis.leaves,
        "cache_hits": analysis.cache_hits,
    }


def describe(item):
    events = []
    if item["captured"]:
        events.append(f"{item['captured']}개 잡기, 추가 던지기")
    if item["joined"]:
        events.append(f"{item['joined']}개 업기")
    if item["finished"]:
        events.append(f"{item['finished']}개 완주")
    extra = "  (" + ", ".join(events) + ")" if events else ""
    return (
        f"{ROLL_NAME[item['roll']]}  {label(item['src'])}×{item['moved']} → "
        f"{item['destination']}{extra}"
    )


def print_coach(report):
    print(f"내 말   {report['me']}\n상대 말 {report['opp']}")
    if report["winner"] is not None:
        print("게임 종료 · " + ("승리" if report["winner"] == 0 else "패배"))
    elif report["turn"] != 0:
        print("판에 움직일 말이 없어 빽도로 턴이 끝났습니다.")
    elif report["needs_throw"]:
        print("추가 던지기 후 이동권을 선택하세요." if report["rolls"] else "먼저 윷을 던지세요.")
    if not report["choices"]:
        print(f"내 예상 승률 {report['probability']:.2%}")
        return
    print("이동권  " + " · ".join(ROLL_NAME[r] for r in report["rolls"]))
    print("\n예상 승률   합법 선택지")
    for item in report["choices"]:
        print(f"  {item['probability']:6.2%}   {describe(item)}")
    heading = "공동 최선 수" if len(report["optimal"]) > 1 else "최선 수"
    print()
    for best in report["optimal"]:
        print(f"{heading}  {describe(best)}  ·  {best['probability']:.2%}")


def error_message(exc):
    messages = {
        "opponents or conflicting routes share a square": "같은 칸에 양쪽 말이 있거나 업힌 말의 진입 경로가 서로 다릅니다.",
        "both sides cannot have won": "양쪽 말이 모두 완주한 국면은 불가능합니다.",
        "finished game cannot have moves": "이미 끝난 판에는 이동권을 둘 수 없습니다.",
    }
    return messages.get(str(exc), str(exc))


def main(argv=None):
    p = argparse.ArgumentParser(prog="yut", description="윷놀이 AI 코치")
    subs = p.add_subparsers(dest="command", required=True)
    coach = subs.add_parser("coach", help="모든 합법 이동의 예상 승률과 최선 수")
    coach.add_argument("--me", help="내 말 (입력 예시 '05×2,방@C2,완주')")
    coach.add_argument("--opp", help="상대 말 (생략한 말은 대기)")
    coach.add_argument("--rolls", help="이미 보유한 이동권 (입력 예시 '윷,개' 또는 '4,2')")
    coach.add_argument("--throw-due", action="store_true", help="아직 추가 던지기가 남은 상태")
    add_model_options(coach)
    subs.add_parser("positions", add_help=False, help="예시 국면 또는 직접 입력한 국면 비교")
    subs.add_parser("benchmark", add_help=False, help="선·후공 교환 벤치마크")
    subs.add_parser("calibration", add_help=False, help="국면 승률 예측 검증")
    subs.add_parser("train", add_help=False, help="자가 대국 학습")
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ("positions", "benchmark", "train", "calibration"):
        from importlib import import_module

        return import_module(f".{args[0]}", __package__).main(args[1:])
    if "--rolls" in args:
        i = args.index("--rolls")
        if i + 1 < len(args) and args[i + 1].startswith("-1"):
            args[i : i + 2] = ["--rolls=" + args[i + 1]]
    a = p.parse_args(args)
    try:
        if a.me is None and a.opp is None and a.rolls is None and not a.json:
            a.me = input("내 말 (입력 예시 05×2,방@C2,완주) > ")
            a.opp = input("상대 말 (빈칸은 모두 대기) > ")
            a.rolls = input("이동권 (입력 예시 윷,개) > ")
        state = State.make(
            parse_side(a.me or ""),
            parse_side(a.opp or ""),
            rolls=parse_rolls(a.rolls or ""),
            needs_throw=True if a.throw_due else None,
        )
        report = coach_report(load(a.model), state, a.depth, a.bonus)
    except (ValueError, OSError, EOFError, KeyError) as exc:
        p.error(error_message(exc))
    if a.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print_coach(report)


if __name__ == "__main__":
    main()
