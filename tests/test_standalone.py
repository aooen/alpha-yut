"""Exercise the standalone C++17 coach from its public command line."""

import json
import struct
import subprocess
from pathlib import Path

import pytest

from yut.ai import load
from yut.cli import coach_report, parse_rolls, parse_side
from yut.game import State

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "build" / "alpha-yut"
MODEL = ROOT / "artifacts" / "alpha-yut.bin"


@pytest.fixture(scope="module", autouse=True)
def build_coach():
    subprocess.run(["make", "coach"], cwd=ROOT, check=True)


def run(*args, cwd=ROOT, stdin=None, succeeds=True):
    # The native command needs neither Python nor a helper process.
    proc = subprocess.run(
        [str(BINARY), "coach", *args],
        input=stdin,
        cwd=cwd,
        env={"PATH": ""},
        capture_output=True,
        encoding="utf-8",
        timeout=30,
    )
    assert proc.returncode == (0 if succeeds else 2), proc.stderr
    return proc


def assert_same(actual, expected):
    if isinstance(expected, float):
        assert actual == pytest.approx(expected, abs=3e-6)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            assert_same(actual[key], value)
    elif isinstance(expected, list):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected, strict=True):
            assert_same(a, b)
    else:
        assert actual == expected


@pytest.mark.parametrize(
    "me,opp,rolls,depth,bonus,due",
    [
        ("[01]×2,[05],[방]@C2", "[출]@D2,[08]×2", "윷,개", 2, 2, False),
        ("방@A2,01,완주", "출@D2,04,08", "빽도", 1, 1, False),
        ("15@B2,출@19-B2", "B2,D2", "-1,3", 0, 0, False),
        ("19@B2,(C1),출@D2-A2", "방@C2", "백도", 2, 0, False),
        ("D1@A2,D2@A2", "방@C2", "빽도", 2, 1, False),
        ("05,완주", "", "모", 1, 2, True),
        ("완주×3,19", "출", "4,3", 2, 1, False),
        ("완주×4", "", "", 2, 2, False),
        ("", "완주×4", "", 2, 2, False),
        ("", "", "빽도", 2, 2, False),
        ("", "", "윷,빽도", 2, 2, False),
        ("완주×3", "", "모,빽도", 2, 2, False),
        ("", "", "", 2, 2, False),
    ],
)
def test_cpp_and_python_agree_on_every_action(me, opp, rolls, depth, bonus, due):
    state = State.make(
        parse_side(me), parse_side(opp), rolls=parse_rolls(rolls), needs_throw=True if due else None
    )
    expected = coach_report(load(), state, depth, bonus)
    flags = ["--throw-due"] if due else []
    result = run(
        "--me",
        me,
        "--opp",
        opp,
        "--rolls",
        rolls,
        "--depth",
        str(depth),
        "--bonus",
        str(bonus),
        "--json",
        *flags,
    )
    assert_same(json.loads(result.stdout), expected)


def test_aliases_interactive_and_relocated_model(tmp_path):
    cli = run(
        "--model",
        str(MODEL),
        "--me",
        "01 x 2,05,center@c2",
        "--opp",
        "exit@D2，08*2",
        "--rolls=yut,gae",
        cwd=tmp_path,
    )
    assert "Best" in cli.stdout and "Yut [01]x2 -> [05]" in cli.stdout
    assert "stack with 1" in cli.stdout
    prompt = run(stdin="방@C2,01,완주\n출@D2,04,08\n빽도\n")
    assert "capture 1, extra throw" in prompt.stdout
    assert "[CENTER]x1 -> [C2]" in prompt.stdout
    assert "Turn passes" in run("--rolls", "back-do").stdout
    hand = run(
        "--me",
        "exitx2,home,done",
        "--rolls",
        "back-do do gae geol yut mo",
        "--depth",
        "0",
        "--json",
    )
    assert json.loads(hand.stdout)["rolls"] == [-1, 1, 2, 3, 4, 5]


def test_invalid_input_rejected():
    for args in [
        ("--me", "31"),
        ("--me", "05x5"),
        ("--me", "EXIT@C2"),
        ("--me", "center@A2", "--opp", "방@C2"),
        ("--rolls", "0"),
        ("--rolls",),
        ("--bonus", "4"),
        ("--depth", "-1"),
        ("--me", "01x2x2"),
    ]:
        result = run(*args, succeeds=False)
        assert not result.stdout and result.stderr


def test_model_loader_rejects_malformed_files(tmp_path):
    data = MODEL.read_bytes()
    path = tmp_path / "bad.bin"
    for content in [
        data[:-1],
        data + b"x",
        b"?" + data[1:],
        data[:8] + struct.pack("<I", 99) + data[12:],
        data[:12] + struct.pack("<I", 0) + data[16:],
        data[:32] + struct.pack("<f", float("nan")) + data[36:],
        data[:-4] + struct.pack("<f", float("inf")),
    ]:
        path.write_bytes(content)
        result = run("--model", str(path), "--json", succeeds=False)
        assert not result.stdout and result.stderr
