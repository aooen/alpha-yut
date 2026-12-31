"""Regenerate or verify the numeric tables embedded in the release documents."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks"
OPPONENTS = (
    ("risk", "Risk-aware", "위험 회피"),
    ("greedy", "Advance and capture", "전진·잡기"),
    ("random", "Random", "랜덤"),
)
SEARCH = (
    "value_only_vs_risk",
    "depth1_bonus1_vs_risk",
    "depth2_bonus1_vs_risk",
    "risk",
)


def read(name):
    return json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))


def interval(pair):
    return f"{pair[0]:.2%}–{pair[1]:.2%}"


def match_row(name, stats):
    return (
        f"| {name} | {stats['wins']:,} | {stats['first']:.2%} | {stats['second']:.2%} "
        f"| **{stats['rate']:.3%}** | {interval(stats['paired_ci95'])} |"
    )


def difference_rows():
    # The series use the same throw streams in the same order. Retain both
    # correlations: between seats in a pair and between policies on that pair.
    series = []
    for key in SEARCH:
        wins = np.load(DATA / "raw" / f"{key}.npy", allow_pickle=False)[:, 0]
        series.append(wins.reshape(-1, 2).mean(axis=1))
    for i, j, name in (
        (1, 0, "Current turn (1, 1) minus value only (0, 0)"),
        (2, 1, "Reply (2, 1) minus current turn (1, 1)"),
        (3, 2, "Two extra throws (2, 2) minus one (2, 1)"),
        (3, 0, "Coach default (2, 2) minus value only (0, 0)"),
    ):
        delta = (series[i] - series[j]) * 100
        mean = delta.mean()
        half = 1.95996398454 * delta.std(ddof=1) / len(delta) ** 0.5
        yield f"| {name} | {mean:+.3f} | [{mean - half:+.3f}, {mean + half:+.3f}] |"


def position_rows():
    quick, full = (read(f)["rows"] for f in ("positions", "positions_full"))
    for a, b in zip(quick, full, strict=True):
        if any(a[k] != b[k] for k in ("me", "opp", "turn", "probability")):
            raise ValueError("Position definitions or predictions disagree")
        turn = "Opponent" if a["turn"] else "You"
        yield (
            f"| {a['me']} | {turn} | {a['probability']:.2%} | {a['empirical']:.2%} "
            f"| {b['empirical']:.2%} | {b['controlled']:.2%} "
            f"({interval(b['controlled_ci95'])}) |"
        )


def tables():
    final, cmp, cal = (read(f) for f in ("final", "comparison", "calibration"))
    if len({r["sha256"] for r in (final, cmp, cal)}) != 1 or final["seed"] != cmp["seed"]:
        raise ValueError("Model or evaluation seeds differ between files")
    results = final["results"] | cmp["results"]
    yield "main", [match_row(en, results[k]) for k, en, _ in OPPONENTS]
    yield "korean", [match_row(ko, results[k]) for k, _, ko in OPPONENTS]
    yield (
        "baselines",
        [
            match_row(name, results[key])
            for name, key in (
                ("Risk-aware vs. advance and capture", "risk_vs_greedy"),
                ("Risk-aware vs. random", "risk_vs_random"),
            )
        ],
    )
    yield (
        "depth",
        [
            match_row(name, results[key])
            for name, key in zip(("(0, 0)", "(1, 1)", "(2, 1)", "(2, 2)"), SEARCH, strict=True)
        ],
    )
    yield "deltas", list(difference_rows())
    yield (
        "calibration",
        [
            f"| {name} | {cal[k]['brier']:.5f} | {cal[k]['ece'] * 100:.3f} |"
            for name, k in (("Network", "network"), ("Expectimax (2, 2)", "search"))
        ],
    )
    yield "positions", list(position_rows())


def render(check=False):
    rows = dict(tables())
    for file, keys in (
        ("README.md", ["main"]),
        ("README.ko.md", ["korean"]),
        (
            "docs/benchmark-report.md",
            ["main", "baselines", "depth", "deltas", "calibration", "positions"],
        ),
    ):
        path = ROOT / file
        original = draft = path.read_text(encoding="utf-8")
        for key in keys:
            start, end = f"<!-- table {key} -->\n", "<!-- end table -->"
            before, block = draft.split(start)
            table, after = block.split(end, 1)
            # Preserve the localized header and the alignment row.
            header = table.strip().splitlines()[:2]
            if len(header) != 2 or not header[1].startswith("|---"):
                raise ValueError(f"Missing header for {key} in {file}")
            table = "\n".join([*header, *rows[key]])
            draft = before + start + "\n" + table + "\n\n" + end + after
        if draft != original:
            if check:
                raise ValueError(f"Stale data in {file}")
            path.write_text(draft, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    render(parser.parse_args().check)
