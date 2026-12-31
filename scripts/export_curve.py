"""Convert validation logs to a wide CSV with one row per evaluation."""

import argparse
import csv
import json
from pathlib import Path

from yut.ai import BASELINES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("log", nargs="?", type=Path, default=Path("benchmarks/validation.jsonl"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    target = args.out or args.log.with_name("learning.csv")
    with (
        args.log.open(encoding="utf-8") as src,
        target.open("w", encoding="utf-8", newline="") as dst,
    ):
        writer = csv.writer(dst)
        fields = ("games", "wins", "first", "second", "rate")
        writer.writerow(
            ["step", "selfplay_games", "depth", "bonus", "seed"]
            + [f"{name}_{field}" for name in BASELINES for field in fields]
        )
        for line in src:
            row = json.loads(line)
            values = [row[k] for k in ("step", "games", "depth", "bonus", "seed")]
            for name in BASELINES:
                for field in fields:
                    number = row["results"][name][field]
                    values.append(round(number, 8))
            writer.writerow(values)


if __name__ == "__main__":
    main()
