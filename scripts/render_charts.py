"""Draw offline SVG figures from the released benchmark logs using only Python."""

from __future__ import annotations

import argparse
import hashlib
import json
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks"
CHARTS = ROOT / "docs/charts"
INK, MUTED, LINE = "#122f38", "#49616c", "#d9e3e4"
TEAL, BLUE, ORANGE = "#007663", "#335ab3", "#b14d17"
BOTS = {
    "risk": ("Risk-aware", TEAL),
    "greedy": ("Advance & capture", BLUE),
    "random": ("Random", ORANGE),
}


class Figure:
    def __init__(self, title: str, subtitle: str, height: int):
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 {height}" width="920" height="{height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title>',
            f'<desc id="desc">{escape(subtitle)}</desc>',
            f'<rect width="920" height="{height}" fill="#ffffff" rx="14"/>',
            '<g font-family="Helvetica,Arial,sans-serif">',
        ]
        self.text(32, 42, title, 26, INK, bold=True)
        self.text(32, 70, subtitle, 16, MUTED)

    def text(self, x, y, value, size=15, color=INK, anchor="start", bold=False):
        self.parts.append(
            f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{color}" '
            f'text-anchor="{anchor}" font-weight="{700 if bold else 400}">{escape(value)}</text>'
        )

    def line(self, x1, y1, x2, y2, color=LINE, width=1, dash=""):
        style = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(
            f'<line x1="{x1:.2f}" x2="{x2:.2f}" y1="{y1:.2f}" y2="{y2:.2f}" '
            f'stroke="{color}" stroke-width="{width}"{style}/>'
        )

    def dot(self, x, y, color, radius=4):
        self.parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}" fill="{color}"/>')

    def svg(self):
        return "\n".join([*self.parts, "</g>", "</svg>", ""])


def results_chart(release):
    f = Figure(
        "Win rate against three opponents",
        "20,000 games per opponent   /   10,000 per seat   /   95% paired intervals",
        358,
    )

    def xpos(percent):
        return 220 + (percent - 50) * 8.6

    for n in range(50, 101, 10):
        x = xpos(n)
        f.line(x, 111, x, 292)
        f.text(x, 320, f"{n}%", 14, MUTED, "middle")
    f.line(xpos(60), 111, xpos(60), 292, MUTED, 1.5, "4 5")
    f.text(xpos(60), 102, "60% target", 14, MUTED, "middle")
    f.text(697, 102, "Mean", 14, MUTED, "middle")
    f.text(818, 102, "95% CI", 14, MUTED, "middle")
    for i, (bot, (name, color)) in enumerate(BOTS.items()):
        row = release["results"][bot]
        if row["games"] != 20000:
            raise ValueError("Expected the 20,000-game release evaluation")
        y = 139 + i * 63
        lo, hi = row["paired_ci95"]
        x1, x2 = xpos(lo * 100), xpos(hi * 100)
        f.line(220, y, 650, y)
        f.line(x1, y, x2, y, color, 3)
        for x in (x1, x2):
            f.line(x, y - 7, x, y + 7, color, 2)
        f.dot(xpos(row["rate"] * 100), y, color, 3.5)
        f.text(32, y + 6, name, 18, color, bold=True)
        f.text(697, y + 6, f"{row['rate']:.3%}", 17, INK, "middle", True)
        f.text(818, y + 6, f"{lo:.2%} – {hi:.2%}", 15, MUTED, "middle")
    return f.svg()


def learning_chart(rows):
    base = [r for r in rows if r["step"] <= 3000]
    tuned = [r for r in rows if r["step"] > 3000]
    if (
        len(base) != 21
        or len(tuned) != 4
        or any(r["results"][b]["games"] != 3000 for r in rows for b in BOTS)
    ):
        raise ValueError("Validation cadence differs from the release")
    f = Figure(
        "Validation across two rule versions",
        "3,000 games per opponent at each checkpoint   /   Two turns, one extra throw",
        448,
    )
    for x, (name, color) in zip((34, 195, 417), BOTS.values()):
        f.line(x, 105, x + 22, 105, color, 3)
        f.text(x + 30, 110, name, 16, color, bold=True)
    f.text(74, 151, "Original rule", 16, INK, bold=True)
    f.text(655, 151, "Corrected Back-Do", 16, INK, bold=True)

    def ypos(rate):
        return 389 - (rate - 0.35) * 334

    for tick in range(40, 101, 10):
        y = ypos(tick / 100)
        f.text(58, y + 5, f"{tick}%", 14, MUTED, "end")
        for left, right in ((74, 600), (655, 880)):
            f.line(left, y, right, y, MUTED if tick == 60 else LINE, 1, "4 4" if tick == 60 else "")
    for series, lo, hi in ((base, 74, 600), (tuned, 655, 880)):

        def xval(step):
            return lo + (hi - lo) * (step - series[0]["step"]) / (
                series[-1]["step"] - series[0]["step"]
            )

        for k, (_, color) in BOTS.items():
            pts = [(xval(r["step"]), ypos(r["results"][k]["rate"])) for r in series]
            for p, q in zip(pts, pts[1:]):
                f.line(*p, *q, color, 2.5)
            for x, y in pts:
                f.dot(x, y, color, 3.4)
        for r in series:
            if len(series) < 5 or r["step"] == 1 or r["step"] % 600 == 0:
                f.text(xval(r["step"]), 405, f"{r['step']:,}", 14, MUTED, "middle")
    f.text(
        474,
        433,
        "Training iteration   /   1,024 self-play games per iteration",
        15,
        MUTED,
        "middle",
    )
    return f.svg()


def render(check=False):
    validation = [json.loads(line) for line in (DATA / "validation.jsonl").read_text().splitlines()]
    results = json.loads((DATA / "final.json").read_text())
    if results["sha256"] != hashlib.sha256((ROOT / "yut/model.npz").read_bytes()).hexdigest():
        raise ValueError("The final evaluation belongs to another model")
    for name, svg in (
        ("win-rates", results_chart(results)),
        ("learning", learning_chart(validation)),
    ):
        path = CHARTS / f"{name}.svg"
        if check:
            if path.read_text(encoding="utf-8") != svg:
                raise ValueError(f"Stale chart {name}")
        else:
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    render(parser.parse_args().check)
