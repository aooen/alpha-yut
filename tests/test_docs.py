"""Keep both quick starts, the release report and the underlying data in sync."""

import base64
import json
import re
import shlex
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from scripts import build_demo, render_charts, report_tables
from yut.game import WEIGHTS

ROOT = Path(__file__).resolve().parents[1]


def test_offline_demo_contains_latest_model():
    html = (ROOT / "docs/index.html").read_text(encoding="utf-8")
    assert html == build_demo.build()
    encoded = re.search(r"const modelData = '([^']+)';", html)
    assert encoded
    weights = (ROOT / "artifacts/alpha-yut.bin").read_bytes()
    assert base64.b64decode(encoded.group(1), validate=True) == weights
    assert not re.search(r"<(?:script|img|iframe)\b[^>]*\bsrc=", html, re.I)


def test_release_tables_and_figures():
    report_tables.render(check=True)
    render_charts.render(check=True)
    for svg in (ROOT / "docs").rglob("*.svg"):
        assert ET.parse(svg).getroot().tag == "{http://www.w3.org/2000/svg}svg"


def test_relative_links_and_anchors():
    docs = [ROOT / n for n in ("README.md", "README.ko.md", "benchmarks/README.md")]
    for page in docs + list((ROOT / "docs").rglob("*.md")):
        contents = page.read_text(encoding="utf-8")
        for link in re.findall(r"\[[^\]\n]*\]\(([^)\n]+)\)", contents):
            if "://" in link:
                continue
            relative, _, anchor = link.partition("#")
            target = page.parent / relative if relative else page
            assert target.exists(), (page, link)
            if anchor:
                headers = re.findall(r"^#+ (.+)$", target.read_text(encoding="utf-8"), re.M)
                ids = [re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headers]
                assert anchor in ids, (page, link)


@pytest.mark.parametrize("name", ["README.md", "README.ko.md"])
def test_quick_start(name):
    page = (ROOT / name).read_text(encoding="utf-8")
    for weight in WEIGHTS.values():
        assert f"{weight}/625 ({weight / 625:.2%})" in page
    results = {}
    for report in ("comparison", "final"):
        data = json.loads((ROOT / f"benchmarks/{report}.json").read_text(encoding="utf-8"))
        results.update(data["results"])
    for key, setting in zip(
        report_tables.SEARCH, ("0 | 0", "1 | 1", "2 | 1", "2 | 2"), strict=True
    ):
        assert f"| {setting} | {results[key]['rate']:.3%} |" in page

    subprocess.run(["make", "coach"], cwd=ROOT, check=True)
    command = re.search(r"^\./build/alpha-yut coach --me .+$", page, re.M)
    args = shlex.split(command.group())
    output = subprocess.check_output(args, cwd=ROOT, encoding="utf-8", timeout=30)
    example = re.search(r"```text\n(.*?)\n```", page, re.S)
    assert example.group(1) in output
