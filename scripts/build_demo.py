"""Build an offline copy of the Pages game with the released C++ weights."""

import argparse
import base64
import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build():
    def source(name):
        return (ROOT / "web" / name).read_text(encoding="utf-8")

    model = (ROOT / "artifacts/alpha-yut.bin").read_bytes()
    if len(model) != 160420 or struct.unpack_from("<8sIIII", model) != (
        b"ALPHAYUT",
        1,
        384,
        96,
        32,
    ):
        raise ValueError("Unexpected model layout")
    data = base64.b64encode(model).decode("ascii")
    engine = re.sub(r"^export function ", "function ", source("engine.js"), flags=re.M)
    script = f"""(() => {{
'use strict';
function createEngine() {{
{engine}
return {{createGame, square, moves, throwResult, play, trace, loadModel, rankMoves, sampleThrow, rollFor}};
}}
const modelData = '{data}';
{source("art.js")}
{source("app.js")}
}})();"""
    if "</script" in script.lower():
        raise ValueError("Unexpected script terminator")
    return (
        source("template.html")
        .replace("/* stylesheet */", source("style.css"))
        .replace("/* game */", script)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/index.html")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    html = build().encode("utf-8")
    if args.check:
        if not args.output.exists() or args.output.read_bytes() != html:
            parser.error(
                "Stale demo. Run python3 scripts/build_demo.py and include docs/index.html"
            )
        print("Verified", args.output)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(html)
        print("Built", args.output, len(html), "bytes")


if __name__ == "__main__":
    main()
