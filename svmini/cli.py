"""Command line entry point. Subcommands are placeholders until their stage lands."""
from __future__ import annotations

import argparse
import sys

from svmini import __version__

PLANNED_COMMANDS = {
    "prove": "close the holes of an AnTT file with local proof search",
    "signatures": "print the compressed context (imports, data, lemma signatures) above a hole",
    "eval": "score a model on the frozen hole benchmarks",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="svmini", description="Local 4B proof model for Rattle and AnTT.")
    parser.add_argument("--version", action="version", version=f"svmini {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, summary in PLANNED_COMMANDS.items():
        commands.add_parser(name, help=f"{summary} (not implemented yet)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args, _ = build_parser().parse_known_args(argv)
    print(f"svmini {args.command}: not implemented in {__version__}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
