"""Command line entry point. `prove` runs the proof search, the other subcommands are placeholders until their stage lands."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
import sys

from svmini import __version__

PROVE_SUMMARY = "close the holes of an AnTT file with local proof search"
PLANNED_COMMANDS = {
    "signatures": "print the compressed context (imports, data, lemma signatures) above a hole",
    "eval": "score a model on the frozen hole benchmarks",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="svmini", description="Local 4B proof model for Rattle and AnTT.")
    parser.add_argument("--version", action="version", version=f"svmini {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prove", help=PROVE_SUMMARY)
    for name, summary in PLANNED_COMMANDS.items():
        commands.add_parser(name, help=f"{summary} (not implemented yet)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments[:1] == ["prove"]:  # has a parser of its own, which must see its arguments as they were typed
        from svmini.prover import main_prove

        return main_prove(arguments[1:])
    args, _ = build_parser().parse_known_args(arguments)
    print(f"svmini {args.command}: not implemented in {__version__}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
