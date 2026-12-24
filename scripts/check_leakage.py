"""Audit a JSONL dataset against ProofBench, rat-sdk and the frozen dev set.

    python3 scripts/check_leakage.py --dataset train.jsonl \
        --rattle-dir RATTLE --proofbench-dir PROOFBENCH --rat-sdk-dir RAT_SDK

The directories default to SVMINI_RATTLE_DIR, SVMINI_PROOFBENCH_DIR and SVMINI_RAT_SDK_DIR. The dev set is
`benchmarks/dev_150.jsonl` of this repository; when that file is itself the dataset, it is audited against the
other two alone. Exit code 0 means no leak, 1 means leaks, 2 means that the audit could not run.
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from svmini.leakage import ForbiddenIndex, audit_training_records, read_jsonl
from svmini.proofbench import sha256

DEV_SET = REPO_ROOT / "benchmarks" / "dev_150.jsonl"
SHOWN = 50


def add_source_arguments(parser: argparse.ArgumentParser) -> None:
    for flag, variable in (
        ("--rattle-dir", "SVMINI_RATTLE_DIR"),
        ("--proofbench-dir", "SVMINI_PROOFBENCH_DIR"),
        ("--rat-sdk-dir", "SVMINI_RAT_SDK_DIR"),
    ):
        value = os.environ.get(variable)
        parser.add_argument(
            flag, type=Path, default=Path(value) if value else None, required=not value, help=f"default: ${variable}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit a JSONL dataset for benchmark leakage.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--dev", type=Path, default=DEV_SET, help="frozen dev set (default: benchmarks/dev_150.jsonl)")
    add_source_arguments(parser)
    args = parser.parse_args(argv)
    try:
        records = read_jsonl(args.dataset)
        # Only the frozen file itself is exempt. A copy of it under another name is a leak.
        is_dev = args.dataset.resolve() == args.dev.resolve()
        dev = [] if is_dev else read_jsonl(args.dev)
        index = ForbiddenIndex.build(args.rattle_dir, args.proofbench_dir, args.rat_sdk_dir, dev)
        report = audit_training_records(records, index)
    except (OSError, ValueError, KeyError) as error:
        print(f"check_leakage: cannot audit: {type(error).__name__}: {error}", file=sys.stderr)
        return 2

    against = "ProofBench and rat-sdk" if is_dev else f"ProofBench, rat-sdk and {len(dev)} dev tasks"
    print(f"dataset: {args.dataset.name}, {report.total_records} records, sha256 {sha256(args.dataset.read_bytes())}")
    print(f"index: {against}; {len(index.names)} names, {len(index.canonical)} statements")
    if is_dev:
        print("note: this is the dev set itself, so it is not compared with itself")
    for violation in report.violations[:SHOWN]:
        print(f"LEAK {violation.record}: {violation.reason}: {violation.detail}")
    if len(report.violations) > SHOWN:
        print(f"... and {len(report.violations) - SHOWN} more")
    for reason, count in report.counts_by_reason.items():
        print(f"  {reason}: {count}")
    print(f"{'PASSED' if report.passed else 'FAILED'}: {len(report.violations)} leaks")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
