"""Build the S1 training corpus and its manifest.

    python3 scripts/build_s1_corpus.py --out-dir OUT --rattle-dir RATTLE --proofbench-dir PROOFBENCH \
        --rat-sdk-dir RAT_SDK --antt-bin ANTT --tokenizer-path TOKENIZER --v1-conversations V1.jsonl

Writes `train_s1.jsonl`, ready for `scripts/train.py`, and `s1_manifest.json`. The paths default to SVMINI_RATTLE_DIR,
SVMINI_PROOFBENCH_DIR, SVMINI_RAT_SDK_DIR, SVMINI_ANTT_BIN, SVMINI_TOKENIZER_PATH and SVMINI_V1_CONVERSATIONS_PATH.
The same seed and sources give the same file, byte for byte.

Nothing is written unless every bucket is full, every mask is right, no record leaks a frozen task, and the scan for names,
secrets and private paths finds nothing. Exit code 0 means built, 1 means refused, 2 means that the build could not start.
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterator, Sequence
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for entry in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from check_leakage import DEV_SET, add_source_arguments
from hygiene_check import Violation, scan_text

from svmini.constants import DEFAULT_MAX_LENGTH, RATTLE_COMMIT
from svmini.corpus import (
    SEED, SHARES, Build, BuildError, CorpusBuilder, Record, RecordingChecker, allocation, check_shares, plain_text,
    supervised_answers,
)
from svmini.leakage import RATTLEBENCH, ForbiddenIndex, audit_training_records, read_jsonl
from svmini.masking import MaskingError
from svmini.proofbench import sha256

LEAN_SET = REPO_ROOT / "benchmarks" / "lean_50.jsonl"
SUBHOLE_KINDS = ("decompose", "close_subhole")
MAX_WORKERS = 2  # a check of the larger libraries takes hundreds of megabytes
_TOOLS = re.compile(r"(?i)\b(?:llms?|language models?|chatgpt|gpt-?\d[\w.]*|claude|copilot|codex|gemini|anthropic|openai)\b")


def violations_of(where: str, text: str) -> Iterator[Violation]:
    yield from scan_text(where, text)
    for match in _TOOLS.finditer(text):
        yield Violation(where, text.count("\n", 0, match.start()) + 1, "name of a tool", match.group())


def breaks_hygiene(text: str) -> bool:
    return next(violations_of("record", text), None) is not None


def percentiles(values: Sequence[int]) -> dict[str, int]:
    ranked = sorted(values)
    at = lambda share: ranked[min(len(ranked) - 1, int(share * len(ranked)))]
    return {"p50": at(0.50), "p90": at(0.90), "p99": at(0.99), "max": ranked[-1], "total": sum(ranked)}


def shares(counts: Counter[str], total: int) -> dict[str, dict[str, float]]:
    return {name: {"count": count, "percent": round(100 * count / total, 2)} for name, count in sorted(counts.items())}


def dump(records: Sequence[Record]) -> str:
    return "".join(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in records)


def summary(build: Build, checker: RecordingChecker) -> dict[str, Any]:
    records = build.records
    total = len(records)

    def count(key: str, chosen: Sequence[Record] = records) -> Counter[str]:
        return Counter(record[key] for record in chosen if key in record)

    buckets = {name: [record for record in records if record["bucket"] == name] for name in SHARES}
    antt, rattle = buckets["pure_antt"], buckets["rattle_proof"]
    subholes = [record for record in records if record["kind"] in SUBHOLE_KINDS]
    invariants = [record for record in rattle if record.get("style") == "invariant"]
    return {
        "records": total,
        "buckets": shares(count("bucket"), total),
        "modes": {
            "all": shares(count("mode"), total), "pure_antt": shares(count("mode", antt), len(antt)),
            "rattle_proof": shares(count("mode", rattle), len(rattle)),
        },
        "subhole_decomp": {
            "count": len(subholes), "percent_of_antt_and_rattle": round(100 * len(subholes) / len(antt + rattle), 2),
            "kinds": dict(sorted(count("kind", subholes).items())),
            "buckets": dict(sorted(count("bucket", subholes).items())),
            "closed_forms": dict(sorted(count("form", subholes).items())),
        },
        "invariants": {"count": len(invariants), "percent_of_rattle": round(100 * len(invariants) / len(rattle), 2)},
        "rattle_styles": dict(sorted(count("style", rattle).items())),
        "kinds": dict(sorted(count("kind").items())),
        "mistakes": dict(sorted(count("mistake").items())),
        "groups": {name: dict(sorted(count("group", chosen).items())) for name, chosen in buckets.items()},
        "antt": {
            "verified_records": sum(record["antt_verified"] for record in records),
            "verified_records_by_bucket": {name: sum(record["antt_verified"] for record in chosen) for name, chosen in buckets.items()},
            "verification_sources": dict(sorted(count("verification_source").items())),
            "file_checks": {"run": build.checks["files_checked"], "accepted": build.checks["files_accepted"]},
            "hole_checks": {
                "sampled_whole_terms_graded": build.checks["holes_graded"],
                "files_checked_with_open_holes": build.checks["files_with_open_holes"],
                "splits_tried": build.checks["splits_tried"], "splits_confirmed": build.checks["splits_confirmed"],
                "repairs_tried": build.checks["repairs_tried"], "refusals_captured": build.checks["refusals_captured"],
            },
            "runs_of_the_binary": {"live": checker.live, "taken_from_log": checker.resumed},
        },
        "dropped": {"overlong": build.dropped["overlong"]} | dict(sorted(build.dropped.items())),
        "tokens": percentiles(list(build.tokens.values())) | {"max_length": DEFAULT_MAX_LENGTH},
        "mask_audit": {
            "conversations": total, "assistant_turns": build.assistant_turns, "supervised_turns": build.supervised_turns,
            "verified_turns": build.verified_turns, "percent": round(100 * build.verified_turns / build.supervised_turns, 2),
        },
        "misused_first_of_in_targets": sum(
            "first_of" in answer for record in records if record["bucket"] != "v1_replay" for answer in supervised_answers(record)
        ),
    }


def path_argument(variable: str) -> dict[str, Any]:
    value = os.environ.get(variable)
    return {"type": Path, "default": Path(value) if value else None, "required": not value, "help": f"default: ${variable}"}


def parse_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the S1 training corpus.")
    add_source_arguments(parser)
    parser.add_argument("--dev-file", type=Path, default=DEV_SET, help="frozen dev set (default: benchmarks/dev_150.jsonl)")
    parser.add_argument(
        "--rattlebench-file", type=Path, default=RATTLEBENCH, help="frozen RattleBench (default: benchmarks/rattlebench_1000.jsonl)"
    )
    parser.add_argument("--antt-bin", **path_argument("SVMINI_ANTT_BIN"))
    parser.add_argument("--tokenizer-path", **path_argument("SVMINI_TOKENIZER_PATH"))
    parser.add_argument("--v1-conversations", **path_argument("SVMINI_V1_CONVERSATIONS_PATH"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--target-size", type=int, default=4000)
    parser.add_argument("--workers", type=int, choices=range(1, MAX_WORKERS + 1), default=MAX_WORKERS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--check-log", type=Path, help="keep what AnTT said here, so that a build that was cut off can go on")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_arguments(argv)
    begin = time.monotonic()

    def report(line: str) -> None:
        print(f"[{time.monotonic() - begin:6.0f} s] {line}", flush=True)

    try:
        if args.out_dir.resolve().is_relative_to(REPO_ROOT):
            raise ValueError("--out-dir is inside the repository; the corpus is not committed")
        allocation(args.target_size)
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, local_files_only=True)
        dev = read_jsonl(args.dev_file)
        bench = read_jsonl(args.rattlebench_file)
        index = ForbiddenIndex.build(args.rattle_dir, args.proofbench_dir, args.rat_sdk_dir, dev, bench)
        rows = read_jsonl(args.v1_conversations)
        if args.check_log:
            args.check_log.parent.mkdir(parents=True, exist_ok=True)
        checker = RecordingChecker(args.antt_bin, args.rattle_dir, args.check_log)
    except (ImportError, OSError, ValueError, KeyError) as error:
        print(f"build_s1_corpus: cannot start: {type(error).__name__}: {error}", file=sys.stderr)
        return 2

    try:
        builder = CorpusBuilder(
            args.rattle_dir, index, checker, tokenizer, breaks_hygiene, seed=args.seed, workers=args.workers, report=report
        )
        build = builder.run(args.target_size, rows, LEAN_SET.read_text(encoding="utf-8"))
        text = dump(build.records)
        # Once more over what is about to be written, and not over what the builder believes.
        records = [json.loads(line) for line in text.splitlines()]
        audit = audit_training_records(records, index)
        found = [str(violation) for violation in scan_text("train_s1.jsonl", text)]
        for number, record in enumerate(records, 1):
            found += [str(violation) for violation in violations_of(f"train_s1.jsonl line {number}", plain_text(record))]
        facts = summary(build, checker)
        if not audit.passed:
            raise BuildError(f"{len(audit.violations)} leaks, the first: {audit.violations[0]}")
        if found:
            raise BuildError(f"{len(found)} hygiene violations, the first: {found[0]}")
        if facts["misused_first_of_in_targets"]:
            raise BuildError("a target wraps ordinary terms in first_of")
        if not build.verified_turns == build.supervised_turns > 0:
            raise BuildError("not every supervised turn has a verified mask")
        if any(not record["antt_verified"] for record in records if record["bucket"] in ("pure_antt", "error_fix")):
            raise BuildError("a pure AnTT proof was not checked")
        check_shares(Counter(record["bucket"] for record in records))
    except (BuildError, MaskingError) as error:
        print(f"build_s1_corpus: refused: {error}", file=sys.stderr)
        return 1

    manifest = {
        "schema": "svmini.s1_manifest.v1", "seed": args.seed, "target_size": args.target_size,
        "train_file": "train_s1.jsonl", "train_sha256": sha256(text.encode()),
        "sources": {
            "rattle_commit": RATTLE_COMMIT, "antt_sha256": sha256(checker.binary.read_bytes()),
            "dev_file_sha256": sha256(args.dev_file.read_bytes()),
            "rattlebench_file_sha256": sha256(args.rattlebench_file.read_bytes()),
            "v1_conversations_sha256": sha256(args.v1_conversations.read_bytes()),
            "tokenizer_sha256": sha256((args.tokenizer_path / "tokenizer.json").read_bytes()),
        },
        **facts,
        "leakage_audit": {
            "records": audit.total_records, "dev_tasks": len(dev), "rattlebench_tasks": len(bench),
            "violations": len(audit.violations),
        },
        "hygiene_scan": {"violations": len(found)},
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, content in (("train_s1.jsonl", text), ("s1_manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")):
        part = args.out_dir / f"{name}.part"
        part.write_text(content, encoding="utf-8")
        part.replace(args.out_dir / name)
    report(f"wrote {len(records)} records, sha256 {manifest['train_sha256']}")
    shown = ("buckets", "modes", "subhole_decomp", "invariants", "mistakes", "antt", "dropped", "tokens")
    print(json.dumps({key: manifest[key] for key in shown}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
