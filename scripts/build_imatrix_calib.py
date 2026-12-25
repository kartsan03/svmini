"""Build the text that `llama-imatrix` measures activations on, from the training corpus alone.

    python3 scripts/build_imatrix_calib.py --train-file train_s1.jsonl --tokenizer-path TOKENIZER --out-dir OUT \
        [--rattle-dir RATTLE --proofbench-dir PROOFBENCH --rat-sdk-dir RAT_SDK]

Writes `imatrix_calib.txt` and `imatrix_calib_manifest.json`: 200 conversations, 40% pure AnTT, 40% Rattle proofs with loop
invariants, 15% refused terms with their repair and 5% Lean 4, in the exact chat format of training. The same seed and corpus
give the same file, whatever the order of the rows.

`llama-imatrix` cuts the text into chunks and stops after `--chunks` of them. A conversation is therefore no longer than one
chunk, so that 200 chunks hold them all, and the buckets are interleaved, so that every prefix has the same mix.

No frozen task may enter. Every row must be a training row: it says `"split": "train"`, or the corpus manifest beside the
file names the file's hash. The whole corpus is then compared with the frozen tasks of this repository and, given the three
pinned checkouts, with the statements of ProofBench and rat-sdk too. One match refuses the corpus, because it is then the
wrong file. The checkouts default to SVMINI_RATTLE_DIR, SVMINI_PROOFBENCH_DIR and SVMINI_RAT_SDK_DIR, the tokenizer to
SVMINI_TOKENIZER_PATH.
Exit code 0 means built, 1 means refused, 2 means that the build could not start.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, NamedTuple

REPO_ROOT = Path(__file__).resolve().parents[1]
for entry in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from hygiene_check import scan_text

from svmini.leakage import BLACKLISTED_PATHS, RATTLEBENCH, ForbiddenIndex, audit_training_records, read_jsonl
from svmini.masking import MaskingError, tokenize_conversation

SEED = 20261224
COUNT = 200
IMATRIX_CTX = 2048  # tokens per chunk, also the longest conversation
SHARES = {"pure_antt": 40, "rattle_proof": 40, "error_fix": 15, "lean": 5}  # percent
# What a bucket is spread over evenly.
STRATA = {"pure_antt": "group", "rattle_proof": "style", "error_fix": "mistake", "lean": "group"}
BENCHMARKS = REPO_ROOT / "benchmarks"
SOURCE_DIRS = {
    "--rattle-dir": "SVMINI_RATTLE_DIR", "--proofbench-dir": "SVMINI_PROOFBENCH_DIR", "--rat-sdk-dir": "SVMINI_RAT_SDK_DIR",
}


class CalibrationError(ValueError):
    """The corpus cannot give a clean calibration text."""


class Example(NamedTuple):
    row: Mapping[str, Any]
    bucket: str
    text: str
    tokens: int


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def bucket_of(row: Mapping[str, Any]) -> str | None:
    """The calibration bucket of a training row. Refusals, tool use and the like are not calibrated on."""
    if row.get("kind") == "lean_proof":
        return "lean"
    return row.get("bucket") if row.get("bucket") in SHARES else None


# ---- what may not enter


def require_train_split(rows: Sequence[Mapping[str, Any]], vouched: bool) -> None:
    """`vouched`: the corpus manifest names the hash of the file, so its rows need not name their split."""
    for number, row in enumerate(rows, 1):
        split = row.get("split")
        if split != "train" and not (split is None and vouched):
            raise CalibrationError(f"row {number} ({row.get('id')}): split is {split!r}, not 'train'")


def repository_index() -> ForbiddenIndex:
    """The frozen tasks that this repository holds. Of ProofBench it holds the names, and the paths of the source files."""
    index = ForbiddenIndex(REPO_ROOT / "no-checkout" / "rattle", REPO_ROOT / "no-checkout" / "rat-sdk")
    index.paths |= BLACKLISTED_PATHS
    for origin, path in (
        ("dev", BENCHMARKS / "dev_150.jsonl"), ("rat-sdk", BENCHMARKS / "rat_sdk_tasks.jsonl"), ("rattlebench", RATTLEBENCH),
    ):
        for record in read_jsonl(path):
            index.add(origin, record["name"], record["signature"], record.get("closed_signature", ""))
    for task in json.loads((BENCHMARKS / "proofbench_strict" / "manifest.json").read_text(encoding="utf-8"))["tasks"]:
        index.add("proofbench", task["law"])
    return index


def _squeeze(text: str) -> str:
    return " ".join(text.split())


def frozen_lean_matches(rows: Sequence[Mapping[str, Any]], tasks: Sequence[Mapping[str, Any]]) -> list[str]:
    """Rows that show a theorem of the frozen Lean set, by its name or by its statement under another name."""
    names, statements = set(), set()
    for task in tasks:
        name, statement = re.match(r"theorem\s+(\S+)\s+(.*)", task["input"]["frozen_declaration"], re.S).groups()
        names.add(name)
        statements.add(_squeeze(statement))
    found = []
    for row in rows:
        text = "\n".join(message.get("content") or "" for message in row["messages"])
        squeezed = _squeeze(text)
        if names & set(re.findall(r"theorem\s+(\S+)", text)) or any(statement in squeezed for statement in statements):
            found.append(f"{row['id']}: frozen Lean theorem")
    return found


def require_no_leak(
    rows: Sequence[Mapping[str, Any]], index: ForbiddenIndex | None, lean_tasks: Sequence[Mapping[str, Any]] = ()
) -> None:
    found = frozen_lean_matches(rows, lean_tasks)
    if index is not None:
        found += [f"{item.record}: {item.reason}: {item.detail}" for item in audit_training_records(rows, index).violations]
    if found:
        shown = "\n  ".join(found[:5])
        raise CalibrationError(f"{len(found)} matches with frozen tasks, so this is not the final training corpus:\n  {shown}")


# ---- the text


def pick(rows: Sequence[Mapping[str, Any]], bucket: str, quota: int, seed: int, tokenizer: Any, max_tokens: int) -> list[Example]:
    """`quota` conversations that fit, taken in turn from every stratum. Only the seed and the ids decide the order."""
    strata: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        strata[str(row.get(STRATA[bucket]) or row.get("kind"))].append(row)

    def fitting(stratum: str):
        for row in sorted(strata[stratum], key=lambda row: sha256(f"{seed}:{row['id']}".encode())):
            tokenized = tokenize_conversation(tokenizer, row["messages"], max_length=max_tokens)
            if tokenized is not None:
                text = tokenizer.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=False)
                yield Example(row, bucket, text, len(tokenized.input_ids))

    queues = [fitting(stratum) for stratum in sorted(strata)]
    chosen: list[Example] = []
    while queues and len(chosen) < quota:
        for queue in list(queues):
            example = next(queue, None)
            if example is None:
                queues.remove(queue)
            elif len(chosen) < quota:
                chosen.append(example)
    if len(chosen) < quota:
        raise CalibrationError(f"{bucket}: only {len(chosen)} of {quota} conversations with at most {max_tokens} tokens")
    return chosen


def build_calibration(
    rows: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    index: ForbiddenIndex | None = None,
    *,
    lean_tasks: Sequence[Mapping[str, Any]] = (),
    vouched: bool = False,
    count: int = COUNT,
    seed: int = SEED,
    max_tokens: int = IMATRIX_CTX,
) -> tuple[str, dict[str, Any]]:
    """The calibration text and what it holds. Raises CalibrationError or MaskingError."""
    if count < 1 or count % 20:
        raise CalibrationError(f"--count must be a multiple of 20 to give the exact shares, got {count}")
    require_train_split(rows, vouched)
    if len({row["id"] for row in rows}) != len(rows):
        raise CalibrationError("two rows have the same id")
    require_no_leak(rows, index, lean_tasks)

    buckets = {
        bucket: pick([row for row in rows if bucket_of(row) == bucket], bucket, count * share // 100, seed, tokenizer, max_tokens)
        for bucket, share in SHARES.items()
    }
    invariants = sum(Path(example.row.get("path", "")).name == "Invariants.antt" for example in buckets["rattle_proof"])
    if not invariants:
        raise CalibrationError("rattle_proof: no loop invariant from an Invariants.antt")
    # The i-th of n examples stands at (i + 1/2) / n of the text, so every prefix has nearly the final mix.
    placed = [((i + 0.5) / len(chosen), example) for chosen in buckets.values() for i, example in enumerate(chosen)]
    examples = [example for _, example in sorted(placed, key=lambda item: item[0])]
    text = "".join(example.text for example in examples)
    if found := [str(violation) for violation in scan_text("imatrix_calib.txt", text)]:
        raise CalibrationError(f"{len(found)} hygiene violations, the first: {found[0]}")

    lengths = sorted(example.tokens for example in examples)
    facts = {
        "examples": len(examples),
        "sha256": sha256(text.encode()),
        "bytes": len(text.encode()),
        "seed": seed,
        "buckets": {
            bucket: {
                "count": len(chosen), "percent": round(100 * len(chosen) / count, 2),
                "tokens": sum(example.tokens for example in chosen),
                "strata": dict(sorted(Counter(str(e.row.get(STRATA[bucket]) or e.row.get("kind")) for e in chosen).items())),
            }
            for bucket, chosen in buckets.items()
        },
        "loop_invariants": invariants,
        "tokens": {
            "total": sum(lengths), "min": lengths[0], "p50": lengths[len(lengths) // 2], "max": lengths[-1], "limit": max_tokens,
        },
        "imatrix_chunks": {"context": IMATRIX_CTX, "full_chunks": sum(lengths) // IMATRIX_CTX},
        "ids": [example.row["id"] for example in examples],
    }
    return text, facts


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the calibration text for llama-imatrix.")
    parser.add_argument("--train-file", type=Path, required=True, help="the final training corpus")
    parser.add_argument("--train-manifest", type=Path, help="its manifest (default: s1_manifest.json beside it)")
    tokenizer_path = os.environ.get("SVMINI_TOKENIZER_PATH")
    parser.add_argument("--tokenizer-path", type=Path, default=tokenizer_path, required=not tokenizer_path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=COUNT)
    parser.add_argument("--max-tokens", type=int, default=IMATRIX_CTX, help="longest conversation")
    parser.add_argument("--seed", type=int, default=SEED)
    for flag, variable in SOURCE_DIRS.items():
        parser.add_argument(flag, type=Path, default=os.environ.get(variable), help=f"default: ${variable}")
    args = parser.parse_args(argv)
    try:
        if args.out_dir.resolve().is_relative_to(REPO_ROOT):
            raise ValueError("--out-dir is inside the repository; the calibration text is not committed")
        data = args.train_file.read_bytes()
        manifest_path = args.train_manifest or args.train_file.with_name("s1_manifest.json")
        named = json.loads(manifest_path.read_text(encoding="utf-8"))["train_sha256"] if manifest_path.is_file() else None
        rows = [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]
        checkouts = [args.rattle_dir, args.proofbench_dir, args.rat_sdk_dir]
        if any(checkouts) and not all(checkouts):
            raise ValueError(f"give all of {', '.join(SOURCE_DIRS)}, or none")
        if all(checkouts):
            index = ForbiddenIndex.build(*checkouts, read_jsonl(BENCHMARKS / "dev_150.jsonl"), read_jsonl(RATTLEBENCH))
        else:
            index = repository_index()
            print("note: without the three checkouts, ProofBench is only excluded by names and source files", file=sys.stderr)
        lean_tasks = read_jsonl(BENCHMARKS / "lean_50.jsonl")
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, local_files_only=True)
    except (ImportError, OSError, ValueError, KeyError) as error:
        print(f"build_imatrix_calib: cannot start: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    try:
        text, facts = build_calibration(
            rows, tokenizer, index, lean_tasks=lean_tasks, vouched=named == sha256(data),
            count=args.count, seed=args.seed, max_tokens=args.max_tokens,
        )
    except (CalibrationError, MaskingError) as error:
        print(f"build_imatrix_calib: refused: {error}", file=sys.stderr)
        return 1

    manifest = {
        "schema": "svmini.imatrix_calib.v1", "file": "imatrix_calib.txt", **facts,
        "source": {"file": args.train_file.name, "rows": len(rows), "sha256": sha256(data)},
        "leakage_audit": {
            "scope": "repository and checkouts" if all(checkouts) else "repository", "rows": len(rows), "violations": 0,
            "names": len(index.names), "statements": len(index.canonical), "lean_tasks": len(lean_tasks),
        },
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "imatrix_calib.txt").write_bytes(text.encode())
    (args.out_dir / "imatrix_calib_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    shown = ("examples", "sha256", "buckets", "loop_invariants", "tokens", "imatrix_chunks", "leakage_audit")
    print(json.dumps({key: manifest[key] for key in shown}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
