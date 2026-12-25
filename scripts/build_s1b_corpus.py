"""Build the S1b corpus: the training conversations of the first version, for one run with the fixed label mask.

    python3 scripts/build_s1b_corpus.py --v1-conversations V1.jsonl --tokenizer-path TOKENIZER --out-dir OUT

Writes `train_s1b.jsonl`, ready for `scripts/train.py --config configs/s1b_v1_mask_fix.json`, and `s1b_manifest.json`. The
paths default to SVMINI_V1_CONVERSATIONS_PATH and SVMINI_TOKENIZER_PATH. The same input gives the same files, byte for byte.

The run compares two label masks on the same data, so every conversation stays, in its order. Only names change: the
project has its present name, and a remark about tools in the prompts is gone. The manifest counts the answers that this
touched, and says how often the mask of the first version is wrong (`tests/legacy_v1_mask.py`).

Nothing is written unless every row may be used for training, no conversation is too long, every mask is right in both
thinking modes, and the scan for names, secrets and private paths finds nothing. Exit code 0 means built, 1 means refused,
2 means that the build could not start.
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import json
import multiprocessing
from pathlib import Path
import re
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for entry in (REPO_ROOT, REPO_ROOT / "scripts", REPO_ROOT / "tests"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from build_s1_corpus import dump, path_argument, percentiles, violations_of
from legacy_v1_mask import legacy_v1_tokenize_conversation

from svmini.constants import DEFAULT_MAX_LENGTH
from svmini.corpus import LEGACY_NAME, BuildError, Record, plain_text, sanitize_legacy, supervised_answers
from svmini.leakage import read_jsonl
from svmini.masking import (
    MaskingError, expected_assistant_turns, resolve_thinking_mode, supervised_spans, tokenize_conversation, verify_conversation_mask,
)
from svmini.proofbench import sha256

MODES = ("none", "auto")
TRAIN_FILE = "train_s1b.jsonl"
MANIFEST_FILE = "s1b_manifest.json"
MAX_WORKERS = 2
_LEGACY = re.compile(LEGACY_NAME, re.I)
_TOOL_REMARK = re.compile(r"(structured request) without \w+\.")  # in the `rationale` of a proposal


# ---- the text


def clean_record(row: Mapping[str, Any]) -> tuple[Record, Counter[str]]:
    """One row under the project's name, and what had to change in its messages."""
    before = json.dumps(row["messages"], ensure_ascii=False)
    after, remarks = _TOOL_REMARK.subn(r"\1.", json.dumps(sanitize_legacy(row["messages"]), ensure_ascii=False))
    record = {
        "id": f"s1b/{sanitize_legacy(row['id'])}", "family": row["family"], "split": row["split"], "verified": row["verified"],
        "verification_source": sanitize_legacy(row["verifier"]), "messages": json.loads(after),
        # Without the free text on provenance. The license still tells answers from another source apart.
        "rights": {key: row["rights"][key] for key in ("license", "redistribution_allowed", "training_allowed")},
    }
    answers = zip(supervised_answers(row), supervised_answers(record), strict=True)
    return record, Counter(
        legacy_names_rewritten=len(_LEGACY.findall(before)), tool_remarks_removed=remarks,
        conversations_changed=before != after, answers_changed=sum(old != new for old, new in answers),
    )


def refuse_unusable(rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise BuildError("no conversations")
    for row in rows:
        if row["split"] != "train" or row["verified"] is not True or row["rights"]["training_allowed"] is not True:
            raise BuildError(f"{row['id']} is held out, not verified, or not licensed for training")
    if len({row["id"] for row in rows}) != len(rows):
        raise BuildError("two rows have the same id")


# ---- the masks


@dataclass(frozen=True)
class MaskCheck:
    turns: int
    tokens: int  # 0 if the conversation is too long
    verified_turns: dict[str, int]  # by thinking mode
    errors: tuple[str, ...]
    reasoning: bool
    legacy_passed: bool
    legacy_shifted_turns: int


@lru_cache(maxsize=1)
def load_tokenizer(path: Path) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path, local_files_only=True)


def check_masks(tokenizer_path: Path, messages: list[dict[str, Any]]) -> MaskCheck:
    tokenizer = load_tokenizer(tokenizer_path)
    turns = expected_assistant_turns(messages, "none")
    tokens, verified, errors = 0, {}, []
    for mode in MODES:
        verified[mode] = 0
        try:
            done = tokenize_conversation(tokenizer, messages, thinking_mode=mode, verify=False)
            if done is None:
                break
            result = verify_conversation_mask(tokenizer, messages, done.input_ids, done.labels, thinking_mode=mode)
        except MaskingError as error:
            errors.append(f"{mode}: {error}")
            continue
        tokens, verified[mode] = len(done.input_ids), result.verified_turns
        errors += [f"{mode}: {error}" for error in result.errors]

    passed, shifted = False, len(turns)
    if legacy := legacy_v1_tokenize_conversation(tokenizer, messages, DEFAULT_MAX_LENGTH):
        ids, labels = legacy
        passed = verify_conversation_mask(tokenizer, messages, ids, labels).passed
        # At its best the old mask also labels the newline after the answer. That fails the check, but it is no shift.
        labelled = [tokenizer.decode(ids[start:end]) for start, end in supervised_spans(labels)]
        shifted -= sum(text == f"{turn.target}\n" for text, turn in zip(labelled, turns))
    reasoning = resolve_thinking_mode(messages, "auto") == "think"
    return MaskCheck(len(turns), tokens, verified, tuple(errors), reasoning, passed, shifted)


def check_all_masks(tokenizer_path: Path, records: Sequence[Record], workers: int) -> list[MaskCheck]:
    conversations = [record["messages"] for record in records]
    paths = [tokenizer_path] * len(records)
    if workers == 1:
        return list(map(check_masks, paths, conversations))
    # Fresh processes, because the tokenizer library does not support forking after use.
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(pool.map(check_masks, paths, conversations, chunksize=20))


# ---- the build


def build(rows: Sequence[Mapping[str, Any]], tokenizer_path: Path, workers: int = 1) -> tuple[str, dict[str, Any]]:
    """The text of the training file and the facts about it. Raises BuildError if any check fails."""
    refuse_unusable(rows)
    cleaned = [clean_record(row) for row in rows]
    records = [record for record, _ in cleaned]
    changes = sum((change for _, change in cleaned), Counter())
    text = dump(records)
    found = [*violations_of(TRAIN_FILE, text)]
    for number, record in enumerate(records, 1):
        found += violations_of(f"{TRAIN_FILE} record {number}", plain_text(record))
    if found:
        raise BuildError(f"{len(found)} hygiene violations, the first: {found[0]}")

    checks = check_all_masks(tokenizer_path, records, workers)
    failed = [f"{record['id']}: {check.errors[0]}" for record, check in zip(records, checks) if check.errors]
    if failed:
        raise BuildError(f"the label mask failed on {len(failed)} conversations, the first: {failed[0]}")
    overlong = [record["id"] for record, check in zip(records, checks) if not check.tokens]
    if overlong:
        raise BuildError(f"{len(overlong)} conversations are over {DEFAULT_MAX_LENGTH} tokens, the first: {overlong[0]}")
    turns = sum(check.turns for check in checks)
    if any(sum(check.verified_turns[mode] for check in checks) != turns for mode in MODES):
        raise BuildError("not every answer has a verified mask")

    return text, {
        "records": len(records),
        "families": dict(sorted(Counter(record["family"] for record in records).items())),
        "licenses": dict(sorted(Counter(record["rights"]["license"] for record in records).items())),
        "changes": {
            key: changes[key]
            for key in ("legacy_names_rewritten", "tool_remarks_removed", "conversations_changed", "answers_changed")
        },
        "dropped": {"overlong": 0},
        "tokens": percentiles([check.tokens for check in checks]) | {"max_length": DEFAULT_MAX_LENGTH},
        "conversations_with_reasoning": sum(check.reasoning for check in checks),
        "mask_audit": {
            mode: {"conversations_passed": len(checks), "assistant_turns": turns, "verified_turns": turns, "percent": 100.0}
            for mode in MODES
        },
        "legacy_v1_mask": {
            "conversations_failed": sum(not check.legacy_passed for check in checks),
            "conversations_with_shifted_turns": sum(check.legacy_shifted_turns > 0 for check in checks),
            "shifted_turns": sum(check.legacy_shifted_turns for check in checks),
            "assistant_turns": turns,
        },
        "hygiene_scan": {"violations": 0},
    }


def parse_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the S1b training corpus.")
    parser.add_argument("--v1-conversations", **path_argument("SVMINI_V1_CONVERSATIONS_PATH"))
    parser.add_argument("--tokenizer-path", **path_argument("SVMINI_TOKENIZER_PATH"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, MAX_WORKERS + 1), default=MAX_WORKERS)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_arguments(argv)
    try:
        if args.out_dir.resolve().is_relative_to(REPO_ROOT):
            raise ValueError("--out-dir is inside the repository; the corpus is not committed")
        rows = read_jsonl(args.v1_conversations)
        sources = {
            "v1_conversations_sha256": sha256(args.v1_conversations.read_bytes()),
            "tokenizer_sha256": sha256((args.tokenizer_path / "tokenizer.json").read_bytes()),
        }
        load_tokenizer(args.tokenizer_path)
    except (ImportError, OSError, ValueError) as error:
        print(f"build_s1b_corpus: cannot start: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    try:
        text, facts = build(rows, args.tokenizer_path, args.workers)
        manifest = {
            "schema": "svmini.s1b_manifest.v1", "train_file": TRAIN_FILE, "train_sha256": sha256(text.encode()),
            "sources": sources, **facts,
        }
        manifest_text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
        if found := [*violations_of(MANIFEST_FILE, manifest_text)]:
            raise BuildError(f"{len(found)} hygiene violations, the first: {found[0]}")
    except (BuildError, KeyError) as error:
        print(f"build_s1b_corpus: refused: {type(error).__name__}: {error}", file=sys.stderr)
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, content in ((TRAIN_FILE, text), (MANIFEST_FILE, manifest_text)):
        part = args.out_dir / f"{name}.part"
        part.write_text(content, encoding="utf-8")
        part.replace(args.out_dir / name)
    old, total = facts["legacy_v1_mask"], facts["records"]
    print(
        f"v1 mask: {old['conversations_failed']}/{total} conversations fail; {old['shifted_turns']}/{old['assistant_turns']} turns "
        f"in {old['conversations_with_shifted_turns']} conversations are shifted, the rest only add a trailing newline"
    )
    for mode, audit in facts["mask_audit"].items():
        print(
            f"v2 mask, thinking_mode={mode}: {audit['conversations_passed']}/{total} conversations "
            f"and {audit['verified_turns']}/{audit['assistant_turns']} turns pass"
        )
    print(json.dumps({key: facts[key] for key in ("changes", "dropped", "tokens", "hygiene_scan")}))
    print(f"wrote {total} records, sha256 {manifest['train_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
