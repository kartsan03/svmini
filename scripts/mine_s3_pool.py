"""Mine the self-play pool of S3: hard proof holes of the pinned Rattle commit that are near no frozen task.

    python3 scripts/mine_s3_pool.py --rattle-dir RATTLE --proofbench-dir PROOFBENCH --rat-sdk-dir RAT_SDK \
        --exclude-train train_s1.jsonl --out-dir OUT

The holes come from files that rest on no axiom and that AnTT checks alone. Out goes whatever `ForbiddenIndex` knows from
ProofBench-100, rat-sdk, `dev_150` or RattleBench-1000, by real path, name, statement up to renaming, or 6-token n-grams, and
every hole whose own prompt shows its proof. `--exclude-train` also leaves out the statements that S1 was trained on. The rest
is drawn by topic, those near ProofBench's lists and rat-sdk's curve first, and by the length of the proof, long ones first.

Writes `s3_pool.jsonl` (the hole schema of the benchmarks, plus `mode`, `topic` and `difficulty`; a proof is named by its
hash only) and `s3_pool_manifest.json`. The same sources and seed give the same bytes. AnTT runs only with `--check`: then a
hole must also accept the proof of the checkout, and an interactive record brings its goal. Without it the round asks for the
goals. Exit code 0 means written, 1 refused, 2 that the miner could not start.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Container, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
import json
from pathlib import Path
import re
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for entry in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from build_s1_corpus import breaks_hygiene, path_argument
from check_leakage import add_source_arguments
from freeze_benchmarks import record_of, require_commit
from freeze_rattlebench_1000 import candidate_sources, words

from svmini.antt_checker import AnttChecker
from svmini.benchmarks import clause_hole, hole_task
from svmini.constants import RATTLE_COMMIT
from svmini.corpus import SEED, TRAINING_NAMED_IMPLICITS, SourceFile, Task, mixed, ordered, pick, tasks_of
from svmini.eval_engine import read_jsonl, write_atomically
from svmini.extractor import tokenize
from svmini.leakage import ForbiddenIndex, alpha_canonicalize_antt_signature, audit_training_records, named_declarations
from svmini.proofbench import sha256
from svmini.self_train import Json, checker_goal, frozen_index, problem_messages, refusal

SUITE = "s3_pool"
PROGRAM_LOGIC = ("port/seplogic", "third_party/iris-lean")
# What a statement is about: the first line that matches counts. The weight is the topic's share of the pool. Rattle's own
# files and the separation logics count as `invariant` whatever their statements say: they are proofs about programs.
_EDGE = r"\s(){}⦃⦄.,;"
TOPICS = {
    "list": (5, r"List|Vec|Array|\+\+|∷|\[\]|(?:length|map|foldr|foldl|reverse|filter|append|take|drop|zip|lookup)\S*"),
    "division": (4, r"div\S*|mod\S*|\S*(?:-div|-mod|quot|gcd)\S*|rem|/|%|∣"),
    "fin": (2, r"Fin\S*|fin-\S+"),
    "int": (3, r"Int|ℤ|int-\S+|pos|negsuc"),
    "nat": (3, r"Nat|ℕ|suc|nat-\S+"),
    "order": (2, r"≤|<|≥|>|≤\S+|<\S+|min|max|Order\S*"),
    "algebra": (3, r"\S*(?:Group|Ring|Monoid|Field|Lattice|Semigroup)\S*|\+|\*|·|\S*(?:-comm|-assoc|-distrib)\S*"),
    "invariant": (4, r"\S*(?:[Ii]nvariant|preserv)\S*"),
    "other": (1, r""),
}
DIFFICULTY = {"very_hard": (3, 60), "hard": (4, 25), "medium": (2, 10)}  # weight, and tokens that the proof has at least
INTERACTIVE_PERCENT = 45  # as many as in S1; the others are asked without the checker's goal
PER_FILE = 12
MAX_IMPORTS = 1_000_000  # characters that a check may load: each problem is checked up to 20 times in a round
TIMEOUT = 60


class MineError(RuntimeError):
    """The pool must not be written."""


def topic_of(name: str, signature: str, group: str = "") -> str:
    if group in PROGRAM_LOGIC or group.startswith("rattle/"):
        return "invariant"
    tokens = {part for token in tokenize(f"{name} {signature}") for part in (token.text, *re.split(rf"[{_EDGE}]", token.text)) if part}
    return next(topic for topic, (_, pattern) in TOPICS.items() if topic == "other" or any(re.fullmatch(pattern, t) for t in tokens))


def difficulty_of(answer: str) -> str | None:
    """By the length of the known proof, or None if it is too short to be worth sixteen tries."""
    length = len(tokenize(answer))
    return next((name for name, (_, least) in DIFFICULTY.items() if length >= least), None)


def frozen_clauses(source: SourceFile, index: ForbiddenIndex) -> list[list[int]]:
    """The clauses of a file that prove a frozen task or a namesake of one. A prompt shows only their signatures."""
    file, spans = source.file, []
    for item in named_declarations(file):
        if item.clauses and index.declaration_reasons(item.name, file.signature(item), file.closed_signature(item)):
            hole = clause_hole(file, item)
            first, end = file.offsets[item.clauses[0][0]], hole.end if hole else file.offsets[item.clauses[-1][1]] - 1
            spans.append([first, end])
    return sorted(spans)


def pool_record(task: Task, topic: str, difficulty: str, frozen: Sequence[list[int]], seed: int) -> Json:
    source = task.source
    line = source.text.count("\n", 0, task.hole.start) + 1
    row = record_of(
        source.file, task.item, task.hole, task_id=f"{SUITE}/{source.path}#{task.item.name}@{line}", suite=SUITE, repo="rattle",
        commit=RATTLE_COMMIT, path=source.path,
    )
    del row["reference"]
    return row | {
        "masked": [span for span in frozen if span[1] <= task.hole.start], "reference_sha256": sha256(task.answer),
        "track": "antt" if task.pure else "rattle", "group": source.group, "term_rule": "proofbench" if task.pure else "block",
        "check": {"tool": "antt", **source.project.to_json(), "timeout_s": TIMEOUT},
        "mode": "interactive" if pick(seed, f"mode:{row['id']}", 100) < INTERACTIVE_PERCENT else "strict",
        "topic": topic, "difficulty": difficulty, "import_chars": source.cost,
    }


def holes(
    sources: Iterable[tuple[str, SourceFile, bool]], seed: int, max_imports: int, dropped: Counter[str]
) -> list[tuple[Task, str, str]]:
    """Every usable hole with its topic and difficulty, in the seed's order."""
    found = []
    for _, source, pure in sources:
        if source.cost > max_imports:
            dropped["file: too many imports"] += 1
            continue
        for task in tasks_of(source, pure, seed, max_implicits=TRAINING_NAMED_IMPLICITS):
            if not task.standalone:
                continue
            if (difficulty := difficulty_of(task.answer)) is None:
                dropped["too short"] += 1
                continue
            found.append((task, topic_of(task.item.name, task.signature, source.group), difficulty))
    return sorted(found, key=lambda row: ordered(seed, f"{SUITE}:{row[0].key}"))


def draw(rows: Iterable[tuple[Task, str, str]]) -> Iterator[tuple[Task, str, str]]:
    """By topic, and within a topic by difficulty, each in the proportion of its weight."""
    groups: dict[str, dict[str, list[tuple[Task, str, str]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[row[1]][row[2]].append(row)
    weights = {name: weight for name, (weight, _) in DIFFICULTY.items()}
    return mixed({topic: mixed(bands, weights) for topic, bands in groups.items()}, {name: weight for name, (weight, _) in TOPICS.items()})


def fair_records(
    rows: Iterable[tuple[Task, str, str]], index: ForbiddenIndex, root: Path, seed: int, known: Container[str], per_file: int,
    dropped: Counter[str],
) -> Iterator[tuple[Json, str]]:
    """Records with their proofs, each statement and each proof once, and none whose prompt gives the proof away."""
    files: Counter[str] = Counter()
    taken: set[str] = set()
    frozen: dict[str, list[list[int]]] = {}
    for task, topic, difficulty in rows:
        answer = words(task.answer)
        if task.statement in known:
            dropped["in the training file"] += 1
        elif files[task.source.path] >= per_file:
            dropped["enough from this file"] += 1
        elif task.statement in taken or answer in taken:
            dropped["same statement or proof"] += 1
        else:
            if task.source.path not in frozen:
                frozen[task.source.path] = frozen_clauses(task.source, index)
            record = pool_record(task, topic, difficulty, frozen[task.source.path], seed)
            prompt = words(problem_messages(record, root)[-1]["content"])
            if reason := refusal(record, task.source.text, index):
                dropped[f"gate: {reason}"] += 1
            elif answer in prompt:
                dropped["the prompt shows the proof"] += 1
            elif breaks_hygiene(json.dumps(record, ensure_ascii=False) + prompt):
                dropped["hygiene"] += 1
            else:
                files[task.source.path] += 1
                taken |= {task.statement, answer}
                yield record, task.answer


def checked_records(
    pairs: Iterable[tuple[Json, str]], checker: AnttChecker, root: Path, workers: int, dropped: Counter[str]
) -> Iterator[Json]:
    """Only holes that accept the known proof, with the goals of the interactive ones."""

    def look(pair: tuple[Json, str]) -> tuple[str, Json]:
        record, answer = pair
        status = checker.grade_term(hole_task(record, root), answer).status.value
        goal = checker_goal(checker, record, root) if record["mode"] == "interactive" else ""
        return status, record | ({"goal": goal} if goal else {"mode": "strict"})

    pairs = iter(pairs)
    with ThreadPoolExecutor(workers) as threads:
        while chunk := list(islice(pairs, 4 * workers)):
            for status, record in threads.map(look, chunk):
                if status == "accepted":
                    yield record
                else:
                    dropped[f"known proof: {status}"] += 1


def trained_statements(path: Path | None) -> set[str]:
    rows = read_jsonl(path) if path else []
    return {alpha_canonicalize_antt_signature(row["closed_signature"]) for row in rows if row.get("closed_signature")}


def audit(records: Sequence[Json], index: ForbiddenIndex, root: Path) -> int:
    """Check the records and their longest prompts once more. Raises on a leak or on a proof in a record."""
    if any(key in record for record in records for key in ("reference", "answer")):
        raise MineError("a record holds its proof")
    prompts = [{"id": record["id"], "messages": problem_messages(record, root)} for record in records]
    for report in (audit_training_records(records, index), audit_training_records(prompts, index)):
        if not report.passed:
            raise MineError(f"{len(report.violations)} leaks, the first: {report.violations[0]}")
    return len(records)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mine the self-play pool of S3.")
    add_source_arguments(parser)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--size", type=int, default=400, help="problems at most")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--exclude-train", type=Path, help="JSONL of S1: a statement that stands there is no problem")
    parser.add_argument("--per-file", type=int, default=PER_FILE)
    parser.add_argument("--max-imports", type=int, default=MAX_IMPORTS, help="characters that one check may load")
    parser.add_argument("--check", action="store_true", help="check every known proof with AnTT, and take down the goals")
    parser.add_argument("--antt-bin", **path_argument("SVMINI_ANTT_BIN") | {"required": False})
    parser.add_argument("--workers", type=int, default=2, help="checks at a time")
    args = parser.parse_args(argv)
    if min(args.size, args.per_file, args.workers) < 1:
        parser.error("--size, --per-file and --workers must be at least 1")
    if args.check and args.antt_bin is None:
        parser.error("--check needs --antt-bin or SVMINI_ANTT_BIN")
    try:
        if args.out_dir.resolve().is_relative_to(REPO_ROOT):
            raise ValueError("--out-dir is inside the repository; the pool is not committed")
        root = args.rattle_dir.resolve()
        require_commit(root, RATTLE_COMMIT)
        index = frozen_index(root, args.proofbench_dir, args.rat_sdk_dir)
        known = trained_statements(args.exclude_train)
    except (OSError, ValueError, KeyError) as error:
        print(f"mine_s3_pool: cannot start: {type(error).__name__}: {error}", file=sys.stderr)
        return 2

    dropped: Counter[str] = Counter()
    rows = holes(candidate_sources(root, index), args.seed, args.max_imports, dropped)
    pairs = fair_records(draw(rows), index, root, args.seed, known, args.per_file, dropped)
    if args.check:
        stream = checked_records(pairs, AnttChecker(args.antt_bin, root), root, args.workers, dropped)
    else:
        stream = (record for record, _ in pairs)
    records = list(islice(stream, args.size))
    try:
        if not records:
            raise MineError(f"no problem is left: {dict(dropped)}")
        audited = audit(records, index, root)
    except MineError as error:
        print(f"mine_s3_pool: refused: {error}", file=sys.stderr)
        return 1

    text = "".join(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in records)
    kinds = ("topic", "difficulty", "mode", "track", "group")
    counts = {key: dict(sorted(Counter(record[key] for record in records).items())) for key in kinds}
    manifest: dict[str, Any] = {
        "schema": "svmini.s3_pool_manifest.v1", "seed": args.seed, "pool_file": "s3_pool.jsonl", "pool_sha256": sha256(text.encode()),
        "problems": len(records), "asked_for": args.size, "usable_holes": len(rows), **counts,
        "with_goal": sum("goal" in record for record in records), "known_proofs_checked": args.check,
        "options": {"per_file": args.per_file, "max_imports": args.max_imports, "timeout_s": TIMEOUT},
        "sources": {
            "rattle_commit": RATTLE_COMMIT,
            "train_file_sha256": sha256(args.exclude_train.read_bytes()) if args.exclude_train else None,
        },
        # What was looked at before the pool was full. A hole behind that point is in no line here.
        "dropped": dict(sorted(dropped.items())),
        "leakage_audit": {
            "records": audited, "prompts": audited, "names": len(index.names), "statements": len(index.canonical), "violations": 0,
        },
    }
    write_atomically(args.out_dir / "s3_pool.jsonl", text)
    write_atomically(args.out_dir / "s3_pool_manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    shown = ("problems", "pool_sha256", *kinds, "with_goal", "dropped")
    print(json.dumps({key: manifest[key] for key in shown}, indent=2, ensure_ascii=False))
    if len(records) < args.size:
        print(f"note: only {len(records)} of {args.size} problems were found", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
