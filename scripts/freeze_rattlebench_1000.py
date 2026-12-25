"""Freeze RattleBench-1000: held-out proof holes of the pinned Rattle commit, each one graded by AnTT.

    python3 scripts/freeze_rattlebench_1000.py --rattle-dir RATTLE --proofbench-dir PROOFBENCH --rat-sdk-dir RAT_SDK \
        --antt-bin ANTT --tokenizer-path TOKENIZER --checkpoint CHECKS.jsonl

A hole is taken only if its file rests on no axiom and holds no ProofBench, rat-sdk or dev task, its name and statement are
those of no such task and near no other task here, its proof is neither short nor one bare tactic, and no prompt shows it.
AnTT must then accept the proof of the checkout and refuse `refl` and a bare `grind` in its place, always with `--no-cache`
and through the frozen record itself. The second control ruled out one hole in nine. It says less about the tasks, about
half, whose project lacks the native extension that `grind` needs: there it cannot run at all.

Writes `rattlebench_1000.jsonl`, and adds it to `manifest.json` and `FROZEN_BENCHMARKS.sha256`. No other frozen file is
touched. The records name a proof by its hash and its place, and do not quote it. The same sources give the same bytes:
what AnTT refuses is replaced by the next hole of the seed's order, and a run without a verdict is an error.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Callable, Container, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cached_property
import json
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for entry in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from build_s1_corpus import breaks_hygiene, path_argument, percentiles
from check_leakage import DEV_SET, add_source_arguments
from freeze_benchmarks import SEED, as_json, as_jsonl, record_of, require_commit, with_rattlebench

from svmini.antt_checker import AnttChecker, Status
from svmini.benchmarks import hole_task, masked_above
from svmini.constants import DEFAULT_MAX_LENGTH, RATTLE_COMMIT
from svmini.corpus import RecordingChecker, SourceFile, Task, antt_sources, mathlib_sources, rattle_paths, rattle_source, tasks_of
from svmini.extractor import ANSWER_RULES, BLOCK_RULES, build_strict_messages, extract_context
from svmini.leakage import RATTLEBENCH, ForbiddenIndex, audit_training_records, read_jsonl
from svmini.library import Libraries
from svmini.proofbench import sha256

SUITE = "rattlebench_1000"
# Domain -> holes. The scarce domains choose first, since a name or a statement is taken once.
QUOTAS = {
    "third_party/iris-lean": 3, "rattle/examples": 5, "third_party/other": 10, "rattle/library": 16, "mathlib": 18,
    "third_party/redtt": 26, "lib/std": 44, "port/collections": 60, "third_party/cubical": 66, "third_party/lean4": 68,
    "lib/solver": 100, "port/seplogic": 114, "lib/reals": 140, "lib/native": 150, "port/cubical": 180,
}
# Where a file really stands -> its domain. The first match counts.
DOMAINS = (
    ("antt/mathlib/", "mathlib"),
    ("antt/port/seplogic/", "port/seplogic"),
    ("antt/third_party/mathlib/port/", "port/collections"),
    ("antt/third_party/cubical/src/", "port/cubical"),
    ("antt/third_party/cubical/", "third_party/cubical"),
    ("antt/third_party/iris-lean/", "third_party/iris-lean"),
    ("antt/third_party/lean4/", "third_party/lean4"),
    ("antt/third_party/redtt/", "third_party/redtt"),
    ("antt/third_party/", "third_party/other"),
    ("antt/lib/native", "lib/native"),
    ("antt/lib/reals/", "lib/reals"),
    ("antt/lib/solver/", "lib/solver"),
    ("antt/lib/src/", "lib/std"),
)
RATTLE_FOLDERS = {"library": "rattle/library", "examples": "rattle/examples", "tests/programs": "rattle/tests"}
# The only parts of the big mathlib port that hold proofs and reach neither `lem` nor `ac`.
MATHLIB_PARTS = ("SolverAdapter", "Link/Facts.antt")
MAX_IMPORTS = 1_600_000  # characters that a check may load, so that one takes seconds on a small machine
PER_FILE = 16
MAX_PROMPT_TOKENS = 4608  # of the 6144: what is left holds an answer, the checker's log and a second answer
TIMEOUT = 120
CONTROLS = ("grind", "refl")  # `grind` first: it rules out the most
CountTokens = Callable[[list[dict[str, str]]], int]
NO_VERDICT = {Status.TIMEOUT, Status.CRASHED, Status.BAD_CALL}


def domain_of(path: str) -> str | None:
    return next((domain for prefix, domain in DOMAINS if path.startswith(prefix)), None)


def words(text: str) -> str:
    return " ".join(text.split())


@dataclass
class Candidate:
    """A hole, and what its strict prompt shows once the proofs of the other tasks in its file are masked."""

    task: Task
    domain: str
    prompt_tokens: int = 0
    prompt_of: tuple[Any, ...] | None = None  # the masks that `prompt_tokens` and `shown` belong to
    shown: str = ""

    @cached_property
    def clauses(self) -> tuple[int, int]:
        """All clauses of the declaration, from the first one's line to the end of the hole."""
        return self.task.source.file.offsets[self.task.item.clauses[0][0]], self.task.hole.end

    def masks(self, siblings: Sequence[Candidate]) -> list[list[int]]:
        """The proofs of `siblings`, all in one file, that stand above this hole."""
        return sorted(list(row.clauses) for row in siblings if row.clauses[1] <= self.clauses[0])

    def look(self, siblings: Sequence[Candidate], count_tokens: CountTokens) -> str | None:
        """Why the prompt is not fair beside these siblings, or None."""
        masks = self.masks(siblings)
        if self.prompt_of != (key := tuple(map(tuple, masks))):
            context = extract_context(masked_above(self.task.source.text, self.task.hole.start, masks))
            messages = build_strict_messages(context, ANSWER_RULES if self.task.pure else BLOCK_RULES)
            self.prompt_tokens, self.shown, self.prompt_of = count_tokens(messages), words(messages[-1]["content"]), key
        if any(words(row.task.answer) in self.shown for row in (self, *siblings)):
            return "the prompt shows a proof"
        return "the prompt is too long" if self.prompt_tokens > MAX_PROMPT_TOKENS else None

    def record(self, siblings: Sequence[Candidate]) -> dict[str, Any]:
        task = self.task
        line = task.source.text.count("\n", 0, task.hole.start) + 1
        row = record_of(
            task.source.file, task.item, task.hole, task_id=f"rattlebench/{task.source.path}#{task.item.name}@{line}",
            suite=SUITE, repo="rattle", commit=RATTLE_COMMIT, path=task.source.path,
        )
        del row["reference"]
        return row | {
            "masked": self.masks(siblings),
            "reference_sha256": sha256(task.answer), "track": "antt" if task.pure else "rattle", "group": self.domain,
            "term_rule": "proofbench" if task.pure else "block",
            "check": {"tool": "antt", **task.source.project.to_json(), "timeout_s": TIMEOUT},
        }


def candidate_sources(root: Path, index: ForbiddenIndex) -> Iterator[tuple[str, SourceFile, bool]]:
    """Files that rest on no axiom and that AnTT checks alone: (domain, file, whether it is an AnTT library's).

    The files of ProofBench and rat-sdk are not among them.
    """
    libraries = Libraries(root)
    for source in antt_sources(libraries, index, domain_of):
        if source.cost <= MAX_IMPORTS:
            yield source.group, source, True
    for source in mathlib_sources(libraries, index, MATHLIB_PARTS):
        module = source.path.removeprefix("antt/mathlib/")
        if source.cost <= MAX_IMPORTS and not libraries.reaches_an_axiom("antt/mathlib", module):
            yield "mathlib", source, True
    for folder, domain in RATTLE_FOLDERS.items():
        for path in rattle_paths(root, folder, SEED):
            source = rattle_source(root, path, domain, index) if path.name != "Invariants.antt" else None
            if source is None or source.project is None:
                continue
            axiom, cost = libraries.outside(source.text, source.project, MAX_IMPORTS)
            if not axiom and cost <= MAX_IMPORTS:
                yield domain, source, False


def candidates(root: Path, index: ForbiddenIndex, dev: Sequence[dict[str, Any]]) -> dict[str, list[Candidate]]:
    """All holes by domain, in the seed's order, from files that no task of `dev` stands in.

    The rules for a hole are those of the training corpus.
    """
    dev_files = {row["file_sha256"] for row in dev}  # by content, so that a link or a copy counts as well
    pool: dict[str, list[Candidate]] = defaultdict(list)
    for domain, source, pure in candidate_sources(root, index):
        if sha256((root / source.path).read_bytes()) in dev_files:
            continue
        pool[domain] += [Candidate(task, domain) for task in tasks_of(source, pure, SEED) if task.standalone]
    for rows in pool.values():
        rows.sort(key=lambda row: sha256(f"{SEED}:{SUITE}:{row.task.key}"))
    return pool


def choose(
    pool: dict[str, list[Candidate]], index: ForbiddenIndex, refused: Container[str], quotas: dict[str, int]
) -> list[Candidate]:
    """The first holes of each domain that are unlike all others, with few from one file."""
    taken = ForbiddenIndex(index.rattle_dir, index.rat_sdk_dir)
    files: Counter[str] = Counter()
    answers: set[str] = set()
    chosen: list[Candidate] = []
    for domain, quota in quotas.items():
        have = 0
        for row in pool.get(domain, ()):
            if have == quota:
                break
            task, answer = row.task, words(row.task.answer)
            if task.key in refused or files[task.source.path] >= PER_FILE or answer in answers:
                continue
            if taken.declaration_reasons(task.item.name, task.signature, task.closed_signature):
                continue
            taken.add(SUITE, task.item.name, task.signature, task.closed_signature)
            files[task.source.path] += 1
            answers.add(answer)
            chosen.append(row)
            have += 1
        if have < quota:
            raise ValueError(f"{domain}: only {have} of {quota} holes")
    return chosen


def fault(checker: AnttChecker, record: dict[str, Any], root: Path, reference: str) -> str | None:
    """Why AnTT rules a hole out, or None. Each term is graded as a model's answer is."""
    task = hole_task(record, root)
    for term, wanted in (*((control, Status.REFUSED) for control in CONTROLS), (reference, Status.ACCEPTED)):
        status = checker.grade_term(task, term).status
        if status in NO_VERDICT:
            raise RuntimeError(f"{record['id']}: no verdict on {term[:40]}, {status.value}")
        if status is not wanted:
            return f"{term if term in CONTROLS else 'the proof'}: {status.value}"
    return None


def choose_fair(
    pool: dict[str, list[Candidate]], index: ForbiddenIndex, refused: dict[str, str], quotas: dict[str, int],
    count_tokens: CountTokens,
) -> list[tuple[Candidate, list[Candidate]]]:
    """Each chosen hole with the others of its file. Holes whose prompt is not fair beside those are added to `refused`."""
    while True:
        files: dict[str, list[Candidate]] = defaultdict(list)
        chosen = choose(pool, index, refused, quotas)
        for row in chosen:
            files[row.task.source.path].append(row)
        together = [(row, [other for other in files[row.task.source.path] if other is not row]) for row in chosen]
        unfair = {row.task.key: reason for row, others in together if (reason := row.look(others, count_tokens))}
        if not unfair:
            return together
        refused |= unfair


def choose_checked(
    pool: dict[str, list[Candidate]], index: ForbiddenIndex, checker: AnttChecker, count_tokens: CountTokens, workers: int,
    report: Callable[[str], None], quotas: dict[str, int] = QUOTAS,
) -> tuple[list[tuple[Candidate, dict[str, Any]]], Counter[str]]:
    """Choose and check until every chosen hole has passed. Also returns why others were ruled out."""
    good: set[str] = set()
    refused: dict[str, str] = {}
    while True:
        together = choose_fair(pool, index, refused, quotas, count_tokens)
        chosen = [(row, row.record(others)) for row, others in together]
        new = [(row, record) for row, record in chosen if row.task.key not in good]
        if not new:
            return chosen, Counter(refused.values())
        report(f"checking {len(new)} holes")

        def check(job: tuple[Candidate, dict[str, Any]]) -> str | None:
            return fault(checker, job[1], index.rattle_dir, job[0].task.answer)

        with ThreadPoolExecutor(workers) as threads:
            for done, ((row, _), reason) in enumerate(zip(new, threads.map(check, new)), 1):
                if reason is None:
                    good.add(row.task.key)
                else:
                    refused[row.task.key] = reason
                    if reason != "grind: accepted":
                        report(f"ruled out {row.task.key}: {reason}")
                if done % 100 == 0:
                    report(f"{done} of {len(new)} checked")


def freeze(out: Path, rows: list[dict[str, Any]], facts: dict[str, Any], force: bool) -> str:
    """Write the tasks and add them to the manifest and the hash list. Returns the hash list."""
    listing = out / "FROZEN_BENCHMARKS.sha256"
    hashes = {name: digest for digest, name in (line.split("  ") for line in listing.read_text(encoding="utf-8").splitlines())}
    own, manifest_name = f"benchmarks/{RATTLEBENCH.name}", "benchmarks/manifest.json"
    for name, digest in hashes.items():
        if name != own and sha256((out.parent / name).read_bytes()) != digest:
            raise ValueError(f"{name} is not the frozen file")
    text, target = as_jsonl(rows), out / RATTLEBENCH.name
    if target.exists() and target.read_bytes() != text.encode() and not force:
        raise ValueError(f"{target.name} is frozen and would change. Use --force only before any training run")
    manifest = as_json(with_rattlebench(json.loads((out / "manifest.json").read_text(encoding="utf-8")), rows, facts))
    hashes |= {own: sha256(text), manifest_name: sha256(manifest)}
    listed = "".join(f"{digest}  {name}\n" for name, digest in sorted(hashes.items()))
    for path, content in ((target, text), (out / "manifest.json", manifest), (listing, listed)):
        path.write_bytes(content.encode())
    return listed


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Freeze RattleBench-1000.")
    add_source_arguments(parser)
    parser.add_argument("--dev-file", type=Path, default=DEV_SET, help="frozen dev set (default: benchmarks/dev_150.jsonl)")
    parser.add_argument("--antt-bin", **path_argument("SVMINI_ANTT_BIN"))
    parser.add_argument("--tokenizer-path", **path_argument("SVMINI_TOKENIZER_PATH"))
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "benchmarks", help="folder of the frozen benchmarks")
    parser.add_argument("--workers", type=int, default=2, help="checks at a time, each on one thread")
    parser.add_argument("--checkpoint", type=Path, help="keep what AnTT said here, so that a run that was cut off can go on")
    parser.add_argument("--force", action="store_true", help="replace a frozen file that differs")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    begin = time.monotonic()

    def report(line: str) -> None:
        print(f"[{time.monotonic() - begin:6.0f} s] {line}", flush=True)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, local_files_only=True)

    def count_tokens(messages: list[dict[str, str]]) -> int:
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    root = args.rattle_dir.resolve()
    require_commit(root, RATTLE_COMMIT)
    # What is chosen here is compared with everything that was frozen before it, and not with an older version of itself.
    dev = read_jsonl(args.dev_file)
    index = ForbiddenIndex.build(root, args.proofbench_dir, args.rat_sdk_dir, dev, ())
    pool = candidates(root, index, dev)
    report(f"holes: { {domain: len(rows) for domain, rows in sorted(pool.items())} }")
    if args.checkpoint:
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checker = RecordingChecker(args.antt_bin, root, args.checkpoint)
    chosen, ruled_out = choose_checked(pool, index, checker, count_tokens, args.workers, report)
    rows = [record for _, record in chosen]
    leaks = audit_training_records(rows, index)
    if not leaks.passed:
        raise ValueError(f"{len(leaks.violations)} leaks, the first: {leaks.violations[0]}")
    if any(breaks_hygiene(json.dumps(row, ensure_ascii=False)) for row in rows):
        raise ValueError("a record breaks the hygiene rules")
    tokens = percentiles([row.prompt_tokens for row, _ in chosen])
    listed = freeze(
        args.out_dir, rows,
        {
            "seed": SEED,
            "checks": {
                "flags": "--no-cache", "references_accepted": len(rows), **{f"bare_{control}_refused": len(rows) for control in CONTROLS},
                "holes_ruled_out": dict(sorted(ruled_out.items())), "antt_sha256": sha256(checker.binary.read_bytes()),
            },
            "strict_prompt_tokens": {key: tokens[key] for key in ("p50", "p90", "p99", "max")}
            | {"limit": MAX_PROMPT_TOKENS, "max_length": DEFAULT_MAX_LENGTH},
            "leaks": len(leaks.violations),
        },
        args.force,
    )
    report(f"froze {len(rows)} tasks; AnTT ran {checker.live} times, and {checker.resumed} verdicts came from the checkpoint")
    print(json.dumps(dict(Counter(row["group"] for row in rows)), indent=2))
    print(listed, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
