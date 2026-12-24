"""Freeze every benchmark before any training starts.

    python3 scripts/freeze_benchmarks.py --rattle-dir RATTLE --proofbench-dir PROOFBENCH \
        --rat-sdk-dir RAT_SDK --v1-repo V1 --out-dir benchmarks

Writes the ProofBench manifest, the rat-sdk tasks, 150 dev holes, 50 Lean tasks with their library, and the
hashes of them all. The same sources always give the same bytes. Frozen files that would change are an error
unless `--force` is given. `--verify-references` also runs AnTT (`SVMINI_ANTT_BIN`) on every reference proof
that can be checked without a Rattle build.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import cached_property
import json
import os
from pathlib import Path
import re
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
for entry in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from check_leakage import add_source_arguments
from svmini.antt_checker import (
    BENCH_PROJECT, GRADE_FLAGS, MAX_TERM_CHARS, PROOFBENCH_TIMEOUT, AnttChecker, AnttProject, HoleTask, ProofBenchTrack,
    statement_is_unchanged, valid_block_term, valid_proofbench_term,
)
from svmini.benchmarks import (
    TASK_SCHEMA, Hole, clause_hole, field_holes, hole_task, one_line, prompt_source, reference_of,
)
from svmini.constants import LEAN_VERSION, RATTLE_COMMIT
from svmini.extractor import (
    MAX_FEEDBACK_CHARS, AnttFile, Declaration, blank_comments, extract_context, has_hole, parse, states_a_fact,
    tokenize,
)
from svmini.leakage import (
    ForbiddenIndex, alpha_canonicalize_antt_signature, audit_training_records, named_declarations,
)
from svmini.proofbench import FREEZE_SHA256, GUIDE_PATH, ProofBench, load_proofbench, sha256

SEED = 20261224
RAT_SDK_COMMIT = "2a9520b242a5d6ae8c1649f2afbef06fd9133084"
RAT_SDK_MODULES = ("curve", "rules", "checks", "extensions", "walk", "escrow")
LEGACY = bytes.fromhex("6f70656e70726f746f").decode()

# How many dev holes come from where.
ANTT_QUOTAS = {
    "third_party/cubical": 17, "third_party/lean4": 10, "third_party/mathlib": 9, "third_party/iris-lean": 10,
    "third_party/redtt": 3, "third_party/other": 4, "lib/native": 8, "lib/reals": 7, "lib/solver": 5, "lib/std": 2,
}
RATTLE_QUOTAS = {"library/core/proofs": 25, "library/std": 20, "tests/programs": 18, "examples": 12}
# At least this many Rattle holes of each style, taken before the rest.
STYLE_MINIMUM = {"invariants": 10, "record": 12, "known.args": 12, "omega only": 12, "grind_qf": 12, "antt alone": 15}
ANTT_TIMEOUT = 120
PER_FILE = 2
MAX_BLOCK_CHARS = 1200  # of a Rattle reference: longer ones are programs of their own and say little per hole


def ordered(key: str) -> str:
    """A fixed shuffle that does not depend on the Python version."""
    return sha256(f"{SEED}:{key}")


# ---- libraries and what a file reaches


_AXIOM_IMPORT = re.compile(r"(?m)^\s*(?:pub\s+)?(?:from\s+Prim\.Axiom\s+use\s+([^\n]*(?:\n[ \t]+[^\n]*)*)|(?:use|open)\s+(Prim\.Axiom)\b)")
_AXIOM_NAMES = re.compile(r"(?<!\S)(?:Prim\.Axiom\.)?(?:lem|ac|resize)(?![^\s,(){}])")


def names_an_axiom(code: str) -> bool:
    """Whether a file declares an axiom or takes `lem`, `ac` or `resize` from `Prim.Axiom`.

    The statements `Lem`, `Ac` and `PropResizing` of that module are ordinary types and prove nothing.
    """
    if re.search(r"(?m)^\s*(?:pub\s+)?axiom\b", code) or re.search(r"\bPrim\.Axiom\.(?:lem|ac|resize)\b", code):
        return True
    return any(match[2] or _AXIOM_NAMES.search(match[1]) for match in _AXIOM_IMPORT.finditer(code))


@dataclass
class Libraries:
    """The AnTT libraries of the checkout, with their mounts, and each file's imports."""

    root: Path
    folders: dict[str, str] = field(default_factory=dict)  # library folder -> its name
    mounts: dict[str, dict[str, str]] = field(default_factory=dict)
    extensions: dict[str, tuple[str, ...]] = field(default_factory=dict)
    texts: dict[Path, str] = field(default_factory=dict)
    links: dict[tuple[str, Path], tuple[set[tuple[str, Path]], bool]] = field(default_factory=dict)

    FOLDERS = (
        "antt/lib", "antt/lib/native", "antt/lib/native-text", "antt/lib/reals", "antt/lib/solver", "antt/port/cubical",
        "antt/port/collections", "antt/port/seplogic",
    )

    def __post_init__(self) -> None:
        for folder in self.FOLDERS:
            project = json.loads((self.root / folder / "antt-project.json").read_text(encoding="utf-8"))
            self.folders[folder] = project["name"]
            self.extensions[folder] = tuple(project.get("native-extensions", ()))
            self.mounts[folder] = {
                name: Path(os.path.normpath(Path(folder) / path)).as_posix() for name, path in project.get("mounts", {}).items()
            }

    def modules(self) -> Iterator[tuple[str, str, Path]]:
        """(library folder, module path in it, real file)."""
        for folder in self.FOLDERS:
            base = self.root / folder
            for path in sorted((base / "src").rglob("*.antt")):
                yield folder, path.relative_to(base).as_posix(), path.resolve()

    def text(self, path: Path) -> str:
        if path not in self.texts:
            self.texts[path] = path.read_text(encoding="utf-8")
        return self.texts[path]

    def _links(self, folder: str, path: Path) -> tuple[set[tuple[str, Path]], bool]:
        """Files that a file may load, and whether it names an axiom. Every dotted name counts, not only imports.

        A `mod` line alone loads nothing: AnTT checks a child module when it is named.
        """
        key = (folder, path)
        if key not in self.links:
            code = blank_comments(self.text(path))
            libraries = {self.folders[folder]: folder, **self.mounts[folder]}
            found = set()
            for name in set(re.findall(r"(?<![^\s(){}⦃⦄;,])\w+(?:\.[^\s(){}⦃⦄.;,]+)+", code)):
                parts = name.split(".")
                if parts[0] in libraries:
                    place = libraries[parts[0]]
                    for length in range(2, len(parts) + 1):
                        file = self.root / place / "src" / Path(*parts[1:length]).with_suffix(".antt")
                        if file.is_file():
                            found.add((place, file))
            self.links[key] = (found, names_an_axiom(code))
        return self.links[key]

    def reaches_an_axiom(self, folder: str, module: str) -> bool:
        waiting, seen = [(folder, self.root / folder / module)], set()
        while waiting:
            key = waiting.pop()
            if key in seen:
                continue
            seen.add(key)
            found, axiom = self._links(*key)
            if axiom:
                return True
            waiting += found
        return False

    def project(self, folder: str, module: str) -> AnttProject:
        return AnttProject(self.folders[folder], module, tuple(self.mounts[folder].items()), self.extensions[folder], folder)


# ---- records


def record_of(
    file: AnttFile, item: Declaration, hole: Hole, *, task_id: str, suite: str, repo: str, commit: str, path: str
) -> dict:
    reference = reference_of(file, hole)
    context = extract_context(file.text[: hole.start] + "?")
    return {
        "schema": TASK_SCHEMA,
        "id": task_id,
        "suite": suite,
        "repo": repo,
        "commit": commit,
        "path": path,
        "file_sha256": sha256(file.text),
        "hole": {
            "start": hole.start, "end": hole.end, "line": file.text.count("\n", 0, hole.start) + 1, "kind": hole.kind,
        } | ({"field": hole.field} if hole.field else {}),
        "name": item.name,
        "signature": file.signature(item),
        "closed_signature": file.closed_signature(item),
        "target": context.target,
        "reference": reference,
        "reference_sha256": sha256(reference),
    }


def needs_what_is_below(file: AnttFile, target: Declaration) -> bool:
    """Whether a fixity above the target names an operator that is declared below it.

    The file is checked without what stands below the target, and AnTT refuses such a fixity.
    """
    above, below = set(), set()
    for item in file.walk():
        (above if item.start <= target.start else below).add(item.name)
    return any(
        token.text in below - above
        for item in file.walk() if item.kind == "fixity" and item.start < target.start
        for token in tokenize(file.source(item.start, item.end))
    )


_SOLO = re.compile(r"\(?(?:refl|omega|grind|grind_qf|cc|assumption|search|auto|decide)\)?")


def is_trivial(reference: str) -> bool:
    return len(reference) < 12 or bool(_SOLO.fullmatch(reference))


def styles(file: AnttFile, item: Declaration, reference: str) -> list[str]:
    signature = file.signature(item)
    tokens = tokenize(reference)
    words = {token.text for token in tokens}
    calls_itself = any(
        token.text == item.name and (i == 0 or tokens[i - 1].text != ".") for i, token in enumerate(tokens)
    )
    tags = {
        "invariants": bool(re.search(r"-given\b", signature)) and "record" in words,
        "record": "record" in words,
        "known.args": "known.args" in reference,
        "omega only": "omega only" in reference,
        "grind_qf": "grind_qf" in words,
        "rattle goal": bool(re.search(r"-goal\b", signature)),
        "induction": calls_itself,
        "elim": "elim" in words,
        "rw": "rw" in words,
        "simp": "simp" in words,
    }
    return [tag for tag, present in tags.items() if present]


@dataclass
class Candidate:
    """A declaration that may become a dev hole. It is looked at only when the shuffle reaches it."""

    index: ForbiddenIndex
    track: str
    group: str
    path: str
    file: AnttFile
    item: Declaration
    project: AnttProject | None  # None if only a Rattle build can check it

    @cached_property
    def key(self) -> str:
        return f"{self.path}#{self.item.name}@{self.item.clauses[-1][0] + 1}"

    @cached_property
    def hole(self) -> Hole | None:
        """The hole, or None if this declaration makes no fair task."""
        file, item = self.file, self.item
        hole = clause_hole(file, item)
        if hole is None or "unproved" in item.name or any(parent.kind == "mutual" for parent in item.ancestors()):
            return None
        if needs_what_is_below(file, item):
            return None
        reference = self.text(hole)
        fits = valid_proofbench_term(reference) if self.track == "antt" else valid_block_term(reference, MAX_BLOCK_CHARS)
        if is_trivial(reference) or not fits:
            return None
        signature = file.signature(item)
        if not states_a_fact(signature) and (self.track == "antt" or not re.search(r"-(?:goal|given)\b", signature)):
            return None
        if self.index.declaration_reasons(item.name, signature, file.closed_signature(item)):
            return None
        fields = [part for part in field_holes(file, item) if not is_trivial(self.text(part))] if self.track == "rattle" else []
        # Every third record proof asks for one field and shows the record around it.
        if len(fields) > 1 and int(ordered(self.key)[:8], 16) % 3 == 0:
            return min(fields, key=lambda part: ordered(f"{self.key}.{part.field}"))
        return hole

    def text(self, hole: Hole) -> str:
        """A reference as it is graded. ProofBench writes a clause of several lines on one line, and so do we."""
        text = reference_of(self.file, hole)
        return one_line(text) if self.track == "antt" else text

    @cached_property
    def tags(self) -> list[str]:
        if self.hole is None:
            return []
        whole = reference_of(self.file, clause_hole(self.file, self.item))
        tags = styles(self.file, self.item, whole)
        return tags + ["record field"] * (self.hole.kind == "field") + ["antt alone"] * (self.track == "rattle" and self.antt_alone)

    @property
    def antt_alone(self) -> bool:
        return self.project is not None and self.hole.kind == "clause"

    def record(self, root: Path) -> dict:
        row = record_of(
            self.file, self.item, self.hole, task_id=f"dev/{self.key}", suite="dev_150", repo="rattle", commit=RATTLE_COMMIT,
            path=self.path,
        )
        reference = self.text(self.hole)
        if self.antt_alone:
            check = {"tool": "antt", **self.project.to_json(), "timeout_s": ANTT_TIMEOUT}
        else:
            check = {"tool": "rattle_build", "workspace": "rattle", "package": rattle_package(root, self.path)}
        return row | {
            "reference": reference, "reference_sha256": sha256(reference), "track": self.track, "group": self.group,
            "tags": self.tags, "term_rule": "proofbench" if self.track == "antt" else "block", "check": check,
        }


def shuffled(candidates: Iterable[Candidate]) -> dict[str, list[Candidate]]:
    groups: dict[str, list[Candidate]] = defaultdict(list)
    for candidate in candidates:
        groups[candidate.group].append(candidate)
    return {group: sorted(rows, key=lambda row: ordered(row.key)) for group, rows in groups.items()}


# ---- dev: where the candidates come from


def antt_group(path: str) -> str | None:
    parts = Path(path).parts
    if parts[:2] == ("antt", "third_party"):
        group = f"third_party/{parts[2]}"
        return group if group in ANTT_QUOTAS else "third_party/other"
    if parts[:2] == ("antt", "lib"):
        return {"native": "lib/native", "native-text": "lib/native", "reals": "lib/reals", "solver": "lib/solver"}.get(parts[2], "lib/std")
    return None


def provable(file: AnttFile) -> Iterator[Declaration]:
    return (item for item in named_declarations(file) if item.kind == "definition" and item.clauses)


def antt_candidates(libraries: Libraries, index: ForbiddenIndex) -> Iterator[Candidate]:
    for folder, module, real in libraries.modules():
        path = real.relative_to(libraries.root).as_posix()
        group = antt_group(path)
        if group is None or index.path_reason(path) or index.path_reason(f"{folder}/{module}"):
            continue
        text = libraries.text(real)
        if has_hole(text) or libraries.reaches_an_axiom(folder, module):
            continue
        file = parse(text)
        for item in provable(file):
            yield Candidate(index, "antt", group, path, file, item, libraries.project(folder, module))


STANDALONE_LIBRARIES = {
    "std": "antt/lib", "native": "antt/lib/native", "solver": "antt/lib/solver", "reals": "antt/lib/reals",
}


def standalone_project(file: AnttFile) -> AnttProject | None:
    """A project for a Rattle file that imports nothing but AnTT's own libraries."""
    sources = {
        match.group(1)
        for item in file.walk() if item.kind == "import"
        for match in [re.match(r"(?:pub\s+)?(?:from|use|open)\s+([^\s.]+)", file.source(item.start, item.end).strip())] if match
    }
    if any(item.kind == "child" for item in file.walk()) or sources - {"Prim", *STANDALONE_LIBRARIES}:
        return None
    used = {"std", "native"} | sources & {"solver", "reals"}
    return AnttProject(
        "bench", mounts=tuple((name, path) for name, path in STANDALONE_LIBRARIES.items() if name in used),
        native_extensions=("nat",),
    )


def rattle_package(root: Path, path: str) -> str:
    folder = (root / path).parent
    while not (folder / "BUILD.bazel").is_file():
        folder = folder.parent
        if not folder.is_relative_to(root / "rattle"):
            raise ValueError(f"{path} belongs to no package")
    return "//" + folder.relative_to(root / "rattle").as_posix()


def rattle_candidates(root: Path, index: ForbiddenIndex) -> Iterator[Candidate]:
    for group in RATTLE_QUOTAS:
        for real in sorted((root / "rattle" / group).rglob("*.antt")):
            path = real.relative_to(root).as_posix()
            if real.is_symlink() or "unproved" in path or index.path_reason(path):
                continue
            text = real.read_text(encoding="utf-8")
            if has_hole(text):
                continue
            file = parse(text)
            project = standalone_project(file)
            for item in provable(file):
                yield Candidate(index, "rattle", group, path, file, item, project)


# ---- choosing


class Chosen:
    """Accepted records: no two with one name or one statement, and few from one file."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.records: list[dict] = []
        self.names: set[str] = set()
        self.statements: set[str] = set()
        self.files: Counter[str] = Counter()

    def take(self, candidate: Candidate) -> bool:
        if candidate.hole is None or candidate.item.name in self.names or self.files[candidate.path] >= PER_FILE:
            return False
        statement = alpha_canonicalize_antt_signature(candidate.file.closed_signature(candidate.item))
        if statement in self.statements:
            return False
        record = candidate.record(self.root)
        if not audit_training_records([record], candidate.index).passed:
            return False
        self.records.append(record)
        self.names.add(record["name"])
        self.statements.add(statement)
        self.files[record["path"]] += 1
        return True


def choose_dev(root: Path, index: ForbiddenIndex) -> list[dict]:
    chosen = Chosen(root)
    candidates = shuffled([*antt_candidates(Libraries(root), index), *rattle_candidates(root, index)])
    left = ANTT_QUOTAS | RATTLE_QUOTAS
    have: Counter[str] = Counter()

    def take(candidate: Candidate) -> bool:
        if not left[candidate.group] or not chosen.take(candidate):
            return False
        left[candidate.group] -= 1
        if candidate.track == "rattle":
            have.update(candidate.tags)
        return True

    # Styles first, one hole from each root in turn, so that no root supplies a style alone.
    for style, minimum in STYLE_MINIMUM.items():
        rows = {group: (row for row in candidates[group] if style in row.tags) for group in RATTLE_QUOTAS}
        while have[style] < minimum and rows:
            for group in list(rows):
                if have[style] < minimum and not any(take(row) for row in rows[group]):
                    del rows[group]
        if have[style] < minimum:
            raise ValueError(f"only {have[style]} Rattle holes with {style}")
    for group, rows in candidates.items():
        for row in rows:
            if not left[group]:
                break
            take(row)
    if any(left.values()):
        raise ValueError(f"too few usable holes: {dict((group, n) for group, n in left.items() if n)}")
    order = {group: i for i, group in enumerate(left)}
    return sorted(chosen.records, key=lambda record: (order[record["group"]], record["id"]))


# ---- rat-sdk


def merged_imports(files: Iterable[AnttFile]) -> list[str]:
    """The imports from AnTT's own libraries, one line per module."""
    names: dict[str, list[str]] = defaultdict(list)
    for file in files:
        for item in file.walk():
            if item.kind != "import":
                continue
            match = re.fullmatch(r"(?:pub\s+)?from\s+(\S+)\s+use\s+(.+)", " ".join(file.source(item.start, item.end).split()))
            if match and match[1].split(".")[0] in ("Prim", "std", "native"):
                names[match[1]] += [name.strip() for name in match[2].split(",")]
    return [f"from {module} use {', '.join(dict.fromkeys(names[module]))}" for module in sorted(names)]


def standalone_source(specs: AnttFile | None, proofs: AnttFile, target: Declaration, hole: Hole) -> str | None:
    """The target with the specs and lemmas above it in one file, or None if it rests on generated goals."""
    parts = []
    for file in filter(None, (specs, proofs)):
        for item in file.walk():
            if file is proofs and item is target:
                break
            if item.kind == "definition" and "Rattle" not in file.signature(item) and "-goal" not in file.signature(item):
                parts.append(file.source(item.start, item.end))
    if re.search(r"-goal\b|-given\b", proofs.signature(target)):
        return None
    head = proofs.blanked[proofs.offsets[target.start] : hole.start]
    files = [file for file in (specs, proofs) if file]
    return "\n\n".join(["\n".join(merged_imports(files)), *parts, head]) + "?\n"


def rat_sdk_tasks(root: Path) -> list[dict]:
    tasks = []
    for module in RAT_SDK_MODULES:
        folder = root / "proofs" / module
        specs_path = folder / "specs" / "Lib.antt"
        specs = parse(specs_path.read_text(encoding="utf-8")) if specs_path.is_file() else None
        build = {"tool": "rattle_build", "workspace": "proofs", "package": f"//{module}"}
        for name in ("Lib.antt", "Invariants.antt"):
            real = folder / "proofs" / name
            if not real.is_file():
                continue
            path = real.relative_to(root).as_posix()
            file = parse(real.read_text(encoding="utf-8"))
            definitions = [item for item in named_declarations(file) if item.clauses]
            for item in definitions:
                hole = clause_hole(file, item)
                record = record_of(
                    file, item, hole, task_id=f"rat-sdk/{module}/{item.name}", suite="rat_sdk", repo="rat-sdk",
                    commit=RAT_SDK_COMMIT, path=path,
                )
                reference = record.pop("reference")
                tags = styles(file, item, reference)
                if module == "curve":
                    tags.insert(0, item.name)
                source = standalone_source(specs, file, item, hole)
                tasks.append(record | {
                    "module": module,
                    "kind": "invariant" if name == "Invariants.antt" else "proof",
                    "scored": True,
                    "tags": tags,
                    "term_rule": "block",
                    "standalone_antt": source is not None,
                    "check": build if source is None else {"tool": "antt", **BENCH_PROJECT.to_json(), "timeout_s": ANTT_TIMEOUT},
                    "build": build,
                } | ({"source": source} if source is not None else {}))
            if not definitions:
                # The module's goals are closed by its default tactic alone, so there is no term to ask for.
                line = next(row for row in file.code if "default_tactic" in row).strip()
                tasks.append({
                    "schema": TASK_SCHEMA, "id": f"rat-sdk/{module}/default_tactic", "suite": "rat_sdk", "repo": "rat-sdk",
                    "commit": RAT_SDK_COMMIT, "path": path, "file_sha256": sha256(file.text), "name": "default_tactic",
                    "signature": "", "module": module, "kind": "default_tactic", "scored": False, "tags": ["no proof term"],
                    "source_line": line, "standalone_antt": False, "check": build, "build": build,
                })
    return tasks


# ---- ProofBench and Lean


def proofbench_manifest(bench: ProofBench) -> dict:
    return {
        "schema": "svmini.proofbench_strict.v1",
        "freeze_sha256": FREEZE_SHA256,
        "rattle_commit": RATTLE_COMMIT,
        "protocol": {
            "track": ProofBenchTrack.STRICT_1PLUS1.value,
            "attempts": 2,
            "checker_runs_before_attempt_1": 0,
            "prompt_sources": [*bench.views, GUIDE_PATH],
            "feedback": f"first {MAX_FEEDBACK_CHARS} characters of the checker's output, for the tasks that failed attempt 1",
            "patch": "one new answer for exactly those tasks",
            "max_term_chars": MAX_TERM_CHARS,
            "checker": {"flags": list(GRADE_FLAGS), **BENCH_PROJECT.to_json(), "timeout_s": PROOFBENCH_TIMEOUT},
        },
        "views": {
            name: {"sha256": sha256(text), "chars": len(text), "tasks": sum(task.view == name for task in bench.tasks.values())}
            for name, text in bench.views.items()
        },
        "guide": {"path": GUIDE_PATH, "sha256": bench.freeze["files"]["guide.md"]},
        "tasks": [
            {
                "id": task.task_id, "module": task.module, "law": task.law, "path": task.path, "lines": [task.start, task.end],
                "view": task.view, "view_sha256": bench.freeze["files"][task.view], "template_sha256": sha256(task.source),
            }
            for task in bench.tasks.values()
        ],
    }


def renamed(text: str) -> str:
    """The first version's names in this project's spelling."""
    camel = "".join(part.title() for part in (LEGACY[:4], LEGACY[4:]))
    for old, new in (
        (f"{LEGACY}_svmini_", "svmini_"), (f"{LEGACY}.benchmark_task.v1", TASK_SCHEMA), (camel, "SVMini"), (LEGACY, "svmini"),
    ):
        text = text.replace(old, new)
    if LEGACY in text.lower():
        raise ValueError("a legacy name is left")
    return text


def lean_files(v1_repo: Path) -> tuple[list[dict], dict[str, str]]:
    """The 50 Lean tasks, and the library that they import."""
    rows = [
        json.loads(renamed(line))
        for line in (v1_repo / "benchmark" / "splits" / "test.jsonl").read_text(encoding="utf-8").splitlines()
        if json.loads(line).get("family") == "lean_proof"
    ]
    for row in rows:
        row["schema"] = row.pop("schema_version")
        row["suite"] = "lean_50"
    protocol = v1_repo / "protocol"
    files = {"Impl.lean": renamed((protocol / "Impl.lean").read_text(encoding="utf-8"))}
    for path in sorted((protocol / "Impl").glob("*.lean")):
        files[f"Impl/{path.name}"] = renamed(path.read_text(encoding="utf-8"))
    files["lean-toolchain"] = (protocol / "lean-toolchain").read_text(encoding="utf-8")
    if not files["lean-toolchain"].strip().endswith(f"v{LEAN_VERSION}"):
        raise ValueError(f"the library is pinned to {files['lean-toolchain'].strip()}, not to {LEAN_VERSION}")
    files["lakefile.toml"] = 'name = "svmini"\nversion = "0.2.0"\ndefaultTargets = ["Impl"]\n\n[[lean_lib]]\nname = "Impl"\n'
    return [{"schema": row["schema"], **row} for row in rows], files


NOTICE = """\
The files in this folder quote short pieces (statements, and proofs of the dev set) of two Apache-2.0 projects:

- Rattle and AnTT, https://github.com/anthropics/rattle, commit {rattle}.
  Files under `antt/third_party/<name>` are ports; the licence of each stands next to them in that repository.
- rat-sdk, https://github.com/fwmu/rat-sdk, commit {rat_sdk}.

`proofbench_strict/manifest.json` holds identifiers and hashes only. The Lean tasks are CC0-1.0, as each row says.
"""


# ---- writing


def as_jsonl(rows: Iterable[dict]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def as_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2) + "\n"


def write_frozen(files: dict[Path, str], force: bool) -> None:
    changed = [path for path, text in files.items() if path.exists() and path.read_bytes() != text.encode()]
    if changed and not force:
        names = ", ".join(path.name for path in changed)
        raise ValueError(f"these files are frozen and would change: {names}. Use --force only before any training run")
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode())


def require_commit(folder: Path, commit: str) -> None:
    head = subprocess.run(["git", "-C", str(folder), "rev-parse", "HEAD"], stdout=subprocess.PIPE, text=True, check=True).stdout.strip()
    if head != commit:
        raise ValueError(f"{folder.name} is at {head}, not at the pinned {commit}")


def verify_references(dev: list[dict], rat_sdk: list[dict], bench: ProofBench, rattle_dir: Path, rat_sdk_dir: Path) -> int:
    """Grade every reference that AnTT alone can check. Returns the number that it does not accept."""
    checker = AnttChecker(rattle_dir=rattle_dir)
    jobs = [(hole_task(record, rattle_dir), record["reference"]) for record in dev if record["check"]["tool"] == "antt"]
    for record in rat_sdk:
        if record["standalone_antt"]:
            file = parse((rat_sdk_dir / record["path"]).read_text(encoding="utf-8"))
            hole = Hole(record["hole"]["start"], record["hole"]["end"], record["hole"]["kind"])
            jobs.append((hole_task(record, rat_sdk_dir), reference_of(file, hole)))
    jobs += [(HoleTask.from_proofbench(task), task.reference) for task in bench.tasks.values()]

    def grade(job: tuple[HoleTask, str]) -> bool:
        task, reference = job
        result = checker.grade_term(task, reference)
        if not result.accepted:
            print(f"{task.task_id}: {result.status.value}\n{result.output[:800]}", flush=True)
        return result.accepted

    with ThreadPoolExecutor(2) as pool:
        accepted = sum(pool.map(grade, jobs))
    print(f"references: {accepted} of {len(jobs)} accepted by AnTT")
    return len(jobs) - accepted


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Freeze all benchmarks.")
    add_source_arguments(parser)
    parser.add_argument("--v1-repo", type=Path, help="checkout of the first version, for the Lean tasks")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "benchmarks")
    parser.add_argument("--protocol-dir", type=Path, help="where the Lean library goes (default: OUT_DIR/../protocol)")
    parser.add_argument("--force", action="store_true", help="replace frozen files that differ")
    parser.add_argument("--verify-references", action="store_true", help="also check the reference proofs with AnTT")
    args = parser.parse_args(argv)
    out = args.out_dir
    protocol_dir = args.protocol_dir or out.resolve().parent / "protocol"
    rattle_dir, rat_sdk_dir = args.rattle_dir.resolve(), args.rat_sdk_dir.resolve()

    require_commit(rattle_dir, RATTLE_COMMIT)
    require_commit(rat_sdk_dir, RAT_SDK_COMMIT)
    bench = load_proofbench(rattle_dir, args.proofbench_dir)
    index = ForbiddenIndex.build(rattle_dir, args.proofbench_dir, rat_sdk_dir)
    dev = choose_dev(rattle_dir, index)
    rat_sdk = rat_sdk_tasks(rat_sdk_dir)

    tracks = Counter(record["track"] for record in dev)
    if tracks != {"antt": 75, "rattle": 75}:
        raise ValueError(f"the dev set came out as {dict(tracks)}")
    for record in dev:
        if record["check"]["tool"] == "antt" and not statement_is_unchanged(hole_task(record, rattle_dir), record["reference"]):
            raise ValueError(f"{record['id']}: the reference does not fit its hole")
        if not prompt_source(record, rattle_dir).endswith("?"):
            raise ValueError(f"{record['id']}: no hole")
    if tuple(dict.fromkeys(task["module"] for task in rat_sdk)) != RAT_SDK_MODULES:
        raise ValueError("a rat-sdk module is missing")
    report = audit_training_records(dev, index)
    if not report.passed:
        raise ValueError(f"the dev set leaks: {report.counts_by_reason}")

    frozen = {
        "proofbench_strict/manifest.json": as_json(proofbench_manifest(bench)),
        "rat_sdk_tasks.jsonl": as_jsonl(rat_sdk),
        "dev_150.jsonl": as_jsonl(dev),
        "NOTICE": NOTICE.format(rattle=RATTLE_COMMIT, rat_sdk=RAT_SDK_COMMIT),
    }
    library: dict[str, str] = {}
    if args.v1_repo:
        lean, library = lean_files(args.v1_repo)
        if len(lean) != 50 or len({row["id"] for row in lean}) != 50:
            raise ValueError(f"expected 50 Lean tasks, found {len(lean)}")
        frozen["lean_50.jsonl"] = as_jsonl(lean)
    else:
        print("no --v1-repo: the Lean tasks are left out", file=sys.stderr)

    checkable = [record for record in dev if record["check"]["tool"] == "antt"]
    manifest = {
        "schema": "svmini.benchmark_manifest.v1",
        "seed": SEED,
        "sources": {"rattle": RATTLE_COMMIT, "rat-sdk": RAT_SDK_COMMIT, "proofbench_freeze_sha256": FREEZE_SHA256},
        "counts": {
            "proofbench_strict": len(bench.tasks),
            "rat_sdk": dict(Counter(task["module"] for task in rat_sdk)),
            "rat_sdk_scored": sum(task["scored"] for task in rat_sdk),
            "rat_sdk_standalone_antt": sum(task["standalone_antt"] for task in rat_sdk),
            "dev_150": {
                **tracks, "by_group": dict(Counter(record["group"] for record in dev)),
                "rattle_styles": dict(Counter(tag for record in dev if record["track"] == "rattle" for tag in record["tags"])),
                "checked_by_antt_alone": len(checkable), "need_a_rattle_build": len(dev) - len(checkable),
            },
            "lean_50": 50 if args.v1_repo else 0,
        },
        "leakage": {"dev_150_vs_proofbench_and_rat_sdk": len(report.violations)},
        "files": {name: sha256(text) for name, text in sorted(frozen.items())},
        "protocol_files": {name: sha256(text) for name, text in sorted(library.items())},
    }
    frozen["manifest.json"] = as_json(manifest)
    hashes = {f"benchmarks/{name}": text for name, text in frozen.items()} | {f"protocol/{name}": text for name, text in library.items()}
    files = {out / name: text for name, text in frozen.items()} | {protocol_dir / name: text for name, text in library.items()}
    # Paths are relative to the repository: `sha256sum -c benchmarks/FROZEN_BENCHMARKS.sha256`.
    files[out / "FROZEN_BENCHMARKS.sha256"] = "".join(f"{sha256(text)}  {name}\n" for name, text in sorted(hashes.items()))
    write_frozen(files, args.force)

    print(json.dumps(manifest["counts"], ensure_ascii=False, indent=2))
    print(f"leakage of dev_150: {len(report.violations)}")
    print(files[out / "FROZEN_BENCHMARKS.sha256"], end="")
    if args.verify_references:
        return 1 if verify_references(dev, rat_sdk, bench, rattle_dir, rat_sdk_dir) else 0
    print("references were not run through AnTT (use --verify-references)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
