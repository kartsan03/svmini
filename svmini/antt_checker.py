"""Run the AnTT checker and decide whether it accepted a proof. Whatever is unclear counts as refused.

A proof is accepted only if `antt check --no-cache --no-advice -j 1` ends with exit code 0, its summary line
admits at least one declaration with nothing rejected and no hole, and no axiom is mentioned. The source that is
checked is always put together from the trusted text around the hole, so a candidate cannot change the statement.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile

from svmini.extractor import CLOSERS, MAX_FEEDBACK_CHARS, OPENERS, has_hole, parse, tokenize
from svmini.proofbench import MASKED_VIEWS, ProofBench, ProofBenchTask, verify_view

GRADE_FLAGS = ("check", "--no-cache", "--no-advice", "-j", "1")
HOLE_FLAGS = ("check", "--allow-holes", "--no-cache", "--no-advice", "-j", "1")
PROOFBENCH_TIMEOUT = 20.0
MAX_TERM_CHARS = 800


class Status(str, Enum):
    ACCEPTED = "accepted"
    REFUSED = "refused"  # exit code 1
    BAD_CALL = "bad_call"  # exit code 2
    RESOURCE_LIMIT = "resource_limit"  # exit code 3: AnTT gave up, which proves nothing
    CRASHED = "crashed"  # any other exit code
    TIMEOUT = "timeout"
    WITH_AXIOMS = "with_axioms"
    WITH_HOLES = "with_holes"
    NO_SUMMARY = "no_summary"  # exit code 0 without the line that confirms it
    INVALID_TERM = "invalid_term"
    ALTERED_STATEMENT = "altered_statement"


@dataclass(frozen=True)
class CheckResult:
    status: Status
    exit_code: int | None = None
    output: str = ""  # with the temporary folder's name replaced by <work>

    @property
    def accepted(self) -> bool:
        return self.status is Status.ACCEPTED


# ---- reading the checker's output

_SUMMARY = re.compile(
    r"^(?P<file>\S+): (?P<admitted>\d+) declaration\(s\) admitted, (?P<rejected>\d+) rejected, "
    r"(?P<holes>\d+) with holes(?P<tail>.*)$",
    re.M,
)
# `antt report` says `accepted:with-axioms`; `antt check` says the same in the other two ways, and on the summary line.
_AXIOMS = re.compile(r"accepted:with-axioms|declares or rests on (?:1 axiom|\d+ axioms)\b|^\S+: axiom: ", re.M)
_AXIOM_COUNT = re.compile(r"(?:^|[,;(] ?)[1-9]\d* axioms?\b")
_HOLED_TAIL = re.compile(r"\bholes?\b|undetermined implicit")
_BAD_TAIL = re.compile(r"not accepted|\berrors?\b|stopped before|usable by signature|nothing of it was checked")


def mentions_axioms(output: str) -> bool:
    """Whether the checker names an axiom, be it only at the end of the summary line."""
    return bool(_AXIOMS.search(output)) or any(_AXIOM_COUNT.search(found["tail"]) for found in _SUMMARY.finditer(output))


def classify(exit_code: int | None, output: str, module: str = "src/Lib.antt") -> Status:
    """The verdict on one run. `exit_code` is None if the run was stopped for time."""
    if exit_code is None:
        return Status.TIMEOUT
    if exit_code != 0:
        return {1: Status.REFUSED, 2: Status.BAD_CALL, 3: Status.RESOURCE_LIMIT}.get(exit_code, Status.CRASHED)
    if _AXIOMS.search(output):
        return Status.WITH_AXIOMS
    summaries = list(_SUMMARY.finditer(output))
    if len(summaries) != 1 or summaries[0]["file"] != module:
        return Status.NO_SUMMARY
    summary = summaries[0]
    if _AXIOM_COUNT.search(summary["tail"]):
        return Status.WITH_AXIOMS
    if int(summary["holes"]) or _HOLED_TAIL.search(summary["tail"]):
        return Status.WITH_HOLES
    if int(summary["rejected"]) or _BAD_TAIL.search(summary["tail"]):
        return Status.REFUSED
    return Status.ACCEPTED if int(summary["admitted"]) else Status.NO_SUMMARY


@dataclass(frozen=True)
class Goal:
    line: int  # 1-based, as the checker prints it
    column: int
    hole: str
    declaration: str
    text: str  # context and `⊢ …`, as printed


_GOAL = re.compile(r"^\S+?:(\d+):(\d+): goal (\S+) in `([^`]*)`.*\n((?:[ \t]+.*(?:\n|\Z))*)", re.M)


def parse_goals(output: str) -> tuple[Goal, ...]:
    return tuple(
        Goal(int(m[1]), int(m[2]), m[3], m[4], m[5].rstrip("\n")) for m in _GOAL.finditer(output) if "⊢" in m[5]
    )


def goal_blocks(output: str) -> tuple[tuple[Goal, str], ...]:
    """Each goal with its lines as the checker printed them, for the prompts of Mode 2."""
    return tuple((goal, match.group().rstrip("\n")) for match in _GOAL.finditer(output) for goal in parse_goals(match.group()))


# ---- candidate terms

_FORBIDDEN_WORD = re.compile(
    r"(?<!\S)(?:axiom|axioms|postulate|where|unproved|from|use|pub|data|abbrev|steps|mod)(?!\S)"
)


def valid_proofbench_term(term: object) -> bool:
    """ProofBench's own rule for a submitted term, unchanged."""
    return bool(
        isinstance(term, str)
        and 0 < len(term) <= MAX_TERM_CHARS
        and term.isprintable()
        and term.strip()
        and "--" not in term
        and ";" not in term
        and not _FORBIDDEN_WORD.search(term)
    )


def valid_block_term(term: object, max_chars: int = 4000) -> bool:
    """The rule for Rattle proofs, which may span lines and hold `record { a = x; b = y }`.

    Stricter than ProofBench's in one way: brackets must match, so that a term cannot close the text around it.
    """
    if not isinstance(term, str) or not 0 < len(term) <= max_chars or not term.strip():
        return False
    if not term.replace("\n", " ").isprintable() or "--" in term or "{-" in term or has_hole(term):
        return False
    if _FORBIDDEN_WORD.search(term):
        return False
    stack = []
    for token in tokenize(term):
        if token.text in OPENERS:
            stack.append(OPENERS[token.text])
        elif token.text in CLOSERS and (not stack or stack.pop() != token.text):
            return False
    return not stack


# The tactics that `Prim` exports. `first_of` takes calls of these alone.
_TACTICS = {
    "rw", "rw⁻¹", "simp", "search", "grw", "cc", "omega", "grind", "grind_qf", "hlevel", "assumption", "reify", "first_of",
}
_FIRST_OF = re.compile(r"(?<![^\s(){}⦃⦄.;,])first_of\s*\(")


def _first_of_branches(term: str) -> tuple[int, int, list[str]] | None:
    """Span and branches of the only `first_of (…)` in a term."""
    calls = list(_FIRST_OF.finditer(term))
    if len(calls) != 1:
        return None
    begin, depth = calls[0].end(), 0
    branches = []
    for token in tokenize(term):
        if token.start < calls[0].end():
            continue
        if token.text in CLOSERS:
            if depth == 0:
                return calls[0].start(), token.end, [*branches, term[begin : token.start].strip()]
            depth -= 1
        elif token.text in OPENERS:
            depth += 1
        elif token.text == "," and depth == 0:
            branches.append(term[begin : token.start].strip())
            begin = token.end
    return None


def _is_tactic_call(branch: str) -> bool:
    words = [token.text for token in tokenize(branch) if token.text != "("]
    return bool(words) and words[0] in _TACTICS


def unwrap_misused_first_of(term: str) -> str:
    """`first_of (t, u)` around ordinary terms -> `(t)`. A term without that mistake comes back unchanged.

    `first_of` takes tactic calls only, so AnTT refuses such a term whatever its branches are. This looks at the
    text alone and is allowed before a strict submission.
    """
    found = _first_of_branches(term)
    if found is None or all(_is_tactic_call(branch) for branch in found[2]):
        return term
    start, end, branches = found
    return f"{term[:start]}({branches[0]}){term[end:]}"


def lint_term(term: str) -> list[str]:
    """Mistakes that can be seen without the checker."""
    warnings = []
    if unwrap_misused_first_of(term) != term:
        warnings.append("first_of around an ordinary term: it takes tactic calls only")
    elif len(_FIRST_OF.findall(term)) > 1:
        warnings.append("more than one first_of: give the one term that you believe in")
    if not valid_proofbench_term(term):
        warnings.append("refused by the ProofBench term rule")
    return warnings


# ---- projects and tasks


@dataclass(frozen=True)
class AnttProject:
    """An `antt-project.json` with mounts relative to the Rattle checkout, and the module to check in it.

    With `library`, the module is one of that library's own: its siblings stay importable, and only the module's
    text is replaced. The project never lists axioms, so AnTT itself refuses a proof that rests on one.
    """

    name: str
    module: str = "src/Lib.antt"
    mounts: tuple[tuple[str, str], ...] = ()
    native_extensions: tuple[str, ...] = ()
    library: str = ""

    def __post_init__(self) -> None:
        for path in (self.module, self.library, *(path for _, path in self.mounts)):
            if Path(path).is_absolute() or ".." in Path(path).parts:
                raise ValueError(f"not a path below the project or the checkout: {path}")
        if not self.module.startswith("src/") or not self.module.endswith(".antt"):
            raise ValueError(f"not a module path: {self.module}")

    def to_json(self) -> dict:
        project: dict = {"name": self.name}
        if self.mounts:
            project["mounts"] = dict(self.mounts)
        if self.native_extensions:
            project["native-extensions"] = list(self.native_extensions)
        return {"antt_project": project, "module": self.module, "library": self.library}

    @classmethod
    def from_json(cls, row: Mapping) -> AnttProject:
        project = row["antt_project"]
        if set(project) - {"name", "mounts", "native-extensions"}:
            raise ValueError("unexpected key in the project specification")
        return cls(
            project["name"], row["module"], tuple(project.get("mounts", {}).items()),
            tuple(project.get("native-extensions", ())), row.get("library", ""),
        )

    def write(self, folder: Path, rattle_dir: Path | None, source: str) -> None:
        """Lay the project out in `folder`. The checkout is only linked to, never written."""
        if (self.mounts or self.library) and rattle_dir is None:
            raise ValueError("this project mounts libraries of a Rattle checkout: set SVMINI_RATTLE_DIR")
        project = self.to_json()["antt_project"]
        if self.mounts:
            project["mounts"] = {name: str((rattle_dir / path).resolve(strict=True)) for name, path in self.mounts}
        (folder / "antt-project.json").write_text(json.dumps(project), encoding="utf-8")
        module = folder / self.module
        if self.library:
            library = (rattle_dir / self.library).resolve(strict=True)
            for path in sorted((library / "src").rglob("*.antt")):
                link = folder / path.relative_to(library)
                if link != module:
                    link.parent.mkdir(parents=True, exist_ok=True)
                    link.symlink_to(path.resolve(strict=True))
        module.parent.mkdir(parents=True, exist_ok=True)
        module.write_text(source, encoding="utf-8")


# The project that ProofBench's judge writes. It also serves any file that imports std and native alone.
BENCH_PROJECT = AnttProject("bench", mounts=(("std", "antt/lib"), ("native", "antt/lib/native")), native_extensions=("nat",))


@dataclass(frozen=True)
class HoleTask:
    """Trusted text around one hole. What goes between `prefix` and `suffix` is the candidate's."""

    task_id: str
    prefix: str
    suffix: str = "\n"
    project: AnttProject = BENCH_PROJECT
    valid_term: Callable[[object], bool] = valid_proofbench_term
    timeout: float = PROOFBENCH_TIMEOUT

    @classmethod
    def from_proofbench(cls, task: ProofBenchTask) -> HoleTask:
        prefix, hole, suffix = task.source.rpartition("HOLE")
        if not hole or suffix != "\n":
            raise ValueError(f"{task.task_id}: the template does not end in its hole")
        return cls(task.task_id, prefix, suffix)


def _outline(source: str) -> list[tuple]:
    """What a file declares, without the right sides of its clauses."""
    file = parse(source)
    return [
        (item.kind, item.marks, item.name, file.signature(item) if item.name else "", len(item.clauses), len(item.unfolding))
        for item in file.walk()
    ]


def term_of(task: HoleTask, source: str) -> str | None:
    """The candidate's part of a whole file, or None if anything around the hole was changed."""
    source = source.rstrip("\n") + "\n"
    if len(source) < len(task.prefix) + len(task.suffix) or not source.startswith(task.prefix) or not source.endswith(task.suffix):
        return None
    return source[len(task.prefix) : len(source) - len(task.suffix)]


def statement_is_unchanged(task: HoleTask, term: str) -> bool:
    """Whether the file with `term` in place declares exactly what the task's file declares."""
    return _outline(task.prefix + term + task.suffix) == _outline(task.prefix + "refl" + task.suffix)


# ---- running the checker


class CheckerUnavailable(RuntimeError):
    """No AnTT binary is configured."""


@dataclass(frozen=True)
class HoleReport:
    """Mode 2: what `antt check --allow-holes` says of a file with holes. It never counts as a proof."""

    exit_code: int | None
    output: str
    goals: tuple[Goal, ...]
    info: tuple[str, ...]  # output of `antt info FILE:LINE:COL`, one per goal

    @property
    def fits(self) -> bool:
        """Whether nothing but the open goals is left to do."""
        return self.exit_code == 0 and not mentions_axioms(self.output)


class AnttChecker:
    def __init__(
        self,
        binary: Path | str | None = None,
        rattle_dir: Path | str | None = None,
        before_run: Callable[[], None] | None = None,
    ) -> None:
        """`before_run` is called ahead of every start of the binary and may raise to forbid it."""
        binary = binary or os.environ.get("SVMINI_ANTT_BIN")
        rattle_dir = rattle_dir or os.environ.get("SVMINI_RATTLE_DIR")
        self.binary = Path(binary).resolve() if binary else None
        self.rattle_dir = Path(rattle_dir).resolve() if rattle_dir else None
        self.before_run = before_run

    def guarded(self, before_run: Callable[[], None]) -> AnttChecker:
        return AnttChecker(self.binary, self.rattle_dir, before_run)

    def _run(self, arguments: Sequence[str], folder: Path, timeout: float) -> tuple[int | None, str]:
        if self.before_run is not None:
            self.before_run()
        if self.binary is None or not os.access(self.binary, os.X_OK) or not self.binary.is_file():
            raise CheckerUnavailable("set SVMINI_ANTT_BIN to an executable antt binary")
        # Its own process group, so that a timeout also ends what the checker started.
        process = subprocess.Popen(
            [str(self.binary), *arguments], cwd=folder, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, start_new_session=True,
        )
        try:
            output, _ = process.communicate(timeout=timeout)
            exit_code: int | None = process.returncode
        except BaseException as error:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            output, _ = process.communicate()
            if not isinstance(error, subprocess.TimeoutExpired):
                raise
            exit_code = None
        return exit_code, output.decode("utf-8", errors="replace").replace(str(folder), "<work>")

    def check_source(self, source: str, project: AnttProject = BENCH_PROJECT, timeout: float = PROOFBENCH_TIMEOUT) -> CheckResult:
        """Check a trusted file as it stands. For a candidate use `grade_term` or `grade_source`."""
        with tempfile.TemporaryDirectory(prefix="svmini-") as name:
            folder = Path(name).resolve()
            project.write(folder, self.rattle_dir, source)
            exit_code, output = self._run([*GRADE_FLAGS, project.module], folder, timeout)
        return CheckResult(classify(exit_code, output, project.module), exit_code, output)

    def grade_term(self, task: HoleTask, term: object) -> CheckResult:
        if not task.valid_term(term):
            return CheckResult(Status.INVALID_TERM)
        if not statement_is_unchanged(task, term):
            return CheckResult(Status.ALTERED_STATEMENT)
        return self.check_source(task.prefix + term + task.suffix, task.project, task.timeout)

    def grade_source(self, task: HoleTask, source: str) -> CheckResult:
        """Grade a whole file. Everything around the hole must be the task's own text."""
        term = term_of(task, source)
        return CheckResult(Status.ALTERED_STATEMENT) if term is None else self.grade_term(task, term)

    def check_with_holes(
        self,
        source_text: str,
        project: AnttProject = BENCH_PROJECT,
        timeout: float = PROOFBENCH_TIMEOUT,
        max_info: int = 4,
    ) -> HoleReport:
        """Mode 2: goals and local contexts of a file with holes, and `antt info` at the first `max_info` of them."""
        with tempfile.TemporaryDirectory(prefix="svmini-") as name:
            folder = Path(name).resolve()
            project.write(folder, self.rattle_dir, source_text)
            exit_code, output = self._run([*HOLE_FLAGS, project.module], folder, timeout)
            goals = parse_goals(output)
            info = tuple(
                self._run(["info", f"{project.module}:{goal.line}:{goal.column}"], folder, timeout)[1]
                for goal in goals[:max_info]
            )
        return HoleReport(exit_code, output, goals, info)


# ---- the two ProofBench tracks


class ProofBenchTrack(str, Enum):
    STRICT_1PLUS1 = "strict_1plus1"  # one batch, the checker's logs for what failed, one patch
    CPU_SEARCH = "cpu_search"  # the checker may be asked while searching; reported apart from the first track


class ProtocolViolation(RuntimeError):
    """A step that the track does not allow."""


class ProofBenchSession:
    """One run over ProofBench under the rules of its track.

    STRICT_1PLUS1: prompts come from the four frozen masked views, the checker cannot be started before all answers
    of attempt 1 are handed in, and between the attempts only the logs of `feedback` are to be had.
    CPU_SEARCH: `search_check` may be called up to `max_checks` times per task, and there is one submission.
    """

    def __init__(self, track: ProofBenchTrack, bench: ProofBench, checker: AnttChecker, max_checks: int = 64) -> None:
        self.track = ProofBenchTrack(track)
        self.bench = bench
        self.max_checks = max_checks
        self.checks: Counter[str] = Counter()
        self.answers: dict[str, str] = {}
        self.attempts: list[dict[str, CheckResult]] = []
        self._may_run = False
        self.checker = checker.guarded(self._guard)

    def _guard(self) -> None:
        if not self._may_run:
            when = "before attempt 1 is submitted" if not self.attempts else "outside of grading"
            raise ProtocolViolation(f"{self.track.value}: the checker may not run {when}")

    def view(self, name: str) -> str:
        """A prompt source. The strict track knows the four masked views and nothing else."""
        if name not in MASKED_VIEWS:
            raise ProtocolViolation(f"{name} is not one of the frozen masked views {', '.join(MASKED_VIEWS)}")
        verify_view(name, self.bench.views[name], self.bench.freeze)
        return self.bench.views[name]

    def search_source(self, task_id: str) -> str:
        """CPU_SEARCH: the file above the task, with every earlier proof in place."""
        self._only_search("the unmasked source")
        return self.bench.tasks[task_id].source

    def _only_search(self, what: str) -> None:
        if self.track is not ProofBenchTrack.CPU_SEARCH:
            raise ProtocolViolation(f"{self.track.value} does not allow {what}")
        if self.attempts:
            raise ProtocolViolation("the answers are already submitted")

    def _count(self, task_id: str) -> HoleTask:
        task = HoleTask.from_proofbench(self.bench.tasks[task_id])
        if self.checks[task_id] >= self.max_checks:
            raise ProtocolViolation(f"{task_id}: all {self.max_checks} checks are used")
        self.checks[task_id] += 1
        return task

    def _allowed(self, run: Callable[[], object]):
        self._may_run = True
        try:
            return run()
        finally:
            self._may_run = False

    def search_check(self, task_id: str, term: str) -> CheckResult:
        """CPU_SEARCH: ask the checker about one candidate."""
        self._only_search("a check during the search")
        task = self._count(task_id)
        return self._allowed(lambda: self.checker.grade_term(task, term))

    def search_goals(self, task_id: str, term: str = "?") -> HoleReport:
        """CPU_SEARCH: the goals that are left with `term` in place. Counts as one check."""
        self._only_search("a look at the goal")
        task = self._count(task_id)
        return self._allowed(lambda: self.checker.check_with_holes(task.prefix + term + task.suffix, task.project))

    def _grade(self, task_ids: Iterable[str]) -> dict[str, CheckResult]:
        def run() -> dict[str, CheckResult]:
            return {
                key: self.checker.grade_term(HoleTask.from_proofbench(self.bench.tasks[key]), self.answers.get(key))
                for key in task_ids
            }

        return self._allowed(run)

    def submit(self, answers: Mapping[str, str]) -> dict[str, CheckResult]:
        """Attempt 1, all tasks at once. A task without an answer counts as failed."""
        if self.attempts:
            raise ProtocolViolation("attempt 1 is already submitted")
        if set(answers) - set(self.bench.tasks):
            raise ProtocolViolation("answers for unknown tasks")
        self.answers = dict(answers)
        self.attempts.append(self._grade(self.bench.tasks))
        return self.attempts[-1]

    def feedback(self) -> dict[str, str]:
        """The first 1600 characters of the checker's output for every task that failed attempt 1."""
        if self.track is not ProofBenchTrack.STRICT_1PLUS1 or len(self.attempts) != 1:
            raise ProtocolViolation("feedback is given once, after attempt 1 of the strict track")
        return {
            key: result.output[:MAX_FEEDBACK_CHARS] for key, result in self.attempts[0].items() if not result.accepted
        }

    def submit_repairs(self, patch: Mapping[str, str]) -> dict[str, CheckResult]:
        """Attempt 2: one new answer for exactly the tasks that failed."""
        failed = self.feedback()
        if set(patch) != set(failed):
            raise ProtocolViolation("the patch must cover precisely the unsuccessful tasks")
        self.answers |= patch
        self.attempts.append(self.attempts[0] | self._grade(patch))
        return self.attempts[-1]
