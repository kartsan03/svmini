"""Close the holes of an AnTT file with a local model and the checker: search over partial proofs.

For one hole the search asks the checker for the goal, asks the model for terms, and lets the checker decide about each:

* A term without holes that AnTT accepts closes the hole.
* A term that AnTT refuses goes back to the model with the first 1600 characters of the error, and with signatures from
  above the hole that the error points at and that the prompt had no room for.
* A term that leaves `?h1`, or `?h1` and `?h2`, open is a split. If AnTT accepts it with its holes, each of them is
  solved in the same way, one level deeper. If one cannot be solved, the search goes on with the next candidate.

Every candidate for an inner hole is checked in its place in the whole term, so what is learned of one hole (such as the
middle of `p ∙ q`) narrows the goals of the others. The last hole of a split is therefore graded as the complete, composed
proof: `antt check --no-cache`, no hole, no axiom. Nothing else counts as solved, and no run of the checker goes uncounted.

    from svmini.prover import HoleSearchProver, LlamaServerBackend
    HoleSearchProver(LlamaServerBackend("http://127.0.0.1:8080"), AnttChecker()).prove_file("Lib.antt")
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
import heapq
from itertools import count
import json
import os
from pathlib import Path
import re
import resource
import shutil
import sys
import threading
import time
from typing import Any, Protocol, TextIO
import urllib.error
import urllib.request

from svmini.antt_checker import (
    AnttChecker, AnttProject, CheckerUnavailable, CheckResult, Goal, HoleReport, HoleTask, Status, classify, goal_blocks,
    mentions_axioms, statement_is_unchanged, valid_block_term,
)
from svmini.constants import DEFAULT_MAX_LENGTH
from svmini.eval_engine import (
    THINKING_MODES, GeneratorBackend, OpenAICompatBackend, extract_proof_candidate, generate_with_budget, render_chat,
    write_atomically,
)
from svmini.extractor import (
    ANSWER_RULES, BARE_HOLE, INTERACTIVE_RULES, MAX_FEEDBACK_CHARS, ExtractedContext, ExtractorOptions, Message,
    blank_comments, build_interactive_messages, format_strict_repair_message, parse, tokenize,
)
from svmini.lemma_ranker import GoalView, LemmaRanker, focused_context
from svmini.library import Libraries, standalone_project
from svmini.masking import CONTROL_TOKENS

TRACE_SCHEMA = "svmini.prove_trace.v1"
MAX_GOAL_CHARS = 2500  # as in training
CHARS_PER_TOKEN = 2.2  # a whole prompt has 2.3 to 2.9, so this errs on the safe side
CONTEXT_SHARES = (1.0, 0.75, 0.5, 0.25, 0.125)  # of `context_tokens`, tried in turn until the prompt fits
ERROR_LEMMA_SHARE = 0.125  # signatures that a repair adds, as a share of the context's budget
Json = dict[str, Any]


# ---- backends


class ProverBackend(Protocol):
    """Raw answers to one conversation. The prover cleans them; think blocks and Markdown may stay in.

    A backend may also have `fits(messages) -> bool`. If it says no, the prover asks again with a smaller context.
    """

    def propose(self, messages: list[Message], *, n: int, temperature: float, seed: int) -> list[str]: ...


class CallableBackend:
    """Any function `(messages, n) -> answers`. For tests, and for models that are driven from elsewhere."""

    def __init__(self, function: Callable[[list[Message], int], Sequence[str]]) -> None:
        self.function = function

    def propose(self, messages: list[Message], *, n: int, temperature: float, seed: int) -> list[str]:
        return list(self.function(messages, n))


class TextBackend:
    """A generator of plain text, such as `eval_engine.VllmBackend`, behind the chat template of the model.

    `none` puts the empty think block of the no-think template before the answer. `think` lets the model reason for at most
    `think_budget` tokens, and then closes the block for it.
    """

    def __init__(
        self, generator: GeneratorBackend, *, thinking_mode: str = "none", think_budget: int = 256, answer_budget: int = 512,
        max_model_len: int = DEFAULT_MAX_LENGTH, top_p: float = 0.95,
    ) -> None:
        if thinking_mode not in THINKING_MODES:
            raise ValueError(f"thinking_mode must be one of {THINKING_MODES}, got {thinking_mode!r}")
        self.generator = generator
        self.options: Json = {"thinking_mode": thinking_mode, "think_budget": think_budget, "answer_budget": answer_budget}
        self.top_p = top_p
        self.room = max_model_len - answer_budget - (think_budget if thinking_mode == "think" else 0) - 16
        if self.room < 1:
            raise ValueError(f"no room for a prompt in {max_model_len} tokens beside the budgets for thinking and the answer")
        self._lock = threading.Lock()

    def fits(self, messages: list[Message]) -> bool:
        text = render_chat(messages)
        try:
            return self.generator.count_tokens(text) <= self.room
        except (AttributeError, KeyError, RuntimeError):  # not every server can count
            return len(text) / CHARS_PER_TOKEN <= self.room

    def _generate(self, generator: GeneratorBackend, messages: list[Message], n: int, temperature: float) -> list[str]:
        top_p = self.top_p if temperature > 0 else 1.0
        rows = generate_with_budget(
            generator, [render_chat(messages)], n=n, temperature=temperature, top_p=top_p, **self.options
        )
        return [generation.answer for generation in rows[0]]

    def propose(self, messages: list[Message], *, n: int, temperature: float, seed: int) -> list[str]:
        with self._lock:  # the seed belongs to the generator, and an engine in this process takes one call at a time
            self.generator.seed = seed
            return self._generate(self.generator, messages, n, temperature)


class LlamaServerBackend(TextBackend):
    """A `llama-server` with one GGUF file, or any server with `/v1/completions`. Needs no GPU and no network."""

    def __init__(
        self, api_base: str = "http://127.0.0.1:8080", model: str = "default", *, parallel: int = 1, timeout: float = 1800.0,
        retries: int = 2, **options: Any,
    ) -> None:
        self._connect = lambda seed: OpenAICompatBackend(
            api_base, model, seed=seed, parallel=parallel, timeout=timeout, retries=retries
        )
        super().__init__(self._connect(0), **options)

    def propose(self, messages: list[Message], *, n: int, temperature: float, seed: int) -> list[str]:
        return self._generate(self._connect(seed), messages, n, temperature)

    def wait_until_ready(self, timeout: float = 30.0) -> None:
        """Return once the server has loaded its model. It answers `/health` with 503 until then."""
        deadline = time.monotonic() + timeout
        while True:
            try:
                with urllib.request.urlopen(self.generator.root + "/health", timeout=5):
                    return
            except urllib.error.HTTPError as error:
                error.close()
                if error.code == 404:  # a server without this page, but there it is
                    return
                problem: Exception = error
            except (urllib.error.URLError, OSError) as error:
                problem = error
            if time.monotonic() >= deadline:
                raise ConnectionError(f"no model server at {self.generator.root}: {problem}")
            time.sleep(0.5)


# ---- terms with holes

_STRING = re.compile(r'"(?:[^"\\\n]|\\.)*"')


@dataclass(frozen=True)
class HoleSpan:
    start: int
    end: int
    name: str


def find_holes(text: str, numbered: bool = False) -> list[HoleSpan]:
    """The holes `?` and `?name` of a file or a term. AnTT reads `?1` as `_`, so that counts only with `numbered`."""
    code = _STRING.sub(lambda match: " " * len(match.group()), blank_comments(text))
    return [
        HoleSpan(token.start, token.end, token.text)
        for token in tokenize(code) if token.text.startswith("?") and (numbered or not token.text[1:].isdigit())
    ]


def name_holes(term: str, taken: Sequence[str] = ()) -> tuple[str, tuple[str, ...]]:
    """Give every hole of an answer a name of its own, `?h1`, `?h2`, …, that is not taken. `?` and `?1` are meant as holes."""
    spans = find_holes(term, numbered=True)
    free = (name for i in count(1) if (name := f"?h{i}") not in taken)
    names = tuple(next(free) for _ in spans)
    for span, name in reversed(list(zip(spans, names))):
        term = term[: span.start] + name + term[span.end :]
    return term, names


def _is_one_piece(term: str) -> bool:
    """Whether a term may stand as an argument without brackets around it."""
    if " " not in term:
        return True
    depth = 0
    tokens = tokenize(term)
    for i, token in enumerate(tokens):
        depth += (token.text == "(") - (token.text == ")")
        if depth == 0:
            return i == len(tokens) - 1 and tokens[0].text == "("
    return False


def fill(term: str, name: str, answer: str) -> str:
    """`term` with `answer` in the hole `name`, in brackets where it needs them. A term that is all hole takes it as it is."""
    span = next(span for span in find_holes(term) if span.name == name)
    before, after = term[: span.start], term[span.end :]
    bare = not (before.strip() or after.strip()) or _is_one_piece(answer) or (before.endswith("(") and after.startswith(")"))
    return before + (answer if bare else f"({answer})") + after


# ---- what the checker says

_REJECTED = re.compile(r"^\S+: \d+ declaration\(s\) admitted, (\d+) rejected, \d+ with holes", re.M)
_ERROR_KIND = re.compile(r"^\S+:\d+:\d+: ([A-Z]\w+):", re.M)
_COMPUTED = re.compile(r"\s{2,}\(computed: (.*?)\)(?=\s{2,}\(|$)", re.M)
_REPAIRABLE = (Status.REFUSED, Status.WITH_HOLES, Status.RESOURCE_LIMIT)  # the others say nothing about the term


def typechecks(report: HoleReport) -> bool:
    """Whether AnTT accepts everything but the open holes: exit code 0, nothing rejected, no axiom. Unclear means no."""
    summaries = _REJECTED.findall(report.output)
    return report.fits and len(summaries) == 1 and int(summaries[0]) == 0


def status_of(run: HoleReport | CheckResult, module: str) -> Status:
    """The verdict on one run. A file whose holes may stay open gets WITH_HOLES at best."""
    if isinstance(run, CheckResult):
        status = run.status
    elif typechecks(run):
        return Status.WITH_HOLES
    else:
        status = classify(run.exit_code, run.output, module)
        if status in (Status.ACCEPTED, Status.WITH_HOLES):
            status = Status.REFUSED
    # For an axiom AnTT ends with exit code 1 as well, but then it rejects no declaration: the term fits, and is no proof.
    if status is Status.REFUSED and mentions_axioms(run.output) and _REJECTED.findall(run.output) == ["0"]:
        return Status.WITH_AXIOMS
    return status


def goal_key(goal: Goal) -> str:
    """The same for two goals that ask the same: context and statement, computed as far as the checker shows it."""
    view = GoalView.read(goal.text)
    computed = _COMPUTED.search(goal.text)
    context = goal.text.rpartition("⊢")[0]
    return " ".join(f"{context} ⊢ {computed[1] if computed else view.statement}".split())


def stable_key(entry: tuple[Goal, str]) -> str | None:
    """`goal_key`, or None if the goal still depends on another hole: the same words may then ask for something else."""
    return None if "undetermined" in entry[1] else goal_key(entry[0])


def shown_goal(block: str, limit: int = MAX_GOAL_CHARS) -> str:
    """The checker's lines for one goal. Of a very long one the context is cut first, and the statement last."""
    if len(block) <= limit:
        return block
    head, _, rest = block.partition("\n")
    room = limit - len(head) - 8
    statement = "  " + rest[rest.rindex("⊢") :]
    if len(statement) >= room:
        return f"{head}\n    …\n{statement[:room]}"
    lines = rest[-room:].split("\n", 1)
    return f"{head}\n    …\n{lines[-1]}"


def feedback_of(output: str, status: Status) -> str:
    """What a repair is told: the errors without the goals of other holes, cut as in ProofBench."""
    text = output
    for _, block in goal_blocks(output):
        text = text.replace(block + "\n", "", 1)
    return text.strip()[:MAX_FEEDBACK_CHARS] or f"status: {status.value}"


def without_control_tokens(text: str) -> str:
    """`<|im_end|>` as `[im_end]`: it can still be read, but it ends no turn. No other token can come about by that."""
    for token in CONTROL_TOKENS:
        text = text.replace(token, f"[{token[2:-2]}]")
    return text


def error_kind(error: str) -> str:
    found = _ERROR_KIND.search(error)
    return found[1] if found else error.removeprefix("status: ").split("\n")[0][:60]


# ---- one hole


@dataclass(frozen=True)
class SearchConfig:
    max_checks: int = 64  # runs of `antt` for one hole of the file, whatever they are for
    max_depth: int = 3  # how many splits may stand inside each other
    max_subholes: int = 2
    candidates_per_expand: int = 4  # answers per round: one half closes the goal, the other splits it
    repair_attempts: int = 2  # how often in a row one refused answer goes back
    timeout_s: float = 20.0  # for one run of `antt`
    max_rounds: int = 3  # for the hole of the file; an inner hole gets one round
    temperature: float = 0.7  # of all answers but the first of each kind
    context_tokens: int = 4096
    seed: int = 0

    def __post_init__(self) -> None:
        if min(self.max_checks, self.candidates_per_expand, self.max_rounds, self.context_tokens) < 1 or self.timeout_s <= 0:
            raise ValueError("max_checks, candidates_per_expand, max_rounds, context_tokens and timeout_s must be positive")
        if min(self.max_depth, self.max_subholes, self.repair_attempts) < 0:
            raise ValueError("max_depth, max_subholes and repair_attempts must not be negative")


@dataclass
class HoleResult:
    task_id: str
    solved: bool
    proof: str | None
    reason: str  # `verified`, `closed` if other holes of the file are still open, or why there is no proof
    goal: str
    antt_checks_used: int
    model_calls: int
    solved_via_decomposition: bool
    max_depth_reached: int
    elapsed_s: float
    peak_rss_mb: float
    trace: list[Json] = field(default_factory=list, repr=False)


class _BudgetSpent(Exception):
    pass


@dataclass(frozen=True)
class _State:
    """A term for the hole of the file, with what the checker says of each hole that is still open in it."""

    term: str
    goals: Mapping[str, tuple[Goal, str]]
    split: bool = False


@dataclass(frozen=True)
class _Ask:
    split: bool
    n: int
    temperature: float
    attempt: tuple[str, str] | None = None  # for a repair: the refused term, and what AnTT said of it
    level: int = 0  # how many repairs led here


@dataclass(frozen=True)
class _Try:
    term: str
    holes: tuple[str, ...]
    split: bool
    level: int


@dataclass(frozen=True)
class _Branch:
    state: _State
    holes: tuple[str, ...]


@dataclass(frozen=True)
class _NextRound:
    number: int


Progress = Callable[[Json], None]


class _Search:
    """The search for one hole of a file. Used once."""

    def __init__(self, prover: HoleSearchProver, task: HoleTask) -> None:
        self.backend, self.checker, self.config = prover.backend, prover.checker, prover.config
        self.progress = prover.progress
        self.server_pid = prover.server_pid
        self.checks = self.model_calls = self.deepest = 0
        self.trace: list[Json] = []
        self.began = time.monotonic()
        self.graded: set[str] = set()  # whole terms that the checker has seen
        self.refused: set[tuple[str, str]] = set()  # goal and answer
        self.dead: dict[str, int] = {}  # goals that were given up, with the depth at which they were
        self.cut_short = 0  # how often a hole used up its share of the checks with something left to try
        self.contexts: dict[tuple[str, int], ExtractedContext] = {}
        self._serial = count()
        self._use(task)

    def _use(self, task: HoleTask) -> None:
        self.task = replace(task, timeout=self.config.timeout_s)
        self.ranker = LemmaRanker(task.prefix)
        self.outside = {span.name for text in (task.prefix, task.suffix) for span in find_holes(text)}
        before = task.prefix.rstrip()
        self.fills_the_clause = before.endswith("=") and not task.suffix.partition("\n")[0].strip()
        # AnTT shows no goal for a bare `name = ?`. The model was trained on `?h` there, and on `?` elsewhere.
        clause = before.removesuffix("=").rsplit("\n", 1)[-1].strip()
        target = self.ranker.target.name if self.ranker.target else ""
        self.root = BARE_HOLE if self.fills_the_clause and clause == target else "?"
        self.in_a_proof = bool(self.ranker.target and self.ranker.target.clauses)

    # -- counting and reporting

    def _emit(self, event: str, **fields: Any) -> None:
        row = {"event": event, "t": round(time.monotonic() - self.began, 3), "checks": self.checks} | fields
        self.trace.append(row)
        if self.progress is not None:
            self.progress(row)

    def _spend(self) -> None:
        if self.checks >= self.config.max_checks:
            raise _BudgetSpent
        self.checks += 1

    def _look(self, term: str) -> HoleReport:
        self._spend()
        source = self.task.prefix + term + self.task.suffix
        return self.checker.check_with_holes(source, self.task.project, self.task.timeout, max_info=0)

    def _grade(self, term: str) -> CheckResult:
        self._spend()
        return self.checker.grade_term(self.task, term)

    def _goals(self, report: HoleReport, term: str) -> dict[str, tuple[Goal, str]]:
        """The checker's lines for each hole of `term`. Holes elsewhere in the file may have the same names."""
        blocks = goal_blocks(report.output)
        found = {}
        for span in find_holes(term):
            above = self.task.prefix + term[: span.start]
            place = (above.count("\n") + 1, len(above) - above.rfind("\n"))
            same = [entry for entry in blocks if entry[0].hole == span.name]
            here = [entry for entry in same if (entry[0].line, entry[0].column) == place]
            if here or len(same) == 1:
                found[span.name] = (here or same)[0]
        return found

    # -- the model

    def _messages(self, state: _State, name: str, ask: _Ask) -> list[Message]:
        """The question with the largest context that the backend has room for."""
        fits = getattr(self.backend, "fits", None)
        for share in CONTEXT_SHARES:
            messages = self._question(state, name, ask, int(self.config.context_tokens * share))
            if fits is None or fits(messages):
                return messages
        raise ValueError("a prompt does not fit into the model's window even with the smallest context")

    def _question(self, state: _State, name: str, ask: _Ask, tokens: int) -> list[Message]:
        goal, block = state.goals[name]
        if (goal.text, tokens) not in self.contexts:
            options = ExtractorOptions(max_tokens=tokens)
            self.contexts[goal.text, tokens] = focused_context(self.task.prefix, goal.text, options)
        context = self.contexts[goal.text, tokens]
        left, _, closers = context.target.rpartition("?")
        opened = replace(context, target=left + state.term + closers, hole=name)
        messages = build_interactive_messages(opened, shown_goal(block), split=ask.split)
        if ask.attempt is not None:
            term, error = ask.attempt
            rules = INTERACTIVE_RULES.replace("`?`", f"`{name}`")
            lemmas = self.ranker.for_error(error, goal.text, context.render(), max_tokens=int(tokens * ERROR_LEMMA_SHARE))
            repair = format_strict_repair_message(error, lemmas).replace(ANSWER_RULES, rules)
            messages += [{"role": "assistant", "content": term}, {"role": "user", "content": repair}]
        # Terms of the model stand in the target, in the goal and in the errors. The trace keeps them as they are.
        return [message | {"content": without_control_tokens(message["content"])} for message in messages]

    def _answers(self, messages: list[Message], ask: _Ask) -> list[str]:
        if self.checks >= self.config.max_checks:
            raise _BudgetSpent  # no answer could be checked any more
        seed = self.config.seed + 1000 * self.model_calls
        self.model_calls += 1
        return self.backend.propose(messages, n=ask.n, temperature=ask.temperature, seed=seed)

    def _screen(self, raw: str, state: _State, name: str, depth: int) -> tuple[str, tuple[str, ...]] | None:
        """The term in an answer and its holes, or None if no run of the checker should be spent on it."""
        candidate = extract_proof_candidate(raw, "block" if self.task.valid_term is valid_block_term else "proofbench")
        others = [hole for hole in state.goals if hole != name]
        term, holes = name_holes(candidate.term, [*others, *self.outside])
        whole = self._whole(state, name, term) if term else ""
        # What the rules say of holes is decided here, so they see names instead.
        without = {text: re.sub(r"\?(?=h\d)", "_", text) for text in (term, whole)}
        problem = (
            "empty" if not term
            else "misused_first_of" if candidate.had_misused_first_of
            else "bare_hole" if holes and term.strip("() ") in holes
            else "too_many_holes" if len(holes) > self.config.max_subholes
            else "too_deep" if holes and depth >= self.config.max_depth
            else "forbidden_term" if not valid_block_term(without[term]) or not self.task.valid_term(without[whole])
            # On lines of its own a term could declare something, and a look at a file with holes would not object.
            else "altered_statement" if "\n" in whole and not statement_is_unchanged(self.task, whole)
            else "duplicate" if whole in self.graded or (stable_key(state.goals[name]), term) in self.refused
            else ""
        )
        if problem:
            self._emit("rejected", depth=depth, hole=name, reason=problem, term=term[:MAX_FEEDBACK_CHARS])
            return None
        self.graded.add(whole)
        return term, holes

    def _whole(self, state: _State, name: str, term: str) -> str:
        whole = fill(state.term, name, term)
        # A hole that is only a part of its clause: `ap suc ?` with `p ∙ q` needs brackets as well.
        return whole if state.term != name or self.fills_the_clause or _is_one_piece(term) else f"({whole})"

    # -- the search

    def _plan(self, queue: list, number: int, depth: int) -> None:
        """One round of questions. Cheap steps go first: a question is asked only once everything before it has failed."""
        config = self.config
        splits = config.candidates_per_expand // 2 if depth < config.max_depth and config.max_subholes else 0
        warmth = config.temperature + 0.15 * number
        for split, amount, priority in ((False, config.candidates_per_expand - splits, 0.0), (True, splits, 0.4)):
            sampled = amount
            if amount and number == 0:  # the likeliest answer is asked for once
                self._push(queue, priority, _Ask(split, 1, 0.0))
                sampled -= 1
            if sampled:
                self._push(queue, number + priority + 0.1, _Ask(split, sampled, warmth))
        rounds = config.max_rounds if depth == 0 else 1
        if number + 1 < rounds:
            self._push(queue, number + 0.99, _NextRound(number + 1))

    def _push(self, queue: list, priority: float, step: object) -> None:
        """An answer that is there is checked before the next question of the same rank: the model costs far more."""
        heapq.heappush(queue, (priority, not isinstance(step, _Try), next(self._serial), step))

    def _close(self, state: _State, name: str, depth: int, above: frozenset[str], allowance: int) -> Iterator[_State]:
        """Every way that is found to close one hole of `state`, best first. Each is confirmed by the checker."""
        key = goal_key(state.goals[name][0])
        if key in above or self.dead.get(key, depth + 1) <= depth:
            self._emit("skipped", depth=depth, hole=name, reason="repeats_a_goal_above" if key in above else "given_up_before")
            return
        self.deepest = max(self.deepest, depth)
        queue: list[tuple[float, bool, int, Any]] = []
        self._plan(queue, 0, depth)
        spent, closed, cut_short = 0, False, self.cut_short
        while queue and spent < allowance:
            priority, _, _, step = heapq.heappop(queue)
            mark = self.checks
            if isinstance(step, _NextRound):
                self._plan(queue, step.number, depth)
            elif isinstance(step, _Ask):
                self._ask(queue, priority, step, state, name, depth)
            elif isinstance(step, _Try):
                found = self._try(queue, priority, step, state, name, depth, above | {key})
                if found is not None:
                    closed = True
                    spent += self.checks - mark
                    yield found
                    mark = self.checks  # what was used in the meantime is not this hole's
            else:
                share = max(self.config.candidates_per_expand, (allowance - spent) // 2) // len(step.holes)
                for found in self._close_all(step.state, step.holes, depth + 1, above | {key}, max(1, share)):
                    closed = True
                    spent += self.checks - mark
                    yield found
                    mark = self.checks
                self._emit("backtrack", depth=depth, hole=name, holes=list(step.holes))
            spent += self.checks - mark
        self.cut_short += bool(queue)
        # Only a goal for which everything was tried is dead, and so was everything for the holes inside it.
        if not closed and not queue and self.cut_short == cut_short and stable_key(state.goals[name]):
            self.dead[key] = min(depth, self.dead.get(key, depth))

    def _close_all(
        self, state: _State, holes: Sequence[str], depth: int, above: frozenset[str], allowance: int
    ) -> Iterator[_State]:
        """Every way to close all of `holes`, one after the other. If a later one fails, the earlier ones are tried anew."""
        if not holes:
            yield state
            return
        name, rest = holes[0], holes[1:]
        before = {other: goal_key(state.goals[other][0]) for other in rest}
        place = {"depth": depth, "hole": name, "last": not rest}
        self._emit("subhole", goal=GoalView.read(state.goals[name][0].text).statement, **place)
        ever = False
        for closed in self._close(state, name, depth, above, allowance):
            ever = True
            self._emit("subhole_closed", term=closed.term, **place)
            solved = False
            for done in self._close_all(closed, rest, depth, above, allowance):
                solved = True
                yield done
            # A goal that does not depend on this hole fails again, whatever stands here.
            if not solved and any(before[other] == goal_key(closed.goals[other][0]) and before[other] in self.dead for other in rest):
                return
        if not ever:
            self._emit("subhole_failed", **place)

    def _ask(self, queue: list, priority: float, step: _Ask, state: _State, name: str, depth: int) -> None:
        answers = self._answers(self._messages(state, name, step), step)
        self._emit("asked", depth=depth, hole=name, split=step.split, repair=step.level, answers=len(answers))
        for raw in answers:
            screened = self._screen(raw, state, name, depth)
            if screened is not None:
                self._push(queue, priority, _Try(*screened, step.split, step.level))

    def _try(
        self, queue: list, priority: float, step: _Try, state: _State, name: str, depth: int, above: frozenset[str]
    ) -> _State | None:
        """Let the checker decide about one answer. Gives the new state if that closes the hole."""
        whole = self._whole(state, name, step.term)
        still_open = [*(hole for hole in state.goals if hole != name), *step.holes]
        place: Json = {"depth": depth, "hole": name, "term": step.term, "repair": step.level}
        if still_open or self.outside:
            report = self._look(whole)
            goals = self._goals(report, whole)
            output = report.output
            status = status_of(report, self.task.project.module)
            if status is Status.WITH_HOLES and set(goals) == set(still_open):
                following = _State(whole, goals, state.split or bool(step.holes))
                if not step.holes:
                    self._emit("closed", **place)
                    return following
                if any(goal_key(goals[hole][0]) in above for hole in step.holes):
                    self._emit("rejected", reason="no_progress", **place)
                    return None
                self._emit("decompose", holes=list(step.holes), **place)
                size = sum(len(GoalView.read(goals[hole][0].text).statement) for hole in step.holes)
                share = min(1.0, size / (4 * len(GoalView.read(state.goals[name][0].text).statement) + 1))
                self._push(queue, priority + 0.01 + 0.05 * share, _Branch(following, self._in_order(following, step.holes)))
                return None
        else:
            result = self._grade(whole)
            status, output = status_of(result, self.task.project.module), result.output
            if result.accepted:
                self._emit("closed", **place)
                return _State(whole, {}, state.split)
        error = feedback_of(output, status)
        if stable_key(state.goals[name]):
            self.refused.add((stable_key(state.goals[name]), step.term))
        self._emit("refused", status=status.value, error=error, holes=list(step.holes), **place)
        if not step.holes and step.level < self.config.repair_attempts and status in _REPAIRABLE:
            warmth = self.config.temperature if step.level else 0.0
            again = _Ask(step.split, 1, warmth, (step.term, error), step.level + 1)
            self._push(queue, int(priority) + 0.2 + 0.05 * step.level, again)
        return None

    @staticmethod
    def _in_order(state: _State, holes: Sequence[str]) -> tuple[str, ...]:
        """First the holes with a goal that stands, or that decide what another goal is. The others wait for them."""

        def waits(name: str) -> bool:
            block = state.goals[name][1]
            return "undetermined" in block and "waits for this hole" not in block

        return tuple(sorted(holes, key=waits))

    def _open(self, fallback: HoleTask | None) -> tuple[_State | None, str]:
        """The goal of the hole, or why there is none."""
        if not self.in_a_proof:
            return None, "the hole does not stand in the body of a definition"
        error = ""
        for task in (self.task, fallback):
            if task is None:
                break
            if task is not self.task:
                self._use(task)
            report = self._look(self.root)
            goals = self._goals(report, self.root)
            if typechecks(report) and goals:
                return _State(self.root, goals), ""
            error = feedback_of(report.output, status_of(report, self.task.project.module))
            self._emit("no_goal", error=error)
        return None, f"the checker shows no goal: {error}"

    def run(self, fallback: HoleTask | None = None) -> HoleResult:
        """`fallback` is the same hole with more of the file around it, for a file that needs what stands below."""
        goal, found = "", None
        try:
            start, reason = self._open(fallback)
            if start is not None:
                goal = start.goals[self.root][0].text
                self._emit("goal", goal=GoalView.read(goal).statement, text=goal)
                found = next(self._close(start, self.root, 0, frozenset(), self.config.max_checks), None)
                reason = "no candidate was accepted" if found is None else "closed" if self.outside else "verified"
        except _BudgetSpent:
            reason = f"all {self.config.max_checks} checks are used"
        totals: Json = {
            "solved": found is not None, "reason": reason, "elapsed_s": round(time.monotonic() - self.began, 3),
            "peak_rss_mb": peak_rss_mb(self.server_pid),
        }
        self._emit("hole_done", with_server=self.server_pid is not None, **totals)
        return HoleResult(
            task_id=self.task.task_id, proof=found.term if found else None, goal=goal, antt_checks_used=self.checks,
            model_calls=self.model_calls, solved_via_decomposition=bool(found and found.split),
            max_depth_reached=self.deepest, trace=self.trace, **totals,
        )


# ---- files


@dataclass
class FileResult:
    file: str
    verified: bool  # the whole file: `antt check --no-cache`, no hole, no axiom
    status: str  # of the last check of the whole file, or `with_holes` if a hole is left
    holes: list[HoleResult]
    text: str  # the file with every proof that was found
    antt_checks_used: int
    model_calls: int
    elapsed_s: float
    peak_rss_mb: float
    peak_rss_includes_server: bool
    error: str = ""

    def to_json(self) -> Json:
        return {"schema": TRACE_SCHEMA} | {key: value for key, value in asdict(self).items() if key != "text"}


class HoleSearchProver:
    def __init__(
        self,
        backend: ProverBackend,
        checker: AnttChecker,
        config: SearchConfig = SearchConfig(),
        progress: Progress | None = None,
        server_pid: int | None = None,
    ) -> None:
        """`checker` needs `grade_term` and `check_with_holes` of `AnttChecker`. `server_pid` is counted in the memory."""
        self.backend, self.checker, self.config = backend, checker, config
        self.progress = progress
        self.server_pid = server_pid
        peak_rss_mb(server_pid)  # a wrong id is an error now, and not after the first hole

    def solve(self, task: HoleTask, fallback: HoleTask | None = None) -> HoleResult:
        """Search a proof for one hole. An error of the backend or a missing checker is raised, and never a failed search."""
        return _Search(self, task).run(fallback)

    def _report(self, event: str, **fields: Any) -> None:
        if self.progress is not None:
            self.progress({"event": event} | fields)

    def prove_text(self, text: str, project: AnttProject, name: str = "Lib.antt") -> FileResult:
        """Solve the holes from top to bottom, each with the proofs above it in place, and check the whole file."""
        began = time.monotonic()
        total, results = len(find_holes(text)), []
        while len(results) < total:
            left_open = sum(not result.solved for result in results)
            hole = find_holes(text)[left_open]
            near, whole = hole_tasks(text, hole, project)
            line = text.count("\n", 0, hole.start) + 1
            self._report("hole", index=len(results) + 1, total=total, name=near.task_id, line=line)
            result = self.solve(near, whole if whole != near else None)
            results.append(result)
            if result.proof is not None:
                text = text[: hole.start] + result.proof + text[hole.end :]
        checks, status, error = sum(result.antt_checks_used for result in results), Status.WITH_HOLES, ""
        if all(result.solved for result in results):
            checks += 1
            check = self.checker.check_source(text, project, max(PROJECT_TIMEOUT, self.config.timeout_s))
            status, error = check.status, "" if check.accepted else feedback_of(check.output, check.status)
        done = FileResult(
            file=name, verified=status is Status.ACCEPTED, status=status.value, holes=results, text=text, antt_checks_used=checks,
            model_calls=sum(result.model_calls for result in results), elapsed_s=round(time.monotonic() - began, 3),
            peak_rss_mb=peak_rss_mb(self.server_pid), peak_rss_includes_server=self.server_pid is not None, error=error,
        )
        self._report(
            "file_done", file=name, verified=done.verified, status=done.status, solved=sum(result.solved for result in results),
            total=total, checks=checks, elapsed_s=done.elapsed_s, peak_rss_mb=done.peak_rss_mb,
            with_server=done.peak_rss_includes_server, error=error,
        )
        return done

    def prove_file(
        self, path: Path | str, out: Path | str | None = None, trace: Path | str | None = None, project: AnttProject | None = None
    ) -> FileResult:
        """`out` gets the file with every proof that was found, `trace` every step of the search. `path` stays as it is."""
        path = Path(path)
        text = path.read_text(encoding="utf-8")
        project = project or project_of(path, text, getattr(self.checker, "rattle_dir", None))
        result = self.prove_text(text, project, path.name)
        if out is not None:
            write_atomically(Path(out), result.text)
        if trace is not None:
            rows = result.to_json() | {"config": asdict(self.config)}
            write_atomically(Path(trace), json.dumps(rows, indent=2, ensure_ascii=False) + "\n")
        return result


PROJECT_TIMEOUT = 120.0  # for the last check, which also covers what stands below the last hole


def hole_tasks(text: str, hole: HoleSpan, project: AnttProject) -> tuple[HoleTask, HoleTask]:
    """The hole with the file up to the end of its declaration, and with the whole file.

    The first is faster to check and does not mind an error further down. The second is for a file in which something
    above the hole names what is declared below it.
    """
    file = parse(text)
    line = text.count("\n", 0, hole.start)
    around = [item for item in file.walk() if item.start <= line < item.end and item.kind not in ("block", "header")]
    name = around[-1].name if around else ""
    end = file.offsets[around[0].end] - 1 if around else len(text)  # of a `mutual` block if the hole stands in one
    task_id, prefix = f"{name or 'hole'}:{line + 1}", text[: hole.start]
    near = HoleTask(task_id, prefix, text[hole.end : end].rstrip("\n") + "\n", project, valid_block_term)
    return near, replace(near, suffix=text[hole.end :])


def project_of(path: Path, text: str, rattle_dir: Path | None) -> AnttProject:
    """How `antt` has to be called for a file: as a module of its library in the Rattle checkout, or alone."""
    if rattle_dir is not None and path.resolve().is_relative_to(rattle_dir):
        libraries = Libraries(rattle_dir)
        place = path.resolve().relative_to(rattle_dir).as_posix()
        for folder in sorted(libraries.folders, key=len, reverse=True):
            if place.startswith(f"{folder}/src/"):
                return libraries.project(folder, place.removeprefix(f"{folder}/"))
    file = parse(text)
    project = standalone_project(file)
    if project is None:
        raise ValueError(
            f"{path.name} imports more than AnTT's own libraries (std, native, solver, reals), so `antt` cannot check it alone"
        )
    imports = " ".join(file.source(item.start, item.end) for item in file.walk() if item.kind == "import")
    if rattle_dir is None and not re.search(r"\b(?:std|native|solver|reals)\b", imports):
        return AnttProject(project.name)  # needs no checkout
    return project


# ---- memory


def peak_rss_mb(server_pid: int | None = None) -> float:
    """The most memory that this process so far held, with its largest `antt` run and the model server, if its id is known."""
    unit = 1 if sys.platform == "darwin" else 1024  # bytes there, KiB on Linux
    total = sum(resource.getrusage(who).ru_maxrss * unit for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
    if server_pid is not None:
        found = re.search(r"^VmHWM:\s+(\d+) kB", Path(f"/proc/{server_pid}/status").read_text(encoding="utf-8"), re.M)
        total += int(found[1]) * 1024 if found else 0
    return round(total / 2**20, 1)


# ---- the terminal


class TerminalProgress:
    """Prints the search as a tree while it runs. With `verbose` also what the checker refused."""

    COLORS = {"green": "32", "red": "31", "cyan": "36", "dim": "2", "bold": "1"}

    def __init__(self, stream: TextIO | None = None, color: bool | None = None, verbose: bool = False) -> None:
        self.stream = stream or sys.stdout
        self.live = bool(getattr(self.stream, "isatty", lambda: False)())
        self.color = self.live and not os.environ.get("NO_COLOR") if color is None else color
        self.verbose = verbose
        self.waiting: list[tuple[int, str]] = []  # goals of inner holes, which are shown once something happens in them
        self.answer = (0, "", "")  # the last answer that closed a hole: depth, hole, term

    def __call__(self, row: Json) -> None:
        handler = getattr(self, "_on_" + row["event"], None)
        if handler is not None:
            handler(row)

    # -- lines

    def _paint(self, text: str, color: str) -> str:
        return f"\x1b[{self.COLORS[color]}m{text}\x1b[0m" if self.color else text

    def _write(self, parts: Sequence[tuple[str, str]], end: str = "\n") -> None:
        """Print one line. In a terminal it is cut to the width, so that the tree keeps its shape."""
        room = shutil.get_terminal_size().columns - 1 if self.live else sys.maxsize
        line = []
        for text, color in parts:
            text = re.sub(r"\s*\n\s*", " ", text)  # a term may have several lines
            if len(text) > room:
                text = text[: max(0, room - 1)] + "…" * (room > 0)
            room -= len(text)
            line.append(self._paint(text, color) if color and text else text)
        clear = "\r\x1b[2K" if self.live else ""
        self.stream.write(clear + "".join(line) + end)
        self.stream.flush()

    def _status(self, text: str) -> None:
        """A line that the next one replaces. Only a terminal shows it."""
        if self.live:
            self._write([("… " + text, "dim")], end="")

    def _branch(self, level: int, parts: Sequence[tuple[str, str]], last: bool = False) -> None:
        for above, goal in self.waiting:
            if above < level:
                self._write([("│  " * above + "├─ ", "dim"), (goal, "cyan")])
        self.waiting = []
        self._write([("│  " * level + ("└─ " if last else "├─ "), "dim"), *parts])

    @staticmethod
    def _cost(row: Json) -> str:
        memory = f"{row['peak_rss_mb'] / 1024:.1f} GB RAM" + ("" if row["with_server"] else " without the model server")
        return f" · {row['checks']} checks · {row['elapsed_s']:.1f}s · {memory}"

    # -- events

    def _on_hole(self, row: Json) -> None:
        self.waiting = []
        self._write([(f"[hole {row['index']}/{row['total']}]", "bold"), (f" {row['name']}", "")])

    def _on_goal(self, row: Json) -> None:
        self._write([("goal ", ""), (f"⊢ {row['goal']}", "cyan")])
        self._status("asking the model")

    def _on_asked(self, row: Json) -> None:
        self._status("checking")

    def _on_decompose(self, row: Json) -> None:
        holes = ", ".join(row["holes"])
        self._branch(2 * row["depth"], [(f"decompose -> {holes} (typechecked)", ""), (f"  {row['term']}", "dim")])

    # What happens in a hole `d` splits deep stands at level 2d, and the hole itself one level above that.

    def _on_subhole(self, row: Json) -> None:
        self.waiting = [entry for entry in self.waiting if entry[0] < 2 * row["depth"] - 1]
        self.waiting.append((2 * row["depth"] - 1, f"{row['hole']} ⊢ {row['goal']}"))
        self._status(f"{row['hole']} ⊢ {row['goal']}")

    def _on_subhole_closed(self, row: Json) -> None:
        depth, hole, term = self.answer
        shown = f"  {term}" if (depth, hole) == (row["depth"], row["hole"]) else ""  # else a split closed it
        self._branch(2 * row["depth"] - 1, [(row["hole"] + " ", ""), ("✓", "green"), (shown, "dim")], row["last"])

    def _on_subhole_failed(self, row: Json) -> None:
        self._branch(2 * row["depth"] - 1, [(row["hole"] + " ", ""), ("✗", "red")], row["last"])

    def _on_backtrack(self, row: Json) -> None:
        self._branch(2 * row["depth"], [("backtrack", "dim")])

    def _on_refused(self, row: Json) -> None:
        kind = error_kind(row["error"])
        if self.verbose:
            self._branch(2 * row["depth"], [("✗ ", "red"), (row["term"], ""), (f" · {kind}", "dim")])
        else:
            self._status(f"refused: {kind}")

    def _on_closed(self, row: Json) -> None:
        self.answer = (row["depth"], row["hole"], row["term"])
        if row["repair"]:
            self._branch(2 * row["depth"], [("repaired after the checker's error", ""), (f"  {row['term']}", "dim")])

    def _on_no_goal(self, row: Json) -> None:
        self._write([("the checker shows no goal: ", "red"), (row["error"].split("\n")[0], "")])

    def _on_hole_done(self, row: Json) -> None:
        self.waiting = []
        if row["solved"]:
            what = "verified (0 holes, --no-cache, 0 axioms)" if row["reason"] == "verified" else "closed (other holes are open)"
            parts = [("✓ ", "green"), (what, "green")]
        else:
            parts = [("✗ ", "red"), (row["reason"].split("\n")[0], "red")]
        self._branch(0, [*parts, (self._cost(row), "dim")], last=True)

    def _on_file_done(self, row: Json) -> None:
        count = f"{row['file']}: {row['solved']}/{row['total']} holes closed"
        if row["verified"]:
            parts = [("✓ ", "green"), (f"{count}, file verified (0 holes, --no-cache, 0 axioms)", "green")]
        else:
            parts = [("✗ ", "red"), (f"{count}, file not verified ({row['status']})", "red")]
        self._write([*parts, (self._cost(row), "dim")])
        if row["error"]:
            self._write([(row["error"].split("\n")[0], "")])


# ---- the command


def add_search_arguments(parser: argparse.ArgumentParser) -> None:
    """Options that `svmini prove` and the evaluation of the search share."""
    defaults = SearchConfig()
    parser.add_argument("--api-base", default="http://127.0.0.1:8080", help="a running llama-server (default: %(default)s)")
    parser.add_argument("--model", default="default", help="the model's name on the server")
    parser.add_argument("--thinking-mode", choices=THINKING_MODES, default="none")
    parser.add_argument("--think-budget", type=int, default=256, help="tokens, after which the think block is closed")
    parser.add_argument("--answer-budget", type=int, default=512)
    parser.add_argument("--max-model-len", type=int, default=DEFAULT_MAX_LENGTH, help="the model's window (default: %(default)s)")
    parser.add_argument("--max-checks", type=int, default=defaults.max_checks, help="runs of antt per hole (default: %(default)s)")
    parser.add_argument("--max-depth", type=int, default=defaults.max_depth)
    parser.add_argument("--max-subholes", type=int, default=defaults.max_subholes)
    parser.add_argument("--candidates", type=int, default=defaults.candidates_per_expand, help="answers per round and hole")
    parser.add_argument("--repair-attempts", type=int, default=defaults.repair_attempts)
    parser.add_argument("--timeout", type=float, default=defaults.timeout_s, help="seconds for one run of antt")
    parser.add_argument("--max-rounds", type=int, default=defaults.max_rounds)
    parser.add_argument("--temperature", type=float, default=defaults.temperature)
    parser.add_argument("--context-tokens", type=int, default=defaults.context_tokens)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--server-pid", type=int, default=None, help="count the memory of this local model server as well")
    for flag, variable in (("--antt-bin", "SVMINI_ANTT_BIN"), ("--rattle-dir", "SVMINI_RATTLE_DIR")):
        value = os.environ.get(variable)
        parser.add_argument(flag, type=Path, default=Path(value) if value else None, help=f"default: ${variable}")


def search_config(args: argparse.Namespace) -> SearchConfig:
    return SearchConfig(
        max_checks=args.max_checks, max_depth=args.max_depth, max_subholes=args.max_subholes, candidates_per_expand=args.candidates,
        repair_attempts=args.repair_attempts, timeout_s=args.timeout, max_rounds=args.max_rounds, temperature=args.temperature,
        context_tokens=args.context_tokens, seed=args.seed,
    )


def generation_options(args: argparse.Namespace) -> Json:
    names = ("thinking_mode", "think_budget", "answer_budget", "max_model_len")
    return {name: getattr(args, name) for name in names}


def main_prove(argv: Sequence[str] | None = None) -> int:
    """`svmini prove FILE`: 0 if the whole file is verified, 1 if not, 2 if the search could not run."""
    parser = argparse.ArgumentParser(prog="svmini prove", description="Close the holes of an AnTT file with local proof search.")
    parser.add_argument("file", type=Path)
    parser.add_argument("--out", type=Path, default=None, help="write the file with its proofs here (FILE itself is not changed)")
    parser.add_argument("--trace", type=Path, default=None, help="write every step of the search here, as JSON")
    parser.add_argument("--no-color", action="store_true")
    parser.add_argument("--verbose", action="store_true", help="also show what the checker refused")
    add_search_arguments(parser)
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    progress = TerminalProgress(color=False if args.no_color else None, verbose=args.verbose)
    try:
        backend = LlamaServerBackend(args.api_base, args.model, **generation_options(args))
        prover = HoleSearchProver(backend, AnttChecker(args.antt_bin, args.rattle_dir), search_config(args), progress, args.server_pid)
        backend.wait_until_ready()
        result = prover.prove_file(args.file, args.out, args.trace)
    except (OSError, ValueError, RuntimeError, CheckerUnavailable) as error:
        print(f"svmini prove: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    if args.out is None:
        for hole in result.holes:
            if hole.proof is not None:
                print(f"\n{hole.task_id}\n{hole.proof}")
    return 0 if result.verified else 1


if __name__ == "__main__":
    raise SystemExit(main_prove())
