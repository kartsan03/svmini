"""Expert iteration on checked proofs: the problems of the S3 pool, and what the answers of one round teach.

In a round the model answers each problem several times, and AnTT says which answers hold. That gives three kinds of data:

* `select_ei_examples`: the shortest accepted proofs, under the very prompt that they answered.
* `harvest_error_fix_pairs`: a refused answer, AnTT's words about it, and an accepted proof. The refused turn has
  `"supervise": false`: it is read and never learnt.
* `harvest_dpo_pairs`: an accepted and a refused answer to one prompt, for a short preference round at the end.

No problem comes near a frozen benchmark task, and no prompt shows the proof of one. `should_stop_s3` and `keep_dpo` decide
from the scores on `dev_150` when to stop.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from fractions import Fraction
from itertools import islice
from pathlib import Path
import re
from typing import Any

from svmini.antt_checker import AnttChecker, HoleTask, Status, goal_blocks
from svmini.benchmarks import TASK_SCHEMA, hole_task, prompt_source, task_source
from svmini.constants import DEFAULT_MAX_LENGTH
from svmini.corpus import MAX_GOAL_CHARS, SEED, SHARES, mixed, ordered, plain_text
from svmini.eval_engine import (
    CONTEXT_SIZES, RULES, feedback_of, has_misused_first_of, load_frozen, render_chat, repair_messages, truncate_feedback,
)
from svmini.extractor import (
    BARE_HOLE, ExtractorOptions, Message, blank_comments, build_interactive_messages, build_strict_messages, extract_context,
    tokenize,
)
from svmini.leakage import ForbiddenIndex, audit_training_records
from svmini.library import names_an_axiom
from svmini.masking import CONTROL_TOKENS, MaskingError, tokenize_conversation

MODES = ("strict", "interactive")
MAX_PER_PROBLEM = 2
MAX_THINK_CHARS = 1200
REPAIR_RESERVE = 1500  # tokens for a refused answer, AnTT's words about it, and the rules of the retry

Json = dict[str, Any]


# ---- the gate


class PoolError(ValueError):
    """A problem that may not be trained on, or a record that is none of the pool's."""


class PromptTooLong(PoolError):
    """A fair problem whose smallest prompt leaves no room for an answer."""


def frozen_index(rattle_dir: Path | str, proofbench_dir: Path | str, rat_sdk_dir: Path | str) -> ForbiddenIndex:
    """The index over all four frozen benchmarks. A dev set or a RattleBench that is absent or changed is an error."""
    dev, bench = (list(load_frozen(name).rows) for name in ("dev_150", "rattlebench_1000"))
    return ForbiddenIndex.build(rattle_dir, proofbench_dir, rat_sdk_dir, dev, bench)


_POSTULATE = re.compile(r"(?m)^\s*(?:pub\s+)?postulate\b")


def rests_on_an_axiom(text: str) -> bool:
    """Whether a file declares an axiom or a postulate, or takes `lem`, `ac` or `resize`. Imports are not followed."""
    code = blank_comments(text)
    return names_an_axiom(code) or _POSTULATE.search(code) is not None


def refusal(record: Mapping, text: str, index: ForbiddenIndex) -> str | None:
    """Why a hole of the file `text` may not be in the pool, or None."""
    if reason := index.path_reason(record["path"], record.get("repo", "")):
        return reason
    if reasons := index.declaration_reasons(record["name"], record["signature"], record["closed_signature"]):
        return next(iter(reasons))
    return "axiom" if rests_on_an_axiom(text) else None


# ---- problems


def hole_name(name: str, above: str) -> str:
    """How a hole is written when AnTT is asked for its goal: of a clause `name = ?` without binders it shows none."""
    line = above.rstrip().removesuffix("=").rsplit("\n", 1)[-1]
    return BARE_HOLE if line.strip() == name else "?"


def checker_goal(checker: AnttChecker, record: Mapping, checkout: Path | str) -> str:
    """AnTT's lines for the hole, as an interactive prompt shows them. Empty if it gives no goal, or a very long one."""
    task = hole_task(record, checkout)
    source = task.prefix + hole_name(record["name"], task.prefix) + task.suffix
    report = checker.check_with_holes(source, task.project, task.timeout, max_info=0)
    blocks = [block for _, block in goal_blocks(report.output)] if report.fits else []
    return blocks[0] if len(blocks) == 1 and len(blocks[0]) <= MAX_GOAL_CHARS else ""


def problem_messages(record: Mapping, checkout: Path | str, size: int = CONTEXT_SIZES[0]) -> list[Message]:
    """The prompt of a problem, with at most `size` tokens of context. A record with a `goal` gets the interactive one."""
    context = extract_context(prompt_source(record, checkout), None, ExtractorOptions(max_tokens=size))
    if not record.get("goal"):
        return build_strict_messages(context, RULES[record["term_rule"]])
    above = context.target.removesuffix("?")
    name = hole_name(record["name"], above)
    return build_interactive_messages(replace(context, target=above + name, hole=name), record["goal"])


@dataclass(frozen=True)
class PoolProblem:
    """A hole of the pool. The model is trained on exactly the prompt that it answered."""

    record: Json
    messages: list[Message]
    short_messages: list[Message] | None  # with less context if need be, so that a second turn fits behind it. None: it never does
    task: HoleTask

    @property
    def id(self) -> str:
        return self.record["id"]

    @property
    def rule(self) -> str:
        return self.record["term_rule"]

    @classmethod
    def prepare(
        cls, record: Json, checkout: Path | str, index: ForbiddenIndex, *, count_tokens: Callable[[str], int], room: int
    ) -> PoolProblem:
        """Pass the gate and fit the prompt into `room` tokens. Raises PoolError if either fails.

        A problem without room for a second turn is still a fair one: `Round.repair` leaves it out, and nothing else does.
        An interactive record must bring its `goal`, the checker's own lines about the hole.
        """
        if record.get("schema") != TASK_SCHEMA or record.get("mode") not in MODES:
            raise PoolError(f"{record.get('id')}: not a record of the pool")
        if bool(record.get("goal")) != (record["mode"] == "interactive"):
            raise PoolError(f"{record['id']}: a goal belongs to an interactive record, and to no other")
        if "reference" in record:
            raise PoolError(f"{record['id']}: the record holds its proof")
        if reason := refusal(record, task_source(record, checkout), index):
            raise PoolError(f"{record['id']}: {reason}")

        def fitted(limit: int) -> list[Message] | None:
            for size in CONTEXT_SIZES:
                messages = problem_messages(record, checkout, size)
                if count_tokens(render_chat(messages)) <= limit:
                    return messages
            return None

        messages = fitted(room)
        if messages is None:
            raise PromptTooLong(f"{record['id']}: no prompt fits into {room} tokens")
        if leaks := audit_training_records([{"id": record["id"], "messages": messages}], index).violations:
            raise PoolError(f"{record['id']}: the prompt shows a frozen proof, {leaks[0].detail}")
        fits = count_tokens(render_chat(messages)) <= room - REPAIR_RESERVE
        return cls(record, messages, messages if fits else fitted(room - REPAIR_RESERVE), hole_task(record, checkout))


# ---- answers and how they fail


@dataclass(frozen=True)
class Attempt:
    """One graded answer."""

    term: str
    status: Status
    output: str = ""  # the start of what AnTT printed
    thinking: str = ""
    think_forced: bool = False  # the think block was cut off when its budget ran out
    repairs: str | None = None  # the refused term that this answer was asked to correct

    @property
    def normalized(self) -> str:
        return " ".join(self.term.split())

    @property
    def usable(self) -> bool:
        """Accepted, and without the misuse of `first_of` that no example may teach."""
        return self.status is Status.ACCEPTED and bool(self.normalized) and not has_misused_first_of(self.term)

    @property
    def refused(self) -> bool:
        """AnTT itself said no and why. A timeout or a crash says nothing about the term."""
        return self.status is Status.REFUSED and bool(self.normalized) and bool(self.output.strip())


# Verdicts about the answer and not about the machine.
_WRONG = {Status.REFUSED, Status.INVALID_TERM, Status.WITH_AXIOMS, Status.WITH_HOLES, Status.ALTERED_STATEMENT}
_EDGE = r"\s(){}⦃⦄,;"
# Lean's syntax and words. Not its names: `Nat.mul-one` or `.symm` may well exist here, and AnTT says so if one does not.
_LEAN = re.compile(
    rf"(?<![^{_EDGE}])(?:by|fun|rfl|exact|intros?|sorry|simpa|refine|rcases|obtain|linarith|norm_num)(?![^{_EDGE}.\[\]])"
    rf"|(?<![^{_EDGE}])(?:rw|simp)\s*\[|⟨|⟩|=>|:=|<;>"
)
_ERROR = re.compile(r"^\S+?:\d+:\d+: ([A-Z]\w+): ", re.M)
_MODE_OF_ERROR = {
    "Scope": "unknown_name", "Parse": "parse",
    **dict.fromkeys(("TacticRefused", "NoProofFound", "RewriteNeedsPath", "RewriteNoOccurrence", "RewriteUndetermined"), "wrong_tactic"),
    **dict.fromkeys(
        ("TypeMismatch", "ConstructorOfWrongType", "BoundaryMismatch", "ExpectedFunctionType", "ExpectedRecord"), "type_mismatch"
    ),
}
FAILURE_MODES = ("first_of", "lean_syntax", "unknown_name", "wrong_tactic", "type_mismatch", "parse", "other")
# What says most about the goal comes first: an answer in Lean's syntax tells the next one nothing about the statement.
_INFORMATIVE = ("type_mismatch", "wrong_tactic", "unknown_name", "other", "parse", "first_of", "lean_syntax")


def failure_mode(attempt: Attempt) -> str:
    """The kind of a mistake, from the term and from the name of AnTT's first error."""
    if has_misused_first_of(attempt.term):
        return "first_of"
    if _LEAN.search(attempt.term):
        return "lean_syntax"
    error = _ERROR.search(attempt.output)
    return _MODE_OF_ERROR.get(error[1], "other") if error else "other"


def most_informative(attempts: Iterable[Attempt]) -> Attempt | None:
    """The refused answer to build a retry on. Among equals the one that the model gave most often."""
    refused = [attempt for attempt in attempts if attempt.refused]
    votes = Counter(attempt.normalized for attempt in refused)
    return min(
        refused, default=None,
        key=lambda a: (_INFORMATIVE.index(failure_mode(a)), -votes[a.normalized], len(a.normalized), a.normalized),
    )


def shortest_accepted(attempts: Iterable[Attempt]) -> list[Attempt]:
    """One attempt for each accepted term, shortest term first. Of equal terms the one with the shortest whole thoughts."""
    best: dict[str, Attempt] = {}
    for attempt in attempts:
        if attempt.usable:
            known = best.get(attempt.normalized)
            if known is None or _thought_rank(attempt) < _thought_rank(known):
                best[attempt.normalized] = attempt
    return sorted(best.values(), key=lambda attempt: (len(attempt.normalized), attempt.normalized))


def _thought_rank(attempt: Attempt) -> tuple[bool, int, str]:
    # Thoughts about a refused term belong to the retry's prompt, and make no sense under the first one.
    whole = bool(attempt.thinking.strip()) and not attempt.think_forced and attempt.repairs is None
    return not whole, len(attempt.thinking), attempt.thinking


def _answer(attempt: Attempt, max_think_chars: int, with_thoughts: bool) -> Json:
    """The assistant's turn. Thoughts stay only if they are whole and short, else it is the bare term."""
    message: Json = {"role": "assistant", "content": attempt.term}
    thinking = attempt.thinking.strip()
    clean = not any(mark in thinking for mark in (*CONTROL_TOKENS, "<think>", "</think>"))
    if with_thoughts and thinking and clean and not attempt.think_forced and len(thinking) <= max_think_chars:
        message["reasoning_content"] = thinking
    return message


# ---- what a round teaches


def _example(problem: PoolProblem, kind: str, round_index: int, number: int, messages: list[Json], **facts: Any) -> Json:
    row = problem.record
    kept = {key: row[key] for key in ("mode", "group", "repo", "path", "name", "signature", "closed_signature")}
    return {
        "id": f"s3/round_{round_index}/{kind}/{problem.id}/{number}", "bucket": f"s3_{kind}", **kept, **facts, "messages": messages,
        "split": "train", "verified": True, "provenance": f"s3_{kind}_round_{round_index}",
    }


def select_ei_examples(
    problem: PoolProblem, attempts: Sequence[Attempt], *, round_index: int = 1, max_per_problem: int = MAX_PER_PROBLEM,
    max_think_chars: int = MAX_THINK_CHARS,
) -> list[Json]:
    """The shortest different accepted proofs as conversations for `scripts/train.py`."""
    return [
        _example(
            problem, "ei", round_index, number, [*problem.messages, _answer(attempt, max_think_chars, attempt.repairs is None)]
        )
        for number, attempt in enumerate(shortest_accepted(attempts)[:max_per_problem])
    ]


def _likeness(left: str, right: str) -> float:
    return SequenceMatcher(None, [t.text for t in tokenize(left)], [t.text for t in tokenize(right)], autojunk=False).ratio()


def _different_modes(attempts: Iterable[Attempt], fix: Attempt, limit: int) -> list[tuple[str, Attempt]]:
    """At most one failure of each mode, in the order of FAILURE_MODES, and of each mode the one most like the fix."""
    by_mode: dict[str, dict[str, Attempt]] = defaultdict(dict)
    for attempt in attempts:
        if attempt.normalized != fix.normalized:
            by_mode[failure_mode(attempt)].setdefault(attempt.normalized, attempt)
    return [
        (mode, max(by_mode[mode].values(), key=lambda a: (_likeness(a.term, fix.term), a.normalized)))
        for mode in FAILURE_MODES if mode in by_mode
    ][:limit]


def harvest_error_fix_pairs(
    problem: PoolProblem, attempts: Sequence[Attempt], *, round_index: int = 1, max_per_problem: int = MAX_PER_PROBLEM,
    max_think_chars: int = MAX_THINK_CHARS,
) -> list[Json]:
    """Real mistakes of the model with AnTT's words and an accepted proof, each of another kind.

    A mistake that the model itself corrected in the second turn comes first, with that very correction. Without a short
    prompt the whole one is taken, and `keep_trainable` drops and counts what gets too long.
    """
    accepted = shortest_accepted(attempts)
    if not accepted:
        return []
    refused = {attempt.normalized: attempt for attempt in reversed(attempts) if attempt.refused}
    pairs: list[tuple[str, Attempt, Attempt]] = []
    for fix in accepted:
        mistake = refused.get(" ".join(fix.repairs.split())) if fix.repairs is not None else None
        if mistake is not None and mistake.normalized not in {wrong.normalized for _, wrong, _ in pairs}:
            pairs.append((failure_mode(mistake), mistake, fix))
    seen = {mode for mode, _, _ in pairs}
    others = _different_modes(refused.values(), accepted[0], len(FAILURE_MODES))
    pairs += [(mode, wrong, accepted[0]) for mode, wrong in others if mode not in seen]
    first_turn = problem.short_messages or problem.messages
    examples = []
    for number, (mode, wrong, fix) in enumerate(pairs[:max_per_problem]):
        *first, mistake, words = repair_messages(first_turn, wrong.term, wrong.output, problem.rule, "v2_strict")
        answer = _answer(fix, max_think_chars, fix.repairs is not None and " ".join(fix.repairs.split()) == wrong.normalized)
        messages = [*first, mistake | {"supervise": False}, words, answer | {"supervise": True}]
        examples.append(_example(problem, "error_fix", round_index, number, messages, mistake=mode))
    return examples


def harvest_dpo_pairs(
    problem: PoolProblem, attempts: Sequence[Attempt], *, round_index: int = 1, max_per_problem: int = MAX_PER_PROBLEM
) -> list[Json]:
    """The shortest accepted proof against failures of different kinds, `first_of` and Lean's syntax first.

    Both sides are bare terms: the preference is about what stands in the answer and not about the thoughts before it.
    """
    accepted = shortest_accepted(attempts)
    if not accepted:
        return []
    wrong = [attempt for attempt in attempts if attempt.status in _WRONG and attempt.normalized]
    row = problem.record
    return [
        {
            "id": f"s3/round_{round_index}/dpo/{problem.id}/{number}",
            **{key: row[key] for key in ("repo", "path", "name", "signature", "closed_signature")},
            "prompt_messages": problem.messages, "chosen_text": accepted[0].term, "rejected_text": attempt.term, "reason": mode,
            "rejected_status": attempt.status.value, "split": "train", "provenance": f"s3_dpo_round_{round_index}",
        }
        for number, (mode, attempt) in enumerate(_different_modes(wrong, accepted[0], max_per_problem))
    ]


def pair_conversations(pair: Mapping) -> tuple[Json, Json]:
    """A preference pair as two conversations with one supervised turn each: chosen, rejected."""
    facts = {key: value for key, value in pair.items() if key not in ("prompt_messages", "chosen_text", "rejected_text")}

    def side(name: str) -> Json:
        answer = {"role": "assistant", "content": pair[f"{name}_text"]}
        return facts | {"id": f"{pair['id']}/{name}", "messages": [*pair["prompt_messages"], answer]}

    return side("chosen"), side("rejected")


# ---- putting a round together


def balanced(records: Iterable[Json], key: str, limit: int) -> list[Json]:
    """At most `limit` records, drawn from each kind in turn, so that a frequent mistake does not crowd out the others."""
    groups: dict[str, list[Json]] = defaultdict(list)
    for record in records:
        groups[record[key]].append(record)
    return list(islice(mixed(groups, dict.fromkeys(groups, 1.0)), max(0, limit)))


def replay_anchor(rows: Iterable[Json], count: int, seed: int = SEED) -> list[Json]:
    """`count` examples of S1 in the shares of its buckets, so that a round does not forget what S1 taught."""
    buckets: dict[str, list[Json]] = defaultdict(list)
    for row in sorted(rows, key=lambda row: ordered(seed, row["id"])):
        buckets[row["bucket"]].append(row)
    return list(islice(mixed(buckets, {name: SHARES.get(name, min(SHARES.values())) for name in buckets}), max(0, count)))


def audited(record: Mapping) -> Json:
    """The record as the leakage audit should see it: it reads contents, so the thoughts are put where it looks."""
    thoughts = "\n".join(message.get("reasoning_content") or "" for message in record["messages"])
    return dict(record) | ({"context": thoughts} if thoughts.strip() else {})


@dataclass
class Trainable:
    records: list[Json] = field(default_factory=list)
    tokens: list[int] = field(default_factory=list)
    verified_turns: int = 0
    dropped: Counter[str] = field(default_factory=Counter)


def keep_trainable(
    records: Iterable[Json], index: ForbiddenIndex, tokenizer: Any, scan: Callable[[str], bool], *,
    max_length: int = DEFAULT_MAX_LENGTH,
) -> Trainable:
    """The records that leak nothing, whose text is clean, and whose every label is right. Nothing is ever cut to fit.

    `scan` says whether a text breaks the hygiene rules.
    """
    kept = Trainable()
    for record in records:
        example, reason = None, None
        if not audit_training_records([audited(record)], index).passed:
            reason = "leak"
        elif scan(plain_text(record)):
            reason = "hygiene"
        else:
            try:
                example = tokenize_conversation(tokenizer, record["messages"], max_length=max_length, thinking_mode="auto")
                reason = "overlong" if example is None else None
            except MaskingError:
                reason = "mask"
        if example is None:
            kept.dropped[reason] += 1
            continue
        kept.records.append(record)
        kept.tokens.append(len(example.input_ids))
        kept.verified_turns += len(example.assistant_spans)
    return kept


# ---- when to stop

Score = int | float | str | Fraction | Mapping


def percent(score: Score) -> Fraction:
    """A score in percent, exactly: `{"passed": 31, "total": 75}` as the evaluator writes it, or a number as it is printed.

    Floats would do harm here: 43.3 - 41.3 comes out below 2.
    """
    if isinstance(score, Mapping):
        return Fraction(100 * score["passed"], score["total"])
    return score if isinstance(score, Fraction) else Fraction(str(score))


def should_stop_s3(dev_scores: Sequence[Score], *, min_gain: Score = 2, rounds: int = 2) -> bool:
    """Whether the last two rounds each brought less than 2 percentage points on `dev_150`.

    `dev_scores` starts with the score before the first round.
    """
    scores = [percent(score) for score in dev_scores]
    gains = [after - before for before, after in zip(scores, scores[1:])]
    return len(gains) >= rounds and all(gain < percent(min_gain) for gain in gains[-rounds:])


def keep_dpo(dev_ei: Score, dev_dpo: Score) -> bool:
    """The preference round stays only if it is strictly better on `dev_150` than expert iteration alone."""
    return percent(dev_dpo) > percent(dev_ei)


def attempt_of(term: str, status: str, output: str, sample: Mapping, repairs: str | None = None) -> Attempt:
    """An attempt from a saved sample and its verdict."""
    return Attempt(
        term, Status(status), truncate_feedback(output), sample.get("thinking", ""), bool(sample.get("think_forced")), repairs
    )


def verdict_of(checker: AnttChecker, problem: PoolProblem, term: str) -> tuple[str, str]:
    """Status and the start of AnTT's output for one answer, checked with `--no-cache` against the unchanged statement."""
    result = checker.grade_term(problem.task, term)
    return result.status.value, "" if result.accepted else feedback_of(result.status.value, result.output)
