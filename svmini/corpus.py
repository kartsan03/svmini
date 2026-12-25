"""The S1 training corpus: holes from Rattle and AnTT with proofs that are known to hold.

Four buckets, by share of the whole:

* `pure_antt` 40 %: AnTT libraries. Every answer stands in a file that `antt check --no-cache` accepted with this very
  text in place. A part of the bucket splits proofs into sub-holes and closes them (`decompose`, `close_subhole`).
* `rattle_proof` 40 %: contract proofs, loop invariants and lemmas of the pinned Rattle commit. Most of them rest on goals
  that only a Rattle build generates; those are marked as taken from the pinned commit and not as checked by AnTT.
* `error_fix` 15 %: a broken proof, what AnTT really said to it, and the proof that AnTT accepts. The broken turn has
  `"supervise": false`: it is read and never learnt.
* `v1_replay` 5 %: conversations of the first version under this project's name.

Everything is chosen by hashes of the seed, and nothing by the clock or by what finished first.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import cached_property
from itertools import islice, zip_longest
import json
from pathlib import Path
import re
import threading
from typing import Any, TypeVar
import unicodedata

from svmini.antt_checker import (
    AnttChecker, AnttProject, Goal, HoleTask, Status, goal_blocks, valid_block_term, valid_proofbench_term,
)
from svmini.benchmarks import Hole, clause_hole, field_holes, one_line, reference_of
from svmini.constants import DEFAULT_MAX_LENGTH, RATTLE_COMMIT
from svmini.extractor import (
    ANSWER_RULES, BARE_HOLE, BLOCK_RULES, CLOSERS, HOLE_NAMES, OPENERS, AnttFile, Declaration, ExtractedContext,
    ExtractorOptions, Message, blank_comments, build_interactive_messages, build_strict_messages,
    build_strict_repair_messages, extract_context, has_hole, parse, retrieve_error_lemmas, states_a_fact, tokenize,
)
from svmini.leakage import ForbiddenIndex, alpha_canonicalize_antt_signature, audit_training_records, named_declarations
from svmini.library import Libraries, is_trivial, needs_what_is_below, provable, standalone_project
from svmini.masking import tokenize_conversation
from svmini.proofbench import sha256

SEED = 20261224
SHARES = {"pure_antt": 0.40, "rattle_proof": 0.40, "error_fix": 0.15, "v1_replay": 0.05}
SHARE_TOLERANCE = 0.03
STRICT_SHARE = 0.55  # of pure AnTT; the rest is asked with the checker's goal in the prompt
SUBHOLE_SHARE = 0.26  # of pure AnTT, all of it interactive
RATTLE_SUBHOLE_SHARE = 0.03  # of the Rattle bucket, from files that AnTT checks alone
INVARIANT_SHARE = 0.10  # of the Rattle bucket; every fourth one asks for a single field
FIELD_SHARE = 0.12  # of the Rattle bucket: one field of a record, `returns = λ known. ?`
CONTRACT_SHARE = 0.28  # of the Rattle bucket: proofs of generated goals, with `known.args` and the like
TACTIC_SHARE = 0.25  # of the Rattle bucket: `omega only (…)`, `grind_qf`, `elim`, `let` and records in lemmas
HOLE_CHECK_SHARE = 0.12  # of the whole-term AnTT examples: also graded one by one, besides the check of their file

PINNED_RATTLE = f"pinned_rattle_{RATTLE_COMMIT[:9]}"
CHECK_TIMEOUT = 120.0
MAX_BLOCK_CHARS = 2400
MAX_GOAL_CHARS = 2500
MAX_HOLE_OFFSET = 200_000  # characters above a hole; a prompt from a longer file costs seconds and shows little of it
CHEAP_IMPORTS = 450_000  # characters that a check may load, for examples that need several checks each
MAX_SAME_ANSWER = 2  # examples that share one answer, such as the parametricity proofs of similar iterators
PER_FILE = 14  # examples of one style from one file
ANTT_PER_FILE = 40  # the same for whole AnTT proofs: beside RattleBench-1000 few files are left, and only the largest reach this
MAX_NAMED_IMPLICITS = 3  # `{A = …}` groups in one term: more of them mark machine-translated proofs
TRAINING_NAMED_IMPLICITS = 5  # training takes a few more of these than a benchmark does

LEGACY_NAME = bytes.fromhex("6f70656e70726f746f").decode()

Record = dict[str, Any]
T = TypeVar("T")


def ordered(seed: int, key: str) -> str:
    """A fixed shuffle that does not depend on the Python version."""
    return sha256(f"{seed}:{key}")


def pick(seed: int, key: str, count: int) -> int:
    return int(ordered(seed, key)[:12], 16) % count


def allocation(target_size: int) -> dict[str, int]:
    """Examples per bucket. The replay takes what rounding leaves."""
    counts = {bucket: round(target_size * share) for bucket, share in SHARES.items()}
    counts["v1_replay"] = target_size - sum(counts.values()) + counts["v1_replay"]
    if min(counts.values()) < 1:
        raise ValueError("the target is too small to hold every bucket")
    return counts


# ---- compound terms


@dataclass(frozen=True)
class Part:
    """A subterm that may become a hole."""

    form: str  # path, ap, subst, sym, elim, pair, record, let or apply
    start: int  # what the hole replaces, as offsets in the term
    end: int
    answer: str  # the subterm without the brackets around it
    node: int  # parts of one node stand side by side and may be open together


@dataclass(frozen=True)
class Skeleton:
    term: str  # with `?h1`, or `?h1` and `?h2`
    parts: tuple[Part, ...]

    @property
    def holes(self) -> tuple[str, ...]:
        return HOLE_NAMES[: len(self.parts)]

    def filled(self) -> str:
        """The skeleton with every answer in brackets in its hole, as proof search puts it together."""
        term = self.term
        for name, part in zip(self.holes, self.parts):
            term = term.replace(name, f"({part.answer})", 1)
        return term


# Terms whose arguments are lists of rules and not subproofs.
_TACTIC_HEADS = {
    "rw", "rw⁻¹", "simp", "search", "grw", "cc", "omega", "grind", "grind_qf", "hlevel", "assumption", "reify", "first_of",
}
_FIRST_ARGUMENT_IS_NO_PROOF = {"ap", "ap₂", "subst", "subst⁻¹", "subst₂", "cong", "cong₂"}


class _Term:
    """Splits a term by its brackets and leading words. It knows no precedences: AnTT has the last word on each split."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.tokens = tokenize(text)
        self.close: dict[int, int] = {}
        self.parts: list[Part] = []
        self.nodes = 0
        stack: list[int] = []
        for i, token in enumerate(self.tokens):
            if token.text in OPENERS:
                stack.append(i)
            elif token.text in CLOSERS:
                if not stack or OPENERS[self.tokens[stack[-1]].text] != token.text:
                    raise ValueError("unbalanced brackets")
                self.close[stack.pop()] = i
        if stack:
            raise ValueError("unbalanced brackets")

    def word(self, i: int) -> str:
        return self.tokens[i].text

    def top(self, i: int, j: int) -> Iterator[int]:
        """Tokens outside all brackets. A bracket stands for its whole group."""
        while i < j:
            yield i
            i = self.close.get(i, i) + 1

    def find(self, i: int, j: int, *words: str) -> int | None:
        return next((k for k in self.top(i, j) if self.word(k) in words), None)

    def split(self, i: int, j: int, separator: str) -> list[tuple[int, int]]:
        spans, begin = [], i
        for k in self.top(i, j):
            if self.word(k) == separator:
                spans.append((begin, k))
                begin = k + 1
        return [*spans, (begin, j)]

    def binder_end(self, i: int, j: int) -> int | None:
        """The dot of `λ x y. e`, which has a space behind it, unlike the dot of a name."""
        for k in self.top(i, j):
            if self.word(k) == "." and self.text[self.tokens[k].end : self.tokens[k].end + 1].isspace():
                return k
        return None

    def source(self, i: int, j: int) -> str:
        return self.text[self.tokens[i].start : self.tokens[j - 1].end]

    def is_group(self, i: int, j: int) -> bool:
        return self.word(i) == "(" and self.close.get(i) == j - 1

    def binds(self, i: int, j: int) -> bool:
        """Whether brackets hold a binder, `(x : A)` or `(k. e)`, and not a term."""
        if self.word(i) in ("λ", "let"):
            return False
        colon, dot = self.find(i, j, ":"), self.binder_end(i, j)
        return colon is not None or dot is not None and self.find(i, dot, "λ") is None

    def add(self, form: str, spans: Iterable[tuple[int, int]]) -> None:
        node, self.nodes = self.nodes, self.nodes + 1
        for i, j in spans:
            if i >= j:
                continue
            inner = (i + 1, j - 1) if self.is_group(i, j) and self.find(i + 1, j - 1, ",") is None else (i, j)
            if inner[0] >= inner[1]:
                continue
            answer = self.source(*inner)
            if len(answer) >= 6 and inner[1] - inner[0] >= 2 and not is_solo(answer) and "first_of" not in answer:
                self.parts.append(Part(form, self.tokens[i].start, self.tokens[j - 1].end, answer, node))

    def node(self, form: str, spans: list[tuple[int, int]]) -> None:
        self.add(form, spans)
        for span in spans:
            self.visit(*span)

    def visit(self, i: int, j: int) -> None:
        if i >= j:
            return
        head = self.word(i)
        if head == "λ":
            dot = self.binder_end(i, j)
            if dot is not None:
                self.visit(dot + 1, j)
        elif head == "let":
            self.visit_let(i, j)
        elif self.is_group(i, j):
            if self.find(i + 1, j - 1, ",") is not None:
                self.node("pair", self.split(i + 1, j - 1, ","))
            elif not self.binds(i + 1, j - 1):
                self.visit(i + 1, j - 1)
        elif (operands := self.operands(i, j)) is not None:
            self.node("path", operands)
        elif head == "elim":
            opening = self.find(i, j, "[")
            if opening is not None:
                branches = []
                for first, last in self.split(opening + 1, self.close[opening], "|"):
                    arrow = self.find(first, last, "↦")
                    if arrow is not None:
                        branches.append((arrow + 1, last))
                self.node("elim", branches)
        elif head == "record":
            opening = self.find(i, j, "{")
            if opening is not None:
                fields = []
                for first, last in self.split(opening + 1, self.close[opening], ";"):
                    equals = self.find(first, last, "=")
                    if equals is not None:
                        fields.append((equals + 1, last))
                self.node("record", fields)
        elif head not in _TACTIC_HEADS:
            self.visit_application(i, j)

    def visit_let(self, i: int, j: int) -> None:
        depth, end = 0, None
        for k in self.top(i, j):
            depth += (self.word(k) == "let") - (self.word(k) == "in")
            if depth == 0:
                end = k
                break
        equals = self.find(i, end, "=") if end is not None else None
        if equals is None:
            return
        value, body = (equals + 1, end), (end + 1, j)
        # A hole for the value needs the type that only `let x : T = e` states.
        typed = self.find(i, equals, ":") is not None
        self.add("let", [value, body] if typed else [body])
        self.visit(*value)
        self.visit(*body)

    def operands(self, i: int, j: int) -> list[tuple[int, int]] | None:
        """The sides of `p ∙ q ∙ r`. Whatever stands behind a λ or a `let` belongs to its body."""
        end = self.find(i, j, "λ", "let") or j
        spans = self.split(i, end, "∙")
        if len(spans) == 1:
            return None
        return [*spans[:-1], (spans[-1][0], j)]

    def visit_application(self, i: int, j: int) -> None:
        head = self.word(i)
        arguments: list[tuple[int, int]] = []
        for k in self.top(i + 1, j):
            if self.word(k) in ("λ", "let"):
                arguments.append((k, j))
                break
            if self.word(k) not in CLOSERS and self.word(k) not in ("{", "⦃", ".", ","):
                arguments.append((k, self.close.get(k, k) + 1))
        if head in _FIRST_ARGUMENT_IS_NO_PROOF:
            arguments = arguments[1:]
        proofs = [
            (a, b) for a, b in arguments
            if self.word(a) in ("λ", "let") or self.is_group(a, b) and not self.binds(a + 1, b - 1)
        ]
        self.node(head if head in ("ap", "subst", "sym") else "apply", proofs)


_SOLO_WORDS = {"refl", "omega", "grind", "grind_qf", "cc", "assumption", "search"}


def is_solo(term: str) -> bool:
    return term.strip("() ") in _SOLO_WORDS


def compound_parts(term: str) -> list[Part]:
    """Subterms worth a hole of their own, outermost first. Empty if the term is not compound."""
    try:
        parsed = _Term(term)
        parsed.visit(0, len(parsed.tokens))
    except ValueError:
        return []
    return sorted(parsed.parts, key=lambda part: (part.node, part.start))


def make_skeleton(term: str, parts: Sequence[Part]) -> Skeleton:
    parts = tuple(sorted(parts, key=lambda part: part.start))
    if not 1 <= len(parts) <= len(HOLE_NAMES) or any(a.end > b.start for a, b in zip(parts, parts[1:])):
        raise ValueError("a skeleton has one hole, or two that do not overlap")
    text = term
    for name, part in reversed(list(zip(HOLE_NAMES, parts))):
        text = text[: part.start] + name + text[part.end :]
    return Skeleton(text, parts)


def skeletons(term: str, two_first: bool = True) -> list[Skeleton]:
    """Ways to open one or two subterms of `term`, best first. Outer splits come before inner ones."""
    nodes: dict[int, list[Part]] = defaultdict(list)
    for part in compound_parts(term):
        nodes[part.node].append(part)
    pairs, singles = [], []
    for parts in nodes.values():
        by_length = sorted(parts, key=lambda part: (-len(part.answer), part.start))
        if len(by_length) >= 2:
            pairs.append(make_skeleton(term, by_length[:2]))
        singles += [make_skeleton(term, [part]) for part in by_length]
    first, second = (pairs, singles) if two_first else (singles, pairs)
    mixed = [item for couple in zip_longest(first, second) for item in couple if item is not None]
    # What is left must still say something: at least one word besides holes, brackets and binders.
    return [item for item in mixed if _says_something(item.term)]


def _says_something(skeleton: str) -> bool:
    body = re.sub(r"^(?:λ [^.]*\. )+", "", skeleton)
    return body not in HOLE_NAMES and body.strip("() ") not in HOLE_NAMES


# ---- broken proofs


@dataclass(frozen=True)
class Mutant:
    kind: str
    term: str


MUTANT_KINDS = ("too_weak", "wrong_tactic", "first_of", "wrong_direction", "dropped_part", "lean_syntax")


def _turned(term: str) -> Iterator[str]:
    """`sym` left out or put in, or a rewrite rule turned round."""
    parsed = _Term(term)
    tokens = parsed.tokens
    for i, token in enumerate(tokens[:-1]):
        if token.text == "sym" and tokens[i + 1].text not in CLOSERS and tokens[i + 1].text != "∙":
            yield term[: token.start] + term[tokens[i + 1].start :]
        if token.text == "←":
            yield term[: token.start] + term[tokens[i + 1].start :]
        if token.text == "rw" and tokens[i + 1].text == "(" and tokens[i + 2 : i + 3] and tokens[i + 2].text != "←":
            yield term[: tokens[i + 2].start] + "← " + term[tokens[i + 2].start :]
    if tokens and tokens[0].text not in ("λ", "let", "(", "record", "elim", *_TACTIC_HEADS):
        operands = parsed.operands(0, len(tokens))
        if operands is not None:
            first = parsed.source(*operands[0])
            yield f"sym ({first}){term[tokens[operands[0][1] - 1].end :]}"
        else:
            yield f"sym ({term})"


def _shortened(term: str) -> Iterator[str]:
    """A step, a lemma or an argument left out."""
    parsed = _Term(term)
    count = len(parsed.tokens)
    operands = parsed.operands(0, count)
    if operands is not None:
        yield parsed.source(operands[0][0], operands[-2][1])
        yield parsed.source(operands[1][0], operands[-1][1])
        return
    head = parsed.word(0)
    arguments = [k for k in parsed.top(1, count)]
    if head in _TACTIC_HEADS:
        group = next((k for k in arguments if parsed.word(k) == "("), None)
        if group is not None:
            items = parsed.split(group + 1, parsed.close[group], ",")
            tail = term[parsed.tokens[parsed.close[group]].end :]
            before = term[: parsed.tokens[group].start]
            yield f"{before}({parsed.source(items[0][0], items[-2][1])}){tail}" if len(items) > 1 else before.rstrip() + tail
        return
    adjacent = any(a.end == b.start for a, b in zip(parsed.tokens, parsed.tokens[1:]) if "." in (a.text, b.text))
    if head not in ("λ", "let", "elim", "record", "(") and len(arguments) >= 2 and not adjacent:
        yield term[: parsed.tokens[arguments[-1]].start].rstrip()


def _lean_habits(term: str) -> Iterator[str]:
    """The same proof in Lean's spelling."""
    parsed = _Term(term)
    head = parsed.word(0)
    count = len(parsed.tokens)
    if head == "λ" and (dot := parsed.binder_end(0, count)) is not None:
        names = term[parsed.tokens[0].end : parsed.tokens[dot].start].strip()
        yield f"fun {names} => {term[parsed.tokens[dot].end :].strip()}"
    if parsed.is_group(0, count) and parsed.find(1, count - 1, ",") is not None:
        yield f"⟨{term[1:-1].strip()}⟩"
    if head in _TACTIC_HEADS:
        yield f"by {term}"
    for old, new in (("ap", "congrArg"), ("sym", "Eq.symm"), ("refl", "rfl"), ("subst", "Eq.subst")):
        changed = "".join(
            term[a.end if a else 0 : b.start] + (new if b.text == old else b.text)
            for a, b in zip([None, *parsed.tokens], parsed.tokens)
        )
        if changed != term:
            yield changed
    operands = parsed.operands(0, count)
    if operands is not None:
        yield f"({parsed.source(*operands[0])}).trans ({parsed.source(operands[1][0], operands[-1][1])})"
    yield f"by exact {term}"


def mutants(term: str, start: int = 0) -> list[Mutant]:
    """Mistakes that a model makes, built from a right proof. The kind number `start` comes first.

    None of them is known to fail before AnTT has refused it.
    """
    tactics = ("omega", "grind", "cc")
    turn = start // len(MUTANT_KINDS) % len(tactics)
    makers: dict[str, Callable[[], Iterable[str]]] = {
        "too_weak": lambda: ["refl"],
        "wrong_tactic": lambda: tactics[turn:] + tactics[:turn],
        "first_of": lambda: [f"first_of ({term}, refl)"],
        "wrong_direction": lambda: _turned(term),
        "dropped_part": lambda: _shortened(term),
        "lean_syntax": lambda: _lean_habits(term),
    }
    shift = start % len(MUTANT_KINDS)
    found, seen = [], {" ".join(term.split())}
    for kind in MUTANT_KINDS[shift:] + MUTANT_KINDS[:shift]:
        try:
            terms = list(makers[kind]())
        except (ValueError, IndexError):
            continue
        for broken in terms:
            if broken not in seen and valid_proofbench_term(broken) and not has_hole(broken):
                seen.add(broken)
                found.append(Mutant(kind, broken))
    return found


# ---- the replay of the first version

REPLAY_FAMILIES = {"lean_proof": 0.4, "tool_use": 0.2, "financial_metrics": 0.2, "refusal_ambiguity": 0.2}
_LEGACY = re.compile(LEGACY_NAME, re.I)


def sanitize_legacy(value: Any) -> Any:
    """The first version's name in this project's spelling, in every string of a JSON value."""

    def renamed(match: re.Match[str]) -> str:
        word = match.group()
        return "svmini" if word.islower() else "SVMINI" if word.isupper() else "SVMini"

    if isinstance(value, str):
        value = re.sub(rf"{LEGACY_NAME}([_-])(?=svmini)", "", value, flags=re.I)
        return _LEGACY.sub(renamed, value)
    if isinstance(value, Mapping):
        return {sanitize_legacy(key): sanitize_legacy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [sanitize_legacy(item) for item in value]
    return value


def replay_record(row: Mapping[str, Any]) -> Record:
    messages = [{key: message[key] for key in ("role", "content", "tool_calls") if key in message} for message in row["messages"]]
    return {
        "id": f"s1/v1_replay/{sanitize_legacy(row['id'])}", "bucket": "v1_replay", "kind": row["family"], "mode": "chat",
        "group": row["family"], "antt_verified": False, "verification_source": sanitize_legacy(row["verifier"]),
        "messages": sanitize_legacy(messages),
    }


def replay_rows(rows: Iterable[Mapping[str, Any]], held_out: str = "") -> dict[str, list[Mapping[str, Any]]]:
    """Rows that may be replayed, by family.

    Only answers that the project wrote and checked itself: rows with another model's answers stay out. `held_out` is
    the text of the frozen Lean tasks, none of whose theorems may come back.
    """
    theorems = set(re.findall(r"theorem\s+(\S+)", held_out))
    found: dict[str, list[Mapping[str, Any]]] = {family: [] for family in REPLAY_FAMILIES}
    for row in rows:
        if row.get("family") not in found or row.get("teacher_model") or row.get("verified") is not True:
            continue
        if row.get("split") != "train" or row.get("rights", {}).get("training_allowed") is not True:
            continue
        text = "\n".join(message.get("content") or "" for message in row["messages"])
        if not theorems & set(re.findall(r"theorem\s+(\S+)", text)):
            found[row["family"]].append(row)
    return found


# ---- holes in the checkout


@dataclass
class SourceFile:
    """A file of the checkout, and the project that AnTT checks it in, if AnTT alone can."""

    path: str
    text: str
    group: str
    index: ForbiddenIndex
    project: AnttProject | None = None
    cost: int = 0  # characters that a check loads

    @cached_property
    def file(self) -> AnttFile:
        return parse(self.text)

    @cached_property
    def masked(self) -> str:
        """The text for prompts: the body of every frozen task's namesake is gone, and all else keeps its place."""
        text = self.text
        for item in named_declarations(self.file):
            if item.clauses and self.index.declaration_reasons(
                item.name, self.file.signature(item), self.file.closed_signature(item)
            ):
                hole = clause_hole(self.file, item)
                if hole is not None:
                    blank = re.sub(r"[^\n]", " ", text[hole.start + 1 : hole.end])
                    text = text[: hole.start] + "?" + blank + text[hole.end :]
        return text


@dataclass
class Task:
    """One hole with the answer that the checkout holds."""

    source: SourceFile
    item: Declaration
    hole: Hole
    answer: str
    pure: bool  # from an AnTT library, so that the answer is one line in ProofBench's format

    @cached_property
    def signature(self) -> str:
        return self.source.file.signature(self.item)

    @cached_property
    def closed_signature(self) -> str:
        return self.source.file.closed_signature(self.item)

    @cached_property
    def key(self) -> str:
        line = self.source.text.count("\n", 0, self.hole.start) + 1
        return f"{self.source.path}:{line}#{self.item.name}" + (f"/{self.hole.field}" if self.hole.field else "")

    @cached_property
    def statement(self) -> str:
        return alpha_canonicalize_antt_signature(self.closed_signature) + self.hole.field

    @property
    def standalone(self) -> bool:
        return self.source.project is not None and self.hole.kind == "clause"

    @property
    def valid_term(self) -> Callable[[object], bool]:
        return valid_proofbench_term if self.pure else valid_block_term

    @cached_property
    def hole_name(self) -> str:
        """How the hole is written when the checker is asked for its goal."""
        line = self.source.text[: self.hole.start].rstrip().removesuffix("=").rsplit("\n", 1)[-1]
        return BARE_HOLE if line.strip() == self.item.name else "?"

    def open_context(self, seed: int) -> ExtractedContext:
        """The context for a prompt that also shows the checker's goal."""
        context = self.context(seed)
        if not context.target.endswith("?"):
            raise ValueError(f"{self.key}: the target does not end in its hole")
        return replace(context, target=context.target[:-1] + self.hole_name, hole=self.hole_name)

    def hole_task(self) -> HoleTask:
        """For the checker: the true text above the hole, and nothing below it, as in ProofBench."""
        return HoleTask(
            self.key, self.source.text[: self.hole.start], "\n", self.source.project, self.valid_term, CHECK_TIMEOUT
        )

    @property
    def prompt_source(self) -> tuple[str, str]:
        """What a prompt may read, and its hole. That has a name of its own, since the masked bodies above are holes as well."""
        return self.source.masked[: self.hole.start] + "?here", "?here"

    def context(self, seed: int) -> ExtractedContext:
        """What the prompt shows. Its size varies, so that the model meets both long files and short ones."""
        tokens = (4096, 4096, 2560, 2560, 1536)[pick(seed, f"budget:{self.key}", 5)]
        examples = (5, 5, 3, 1)[pick(seed, f"examples:{self.key}", 4)]
        options = ExtractorOptions(max_tokens=tokens, max_examples=examples, min_examples=min(3, examples))
        return extract_context(*self.prompt_source, options)


def named_implicits(term: str) -> int:
    return len(re.findall(r"\{[^\s{}]+ = ", term))


_CONTRACT = re.compile(r"-(?:goal|given|needs)\b")  # a type that a Rattle build generates


def make_task(
    source: SourceFile, item: Declaration, pure: bool, seed: int, field_hole: bool = False, max_implicits: int = MAX_NAMED_IMPLICITS
) -> Task | None:
    """The hole of a declaration, or None if it makes no fair or no clean example.

    With `field_hole` it is one field of the record that proves the declaration, and the prompt shows the others.
    """
    file = source.file
    whole = clause_hole(file, item)
    if whole is None or whole.start > MAX_HOLE_OFFSET or "unproved" in item.name:
        return None
    if any(parent.kind == "mutual" for parent in item.ancestors()):
        return None
    signature = file.signature(item)
    invariant = not pure and source.path.endswith("/Invariants.antt")
    if not (invariant or states_a_fact(signature) or not pure and _CONTRACT.search(signature)):
        return None

    def usable(answer: str) -> bool:
        words = {token.text for token in tokenize(answer)}
        fits = valid_proofbench_term(answer) if pure else valid_block_term(answer, MAX_BLOCK_CHARS)
        return fits and "first_of" not in words and (invariant and len(answer) >= 4 or not is_trivial(answer))

    hole, answer = whole, reference_of(file, whole)
    if pure:
        answer = one_line(answer)
        if named_implicits(answer) > max_implicits or needs_what_is_below(file, item):
            return None
    elif field_hole:
        fields = [part for part in field_holes(file, item) if usable(reference_of(file, part))]
        if not fields:
            return None
        hole = min(fields, key=lambda part: ordered(seed, f"{source.path}#{item.name}.{part.field}"))
        answer = reference_of(file, hole)
    elif source.project is not None and needs_what_is_below(file, item):
        return None
    if not usable(answer) or source.index.declaration_reasons(item.name, signature, file.closed_signature(item)):
        return None
    return Task(source, item, hole, answer, pure)


def tasks_of(
    source: SourceFile, pure: bool, seed: int, field_hole: bool = False, max_implicits: int = MAX_NAMED_IMPLICITS
) -> list[Task]:
    """All usable holes of a file, in the seed's order."""
    found = (make_task(source, item, pure, seed, field_hole, max_implicits) for item in provable(source.file))
    return sorted((task for task in found if task is not None), key=lambda task: ordered(seed, task.key))


# How much of the whole-term AnTT examples each library gives. What one cannot give goes to the others.
ANTT_WEIGHTS = {
    "lib/native": 18, "lean4": 18, "cubical/lib": 13, "mathlib-port": 13, "cubical/src": 9, "lib/reals": 7, "lib/solver": 7,
    "iris-lean": 6, "lib/std": 5, "redtt": 2, "other": 1, "mathlib": 3, "seplogic": 5,
}
# Nearly all of the big mathlib port rests on `lem` or `ac`, or loads more than a check on a small machine can take. These
# parts do not. AnTT still checks every file with no axiom allowed, so a wrong entry here costs a check and no example.
MATHLIB_PARTS = ("SolverAdapter", "Base/AnyProof.antt", "Base/Nat/Laws.antt", "Base/Real/Carry.antt")
MATHLIB_IMPORTS = 1_200_000


def antt_group(path: str) -> str | None:
    """The library that a file belongs to, or None if it is none of ours."""
    parts = Path(path).parts
    if parts[:2] == ("antt", "third_party"):
        if parts[2] == "cubical":
            return "cubical/lib" if parts[3] == "lib" else "cubical/src"
        return {"lean4": "lean4", "mathlib": "mathlib-port", "iris-lean": "iris-lean", "redtt": "redtt"}.get(parts[2], "other")
    if parts[:3] == ("antt", "port", "seplogic"):
        return "seplogic"
    if parts[:2] == ("antt", "lib"):
        return {"native": "lib/native", "native-text": "lib/native", "reals": "lib/reals", "solver": "lib/solver"}.get(parts[2], "lib/std")
    return None


def antt_sources(
    libraries: Libraries, index: ForbiddenIndex, group_of: Callable[[str], str | None] = antt_group
) -> Iterator[SourceFile]:
    """Every library file that rests on no axiom and is no benchmark's."""
    for folder, module, real in libraries.modules():
        path = real.relative_to(libraries.root).as_posix()
        group = group_of(path)
        if group is None or index.path_reason(path) or index.path_reason(f"{folder}/{module}"):
            continue
        text = libraries.text(real)
        if has_hole(text) or libraries.reaches_an_axiom(folder, module):
            continue
        cost = libraries.imported_chars(folder, module, 10 * CHEAP_IMPORTS)
        yield SourceFile(path, text, group, index, libraries.project(folder, module), cost)


def mathlib_sources(
    libraries: Libraries, index: ForbiddenIndex, parts: Sequence[str] = MATHLIB_PARTS
) -> Iterator[SourceFile]:
    """Files of the big mathlib port that a check can load in seconds."""
    folder = "antt/mathlib"
    base = (libraries.root / folder / "src").resolve()
    mounts = (("mathlib", folder), *libraries.mounts[folder].items())
    # The file is checked as a module of its own that mounts the library. The project names no axiom, so none is let in.
    project = AnttProject("bench", mounts=mounts, native_extensions=libraries.extensions[folder])
    paths = [path for part in parts for path in ([base / part] if part.endswith(".antt") else (base / part).rglob("*.antt"))]
    for path in sorted(paths):
        name = path.relative_to(libraries.root).as_posix()
        text = libraries.text(path)
        if index.path_reason(name) or has_hole(text) or re.search(r"(?m)^\s*(?:pub )?mod \S+\s*$", text):
            continue
        cost = libraries.imported_chars(folder, f"src/{path.relative_to(base).as_posix()}", MATHLIB_IMPORTS)
        if cost <= MATHLIB_IMPORTS:
            yield SourceFile(name, text, "mathlib", index, project, cost)


# How much of the Rattle examples each folder gives.
RATTLE_WEIGHTS = {
    "library/core/proofs": 26, "library/std": 24, "tests/programs": 20, "examples": 15, "third_party": 8, "logic": 7,
}
INVARIANT_FALLBACK = "compiler"  # its Invariants.antt files are used if the folders above have too few


def rattle_paths(root: Path, group: str, seed: int) -> list[Path]:
    paths = [path for path in (root / "rattle" / group).rglob("*.antt") if not path.is_symlink() and "unproved" not in path.as_posix()]
    return sorted(paths, key=lambda path: ordered(seed, path.relative_to(root).as_posix()))


def rattle_source(root: Path, path: Path, group: str, index: ForbiddenIndex) -> SourceFile | None:
    name = path.relative_to(root).as_posix()
    if index.path_reason(name):
        return None
    text = path.read_text(encoding="utf-8")
    if has_hole(text):
        return None
    source = SourceFile(name, text, group, index)
    if "Rattle" not in blank_comments(text):
        source.project = standalone_project(source.file)
    return source


def rattle_style(task: Task) -> str:
    """invariant, field, contract (a generated goal, or a proof from `known`), tactic, or lemma."""
    if task.source.path.endswith("/Invariants.antt"):
        return "invariant"
    if task.hole.kind == "field":
        return "field"
    if _CONTRACT.search(task.signature) or "known." in task.answer:
        return "contract"
    words = {token.text for token in tokenize(task.answer)}
    return "tactic" if "omega only" in task.answer or words & {"grind_qf", "record", "elim", "let"} else "lemma"


# ---- checks


class RecordingChecker(AnttChecker):
    """Counts the runs of the binary. With a log, a build that was cut off takes up what it had already checked."""

    def __init__(self, binary: Path | str | None = None, rattle_dir: Path | str | None = None, log: Path | None = None) -> None:
        super().__init__(binary, rattle_dir)
        self.live = 0
        self.resumed = 0
        self.log = log
        self._lock = threading.Lock()
        self._known: dict[str, tuple[int | None, str]] = {}
        self._binary = sha256(self.binary.read_bytes()) if self.binary and self.binary.is_file() else ""
        if log is not None and log.is_file():
            for line in log.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                self._known[row["key"]] = (row["exit_code"], row["output"])

    def _run(self, arguments: Sequence[str], folder: Path, timeout: float) -> tuple[int | None, str]:
        module = re.sub(r"(?::\d+)+$", "", arguments[-1])  # `antt info` takes `FILE:LINE:COLUMN`
        texts = [(folder / name).read_text(encoding="utf-8") for name in ("antt-project.json", module)]
        key = sha256("\0".join([self._binary, *arguments, *texts]))
        with self._lock:
            if key in self._known:
                self.resumed += 1
                return self._known[key]
        exit_code, output = super()._run(arguments, folder, timeout)
        with self._lock:
            self.live += 1
            if self.log is not None and exit_code is not None:
                self._known[key] = (exit_code, output)
                with open(self.log, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"key": key, "exit_code": exit_code, "output": output}, ensure_ascii=False) + "\n")
        return exit_code, output


def with_answers(source: SourceFile, tasks: Iterable[Task], answer: Callable[[Task], str]) -> str:
    """The whole file with something else in the holes of `tasks`."""
    text = source.text
    for task in sorted(tasks, key=lambda task: -task.hole.start):
        text = text[: task.hole.start] + answer(task) + text[task.hole.end :]
    return text


def check_files(checker: AnttChecker, tasks: Sequence[Task]) -> list[Task]:
    """Those of one file's tasks whose answers AnTT accepts, all in place at once. No task if it refuses the file.

    The text that is checked holds each answer exactly as the example gives it.
    """
    source = tasks[0].source
    text = with_answers(source, tasks, lambda task: task.answer)
    original = [(item.kind, item.name, source.file.signature(item)) for item in source.file.walk()]
    checked = parse(text)
    if original != [(item.kind, item.name, checked.signature(item)) for item in checked.walk()]:
        return []
    return list(tasks) if checker.check_source(text, source.project, CHECK_TIMEOUT).accepted else []


def goal_type(goal: Goal) -> str:
    """What stands behind `⊢`, without the checker's remarks in brackets."""
    text = goal.text.rsplit("⊢", 1)[1]
    return re.split(r"\s{2}\(", " ".join(text.split("\n")[:1]) + "\n")[0].strip() + " " + " ".join(text.split("\n")[1:])


def goals_of_file(checker: AnttChecker, tasks: Sequence[Task]) -> dict[str, str]:
    """The checker's lines for the hole of each task, by key. First one run over the file with all the holes open.

    What gets no goal there is asked alone: a proof further down may need the body that is now a hole.
    """
    source = tasks[0].source
    report = checker.check_with_holes(with_answers(source, tasks, lambda task: task.hole_name), source.project, CHECK_TIMEOUT, max_info=0)
    found: dict[str, list[str]] = defaultdict(list)
    for goal, block in goal_blocks(report.output) if report.fits else ():
        found[goal.declaration.rsplit(".", 1)[-1]].append(block)
    goals = {}
    for task in tasks:
        blocks = found[task.item.name]
        # Two holes under one name cannot be told apart by it.
        if len(blocks) != 1 or sum(other.item.name == task.item.name for other in tasks) != 1:
            blocks = [block for _, block in open_goals(checker, task, task.hole_name).values()]
        if len(blocks) == 1:
            goals[task.key] = blocks[0]
    return goals


def open_goals(checker: AnttChecker, task: Task, term: str) -> dict[str, tuple[Goal, str]]:
    """The goals that `term` leaves open in the task's hole, by hole name. Empty if AnTT refuses the term."""
    hole = task.hole_task()
    report = checker.check_with_holes(hole.prefix + term + hole.suffix, hole.project, hole.timeout, max_info=0)
    return {goal.hole: (goal, block) for goal, block in goal_blocks(report.output)} if report.fits else {}


@dataclass(frozen=True)
class Decomposition:
    """A proof in two steps: the outer goal gives the skeleton, and each open goal gives its subterm."""

    skeleton: Skeleton
    outer_goal: str
    goals: dict[str, str]  # by hole name


SKELETON_TRIES = 3


def decompose(checker: AnttChecker, task: Task, seed: int) -> Decomposition | None:
    """The first split that AnTT confirms: only the named goals are open, all are facts, and the answers close them."""
    choices = [
        item for item in skeletons(task.answer, two_first=pick(seed, f"holes:{task.key}", 3) > 0)
        if len(item.term) < MAX_GOAL_CHARS
    ][:SKELETON_TRIES]
    if not choices:
        return None
    outer = open_goals(checker, task, task.hole_name)
    if set(outer) != {task.hole_name} or len(outer[task.hole_name][1]) > MAX_GOAL_CHARS:
        return None
    for skeleton in choices:
        goals = open_goals(checker, task, skeleton.term)
        if set(goals) != set(skeleton.holes) or any(len(block) > MAX_GOAL_CHARS for _, block in goals.values()):
            continue
        if not all(states_a_fact(f"goal : {goal_type(goal)}") for goal, _ in goals.values()):
            continue
        if checker.grade_term(task.hole_task(), skeleton.filled()).accepted:
            return Decomposition(skeleton, outer[task.hole_name][1], {name: block for name, (_, block) in goals.items()})
    return None


@dataclass(frozen=True)
class Repair:
    mutant: Mutant
    log: str


REPAIR_TRIES = 3


def in_turn(tasks: Iterable[Task]) -> Iterator[tuple[int, Task]]:
    """Each task with a number for `mutants`, so that every kind of mistake comes first equally often.

    Not every proof has a `sym` to lose or a step to drop. Those that have get these kinds.
    """
    used: Counter[str] = Counter()
    for task in tasks:
        kinds = {mutant.kind for mutant in mutants(task.answer)}
        kind = min(kinds, key=lambda name: (used[name], MUTANT_KINDS.index(name)))
        yield used[kind] * len(MUTANT_KINDS) + MUTANT_KINDS.index(kind), task
        used[kind] += 1


def break_and_repair(checker: AnttChecker, task: Task, start: int) -> Repair | None:
    """A mistake that AnTT refuses, with its words, for a task whose own answer it accepts."""
    hole = task.hole_task()
    for mutant in mutants(task.answer, start)[:REPAIR_TRIES]:
        result = checker.grade_term(hole, mutant.term)
        if result.status is Status.REFUSED and result.output.strip():
            return Repair(mutant, result.output) if checker.grade_term(hole, task.answer).accepted else None
    return None


def repair_conversation(task: Task, found: Repair, seed: int) -> list[Message]:
    """The retry as the evaluator asks for it, with the same lemmas for the error, and the accepted answer. The mistake is not learnt."""
    first = build_strict_messages(task.context(seed))
    lemmas = retrieve_error_lemmas(*task.prompt_source, first[-1]["content"], found.log)
    messages = build_strict_repair_messages(first, found.mutant.term, found.log, lemmas)
    messages[2] |= {"supervise": False}
    return [*messages, {"role": "assistant", "content": task.answer}]


# ---- the build


class BuildError(RuntimeError):
    """The corpus cannot be built as asked. Nothing is written."""


@dataclass
class Build:
    records: list[Record] = field(default_factory=list)
    tokens: dict[str, int] = field(default_factory=dict)  # by record id
    assistant_turns: int = 0
    supervised_turns: int = 0
    verified_turns: int = 0
    dropped: Counter[str] = field(default_factory=Counter)
    checks: Counter[str] = field(default_factory=Counter)


def supervised_answers(record: Mapping[str, Any]) -> list[str]:
    return [
        message.get("content") or "" for message in record["messages"]
        if message["role"] == "assistant" and message.get("supervise", True) is not False
    ]


def plain_text(value: Any) -> str:
    """Every string of a JSON value on lines of its own. In JSON text a `\\n` before a word would hide the word."""
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        return "\n".join(f"{key}\n{plain_text(item)}" for key, item in value.items())
    return "\n".join(map(plain_text, value)) if isinstance(value, list) else str(value)


class CorpusBuilder:
    def __init__(
        self,
        rattle_dir: Path,
        index: ForbiddenIndex,
        checker: AnttChecker,
        tokenizer: Any,
        scan: Callable[[str], bool],
        *,
        seed: int = SEED,
        workers: int = 2,
        report: Callable[[str], None] = lambda line: None,
    ) -> None:
        """`scan` says whether a text breaks the hygiene rules."""
        self.root = Path(rattle_dir).resolve()
        self.index = index
        self.checker = checker
        self.tokenizer = tokenizer
        self.scan = scan
        self.seed = seed
        self.workers = workers
        self.report = report
        self.build = Build()
        self.statements: set[str] = set()
        self.answers: Counter[str] = Counter()
        self.ids: set[str] = set()

    # -- one record

    def accept(self, record: Record) -> bool:
        """Tokenize and audit a record, and keep it if all is well. A wrong mask is an error and not a reason to drop."""
        key, messages = record["id"], record["messages"]
        if key in self.ids:
            raise BuildError(f"two records are called {key}")
        reason = self._refusal(record)
        if reason is None:
            example = tokenize_conversation(
                self.tokenizer, messages, max_length=DEFAULT_MAX_LENGTH, thinking_mode="none", verify=True
            )
            reason = "overlong" if example is None else None
        if reason is not None:
            self.build.dropped[reason] += 1
            if reason != "overlong":
                self.report(f"dropped as {reason}: {key}")
            return False
        self.ids.add(key)
        self.build.records.append(record)
        self.build.tokens[key] = len(example.input_ids)
        self.build.assistant_turns += sum(message["role"] == "assistant" for message in messages)
        self.build.supervised_turns += len(supervised_answers(record))
        self.build.verified_turns += len(example.assistant_spans)
        return True

    def _refusal(self, record: Record) -> str | None:
        texts = [message.get("content") or "" for message in record["messages"]]
        if any(unicodedata.normalize("NFC", text) != text for text in texts):
            return "not_nfc"  # the tokenizer would change the answer
        if self.scan(plain_text(record)) or self.scan(json.dumps(record, ensure_ascii=False)):
            return "hygiene"
        if record["bucket"] != "v1_replay" and any("first_of" in answer for answer in supervised_answers(record)):
            return "first_of"
        return None if audit_training_records([record], self.index).passed else "leak_in_context"

    def _record(self, task: Task, bucket: str, kind: str, mode: str, messages: list[Message], checked: str, suffix: str = "") -> Record:
        return {
            "id": f"s1/{bucket}/{kind}/{task.key}{suffix}", "bucket": bucket, "kind": kind, "mode": mode,
            "group": task.source.group, "repo": "rattle", "path": task.source.path, "name": task.item.name,
            "signature": task.signature, "closed_signature": task.closed_signature,
            "antt_verified": bool(checked), "verification_source": f"antt_{checked}" if checked else PINNED_RATTLE,
            "messages": messages,
        }

    # -- helpers

    def _in_order(self, jobs: Iterable[T], work: Callable[[T], Any]) -> Iterator[tuple[T, Any]]:
        """Run `work` on a few threads and give the results in the order of the jobs, however long each took."""
        waiting: deque[tuple[T, Future[Any]]] = deque()
        with ThreadPoolExecutor(self.workers) as pool:
            try:
                for job in jobs:
                    waiting.append((job, pool.submit(work, job)))
                    if len(waiting) >= 4 * self.workers:
                        first, future = waiting.popleft()
                        yield first, future.result()
                while waiting:
                    first, future = waiting.popleft()
                    yield first, future.result()
            finally:
                for _, future in waiting:
                    future.cancel()

    @staticmethod
    def _by_file(tasks: Iterable[Task]) -> list[list[Task]]:
        files: dict[str, list[Task]] = defaultdict(list)
        for task in tasks:
            files[task.source.path].append(task)
        return list(files.values())

    def _new(self, task: Task) -> bool:
        """Whether no example has this statement yet, and only a few have this answer. Marks both as taken."""
        answer = " ".join(task.answer.split())
        if task.statement in self.statements or self.answers[answer] >= MAX_SAME_ANSWER:
            return False
        self.statements.add(task.statement)
        self.answers[answer] += 1
        return True

    def _whole_terms(self, tasks: Sequence[Task], bucket: str, interactive: set[str]) -> int:
        """Examples that ask for a whole proof, from tasks that AnTT can check. Returns how many came of them."""
        verified: list[Task] = []
        for batch, accepted in self._in_order(self._by_file(tasks), lambda batch: check_files(self.checker, batch)):
            self.build.checks["files_checked"] += 1
            self.build.checks["files_accepted"] += bool(accepted)
            if not accepted:
                self.build.dropped["file_not_accepted"] += len(batch)
            verified += accepted
        asked = [task for task in verified if task.key in interactive]
        goals: dict[str, str] = {}
        for _, found in self._in_order(self._by_file(asked), lambda batch: goals_of_file(self.checker, batch)):
            self.build.checks["files_with_open_holes"] += 1
            goals |= found
        sample = [task for task in verified if pick(self.seed, f"sample:{task.key}", 100) < 100 * HOLE_CHECK_SHARE]
        for task, result in self._in_order(sample, lambda task: self.checker.grade_term(task.hole_task(), task.answer)):
            self.build.checks["holes_graded"] += 1
            if not result.accepted:
                raise BuildError(f"{task.key}: accepted in its file, but as a single hole {result.status.value}")
        graded = {task.key for task in sample}
        kept = 0
        for task in verified:
            if task.key not in interactive:
                messages = build_strict_messages(task.context(self.seed), ANSWER_RULES if task.pure else BLOCK_RULES)
            elif task.key in goals and len(goals[task.key]) <= MAX_GOAL_CHARS:
                messages = build_interactive_messages(task.open_context(self.seed), goals[task.key])
            else:
                self.build.dropped["no_goal_shown"] += 1
                continue
            messages = [*messages, {"role": "assistant", "content": task.answer}]
            mode = "interactive" if task.key in interactive else "strict"
            kept += self.accept(self._record(task, bucket, "whole_term", mode, messages, "hole" if task.key in graded else "file"))
        return kept

    def _subholes(self, tasks: Iterable[Task], bucket: str, wanted: int) -> int:
        """Pairs of a split and the terms that close it."""
        kept = 0
        if not wanted:
            return kept
        for task, found in self._in_order(tasks, lambda task: decompose(self.checker, task, self.seed)):
            self.build.checks["splits_tried"] += 1
            if found is None or kept >= wanted or not self._new(task):
                continue
            self.build.checks["splits_confirmed"] += 1
            context = task.open_context(self.seed)
            messages = build_interactive_messages(context, found.outer_goal, split=True)
            messages.append({"role": "assistant", "content": found.skeleton.term})
            kept += self.accept(self._record(task, bucket, "decompose", "interactive", messages, "hole"))
            target = context.target.removesuffix(context.hole) + found.skeleton.term
            for name, part in zip(found.skeleton.holes, found.skeleton.parts):
                if kept >= wanted:
                    break
                messages = build_interactive_messages(replace(context, target=target, hole=name), found.goals[name])
                messages.append({"role": "assistant", "content": part.answer})
                kept += self.accept(
                    self._record(task, bucket, "close_subhole", "interactive", messages, "hole", f"/{name[1:]}")
                    | {"form": part.form}
                )
            if kept >= wanted:
                break
        return kept

    # -- the buckets

    def antt(self, whole: int, subholes: int, repairs: int) -> None:
        """The pure AnTT examples and the repairs. No statement serves twice."""
        libraries = Libraries(self.root)
        sources = [*antt_sources(libraries, self.index), *mathlib_sources(libraries, self.index)]
        pool: dict[str, list[Task]] = {group: [] for group in ANTT_WEIGHTS}
        for source in sources:
            pool[source.group] += tasks_of(source, True, self.seed, max_implicits=TRAINING_NAMED_IMPLICITS)
        for group, tasks in pool.items():
            tasks.sort(key=lambda task: ordered(self.seed, task.key))
        self.report(f"AnTT holes: {({group: len(tasks) for group, tasks in pool.items()})}")

        cheap = [task for task in mixed(pool, ANTT_WEIGHTS) if task.source.cost <= CHEAP_IMPORTS]
        got = self._subholes((task for task in cheap if skeletons(task.answer)), "pure_antt", subholes)
        self.report(f"sub-hole examples: {got} of {subholes}")
        self._need(got, subholes, "sub-hole examples")

        got = self._repairs((task for task in cheap if task.statement not in self.statements), repairs)
        self.report(f"repairs: {got} of {repairs}")
        self._need(got, repairs, "repairs")

        strict = round((whole + subholes) * STRICT_SHARE)
        self._fill_whole_terms(mixed(pool, ANTT_WEIGHTS), "pure_antt", {"strict": strict, "interactive": whole - strict}, ANTT_PER_FILE)

    def _fill_whole_terms(self, tasks: Iterable[Task], bucket: str, wanted: dict[str, int], per_file: int = PER_FILE) -> None:
        """Take tasks until each mode has its number. What AnTT or the audit refuses is made up for in the next round."""
        stream = iter(tasks)
        files: Counter[str] = Counter()
        have = Counter({mode: 0 for mode in wanted})
        while any(have[mode] < number for mode, number in wanted.items()):
            chosen: list[Task] = []
            interactive: set[str] = set()
            for mode, number in wanted.items():
                missing = number - have[mode]
                batch = self._take(stream, missing + missing // 25, files, per_file)
                chosen += batch
                if mode == "interactive":
                    interactive |= {task.key for task in batch}
            if not chosen:
                raise BuildError(f"{bucket}: too few usable holes, {dict(have)} of {wanted}")
            before = len(self.build.records)
            self._whole_terms(chosen, bucket, interactive)
            for record in self.build.records[before:]:
                have[record["mode"]] += 1
            self._trim(before, have, wanted)
            self.report(f"{bucket} whole terms: {dict(have)} of {wanted}")

    def _take(self, stream: Iterator[Task], number: int, files: Counter[str], per_file: int) -> list[Task]:
        """The next tasks with new statements, not too many of one file."""
        taken: list[Task] = []
        while len(taken) < number and (task := next(stream, None)) is not None:
            if files[task.source.path] < per_file and self._new(task):
                files[task.source.path] += 1
                taken.append(task)
        return taken

    def _trim(self, begin: int, have: Counter[str], wanted: Mapping[str, int]) -> None:
        """Give back what is over the number of a mode, last first."""
        for i in range(len(self.build.records) - 1, begin - 1, -1):
            record = self.build.records[i]
            if have[record["mode"]] > wanted[record["mode"]]:
                have[record["mode"]] -= 1
                self._forget(i)

    def _forget(self, i: int) -> None:
        record = self.build.records.pop(i)
        self.ids.discard(record["id"])
        del self.build.tokens[record["id"]]
        supervised = len(supervised_answers(record))
        self.build.assistant_turns -= sum(message["role"] == "assistant" for message in record["messages"])
        self.build.supervised_turns -= supervised
        self.build.verified_turns -= supervised

    @staticmethod
    def _need(got: int, wanted: int, what: str) -> None:
        if got != wanted:
            raise BuildError(f"only {got} of {wanted} {what}")

    def _repairs(self, tasks: Iterable[Task], wanted: int) -> int:
        kept = 0
        for (_, task), found in self._in_order(in_turn(tasks), lambda job: break_and_repair(self.checker, job[1], job[0])):
            self.build.checks["repairs_tried"] += 1
            if found is None or not self._new(task):
                continue
            self.build.checks["refusals_captured"] += 1
            messages = repair_conversation(task, found, self.seed)
            kept += self.accept(
                self._record(task, "error_fix", "repair", "strict", messages, "hole") | {"mistake": found.mutant.kind}
            )
            if kept >= wanted:
                break
        return kept

    def rattle(self, wanted: int) -> None:
        """Contract proofs, loop invariants, tactics and lemmas of the Rattle tree."""
        invariants = round(wanted * INVARIANT_SHARE)
        subholes = round(wanted * RATTLE_SUBHOLE_SHARE)
        styles = {
            "field": round(wanted * FIELD_SHARE), "contract": round(wanted * CONTRACT_SHARE), "tactic": round(wanted * TACTIC_SHARE),
        }
        styles["lemma"] = wanted - invariants - subholes - sum(styles.values())

        groups = [*RATTLE_WEIGHTS, INVARIANT_FALLBACK]
        paths = {group: rattle_paths(self.root, group, self.seed) for group in groups}
        sources: dict[Path, SourceFile | None] = {}

        def load(group: str, path: Path) -> SourceFile | None:
            if path not in sources:
                sources[path] = rattle_source(self.root, path, group, self.index)
            return sources[path]

        # What speaks of a loop's state comes first, and the listed folders come before the fallback.
        listed: dict[bool, list[Task]] = {True: [], False: []}
        for group in groups:
            loaded = [source for path in paths[group] if path.name == "Invariants.antt" and (source := load(group, path)) is not None]
            for field_hole, chosen in listed.items():
                tasks = [task for source in loaded for task in tasks_of(source, False, self.seed, field_hole)]
                chosen += sorted(tasks, key=lambda task: ordered(self.seed, task.key))
        for chosen in listed.values():
            chosen.sort(key=lambda task: re.search(r"\bnow\b", task.answer) is None)
        self.report(f"invariants: {len(listed[False])} usable holes, and {len(listed[True])} in fields")
        done = self._pinned(listed[True], invariants // 4)
        self._need(done + self._pinned(listed[False], invariants - done), invariants, "loop invariants")

        # Files that AnTT checks alone. They give the bucket's sub-holes and its goals.
        alone = [
            source for group in RATTLE_WEIGHTS for path in paths[group]
            if path.name != "Invariants.antt" and (source := load(group, path)) is not None and source.project is not None
        ]
        standalone = [task for source in alone for task in tasks_of(source, False, self.seed) if task.standalone]
        standalone.sort(key=lambda task: ordered(self.seed, task.key))
        self.report(f"Rattle holes that AnTT checks alone: {len(standalone)}")
        done = self._subholes((task for task in standalone if skeletons(task.answer)), "rattle_proof", subholes)
        styles["lemma"] += subholes - done  # too few of them split; the count is in the manifest
        rest = [task for task in standalone if self._new(task)][: max(2, wanted // 16)]
        open_ = {task.key for i, task in enumerate(rest) if i % 2}
        styles["lemma"] -= self._whole_terms(rest, "rattle_proof", open_)

        for style, number in styles.items():
            pool = {
                group: self._styled(group, [path for path in paths[group] if path.name != "Invariants.antt"], load, style)
                for group in RATTLE_WEIGHTS
            }
            got = self._pinned(mixed(pool, RATTLE_WEIGHTS), number)
            self.report(f"Rattle {style}: {got} of {number}")
            self._need(got, number, f"Rattle examples of the style {style}")

    def _styled(
        self, group: str, paths: Sequence[Path], load: Callable[[str, Path], SourceFile | None], style: str, per_file: int = PER_FILE
    ) -> Iterator[Task]:
        for path in paths:
            source = load(group, path)
            wanted = {"contract": r"known|-goal|-needs", "field": r"\brecord\b"}.get(style, "")
            if source is None or not re.search(wanted, source.text):
                continue
            tasks = tasks_of(source, False, self.seed, field_hole=style == "field")
            yield from islice((task for task in tasks if rattle_style(task) == style), per_file)

    def _pinned(self, tasks: Iterable[Task], wanted: int) -> int:
        """Examples whose proof the pinned commit vouches for."""
        kept = 0
        for task in tasks:
            if kept >= wanted:
                break
            if not self._new(task):
                continue
            messages = [*build_strict_messages(task.context(self.seed), BLOCK_RULES), {"role": "assistant", "content": task.answer}]
            kind = "record_field" if task.hole.kind == "field" else "whole_term"
            kept += self.accept(self._record(task, "rattle_proof", kind, "strict", messages, "") | {"style": rattle_style(task)})
        return kept

    def replay(self, rows: Iterable[Mapping[str, Any]], wanted: int, held_out: str = "") -> None:
        families = {
            family: iter(sorted(found, key=lambda row: ordered(self.seed, row["id"])))
            for family, found in replay_rows(rows, held_out).items()
        }
        kept = 0
        for row in mixed(families, REPLAY_FAMILIES):
            if kept >= wanted:
                break
            kept += self.accept(replay_record(row))
        self._need(kept, wanted, "replayed conversations")

    def run(self, target_size: int, v1_rows: Iterable[Mapping[str, Any]], held_out: str = "") -> Build:
        counts = allocation(target_size)
        subholes = round(counts["pure_antt"] * SUBHOLE_SHARE)
        # The part that takes long comes last, so that a bucket that cannot be filled shows at once.
        self.replay(v1_rows, counts["v1_replay"], held_out)
        self.rattle(counts["rattle_proof"])
        self.antt(counts["pure_antt"] - subholes, subholes, counts["error_fix"])
        self.build.records.sort(key=lambda record: ordered(self.seed, record["id"]))
        check_shares(Counter(record["bucket"] for record in self.build.records))
        return self.build


def mixed(pool: Mapping[str, Iterable[T]], weights: Mapping[str, float]) -> Iterator[T]:
    """Draw from several streams in the proportion of their weights. A dry stream leaves its share to the others."""
    streams = {group: iter(items) for group, items in pool.items()}
    drawn = {group: 0 for group in streams}
    while streams:
        group = min(streams, key=lambda name: ((drawn[name] + 1) / weights[name], name))
        try:
            item = next(streams[group])
        except StopIteration:
            del streams[group]
            continue
        drawn[group] += 1
        yield item


def check_shares(counts: Mapping[str, int]) -> dict[str, float]:
    """The share of each bucket. Raises if one is off by more than the tolerance."""
    total = sum(counts.values())
    shares = {bucket: counts.get(bucket, 0) / total for bucket in SHARES} if total else {}
    if not shares or set(counts) - set(SHARES) or any(abs(shares[bucket] - SHARES[bucket]) > SHARE_TOLERANCE for bucket in SHARES):
        raise BuildError(f"the buckets are off: {dict(counts)}")
    return shares
