"""Choose the declarations above a hole that a proof of its goal is most likely to need.

`svmini.extractor` drops what stands farthest from the hole when a file is too long for the prompt. The lemma that closes
a goal is often far away, so here relevance decides: BM25 over the symbols of each signature and the words of its name,
together with how much of a lemma's conclusion the goal mentions at all. A name that the target or the goal uses comes
before everything else.

* Only the text above the hole is read. The cut comes before the parser, as in the extractor.
* The same input gives the same order on every machine: no hashing, no clock, no randomness.
* `focused_context` keeps the prompt in the format of the extractor, with the chosen signatures in the order of the file.
  `rank` and `select` give them best first.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
import math
import re

from svmini.extractor import (
    CLOSERS, OPENERS, Declaration, ExtractedContext, ExtractorOptions, cut_at_hole, estimate_tokens, extract_context,
    find_top, has_hole, parse, states_a_fact, tokenize,
)

HOLE_MARK = "?here"  # stands for the hole while the text above it is read, whatever other holes there are
UNLIMITED = 10**9
BM25_K1, BM25_B = 1.2, 0.4  # signatures are short, so their length says little
NEAR_WEIGHT, NEAR_ITEMS = 1.0, 15  # helpers of the target tend to stand right above it
USE_WEIGHT = 0.3

_NOISE = {*OPENERS, *CLOSERS, *".;,@\"«»", ":", "=", "→", "λ", "|", "↦", "×", "Type", "let", "in", "_", "ℓ", "𝓁"}
_RELATIONS = {"≡", "≢", "≤", "<", "≥", ">", "↔", "∈", "∉", "⊆", "≃", "∣"}
_LISTED = ("data", "record", "axiom", "definition", "fixity", "other")  # what the extractor lists above a hole
# How the libraries spell a symbol inside a name: `suc-mul`, `take-append-drop`, `div-eq_of_lt-le`.
_SPOKEN = {
    "+": "add", "*": "mul", "-": "sub", "∸": "sub", "/": "div", "%": "mod", "^": "pow", "<": "lt", "≤": "le", "++": "append",
    "∷": "cons", "[]": "nil", "0": "zero", "1": "one", "∣": "dvd", "∈": "mem",
}


# ---- words


def _bound_names(texts: Sequence[str]) -> set[str]:
    """Names that a binder introduces: `(n m : ℕ)`, `{A : Type 0}`, `λ x y. e`."""
    found: set[str] = set()
    for i, word in enumerate(texts):
        if word not in OPENERS and word != "λ":
            continue
        names = []
        for follower in texts[i + 1 :]:
            if follower in (":", ".") or follower in OPENERS or follower in CLOSERS:
                if follower == ("." if word == "λ" else ":"):
                    found.update(names)
                break
            names.append(follower)
    return found


def symbols(text: str, bound: Iterable[str] = ()) -> list[str]:
    """The constants of a type: every word but brackets, arrows and variables. `◌+◌` counts as `+`."""
    texts = [token.text for token in tokenize(text)]
    skipped = _NOISE | _bound_names(texts) | set(bound)
    return [word.strip("◌") or word for word in texts if word not in skipped and not word.startswith("?")]


def name_words(name: str) -> list[str]:
    return [word for word in re.split(r"[-_.◌]+", name) if word]


def conclusion(type_: str) -> str:
    """What stands behind the last arrow outside of brackets."""
    depth, start = 0, 0
    for token in tokenize(type_):
        if token.text in CLOSERS:
            depth = max(0, depth - 1)
        elif token.text in OPENERS:
            depth += 1
        elif token.text == "→" and depth == 0:
            start = token.end
    return type_[start:].strip()


def _type_of(signature: str) -> str:
    found = find_top(signature, ":")
    return signature[found[1] + 1 :] if found else signature


@dataclass(frozen=True)
class GoalView:
    """The checker's lines for one goal, read apart: names and types of the local context, and what is to be shown."""

    names: tuple[str, ...]
    hypotheses: str
    statement: str

    @classmethod
    def read(cls, goal: str) -> GoalView:
        above, mark, below = goal.rpartition("⊢")
        if not mark:
            return cls((), "", "")
        statement = []
        for line in below.split("\n"):
            # The checker's remarks follow two spaces and a bracket, or stand on lines of their own.
            text = re.split(r"\s{2,}\(", line, maxsplit=1)[0]
            if statement and not line.startswith("    "):
                break
            statement.append(text.strip())
        names, types = [], []
        for line in above.split("\n"):
            found = re.match(r"\s+(\S+(?: \S+)*?) : (.+)$", line)
            if found:
                names += found[1].split()
                types.append(found[2])
            elif line.startswith("     ") and types:  # a long type goes on
                types.append(line.strip())
        return cls(tuple(names), "\n".join(types), " ".join(statement).strip())


# ---- the ranker


@dataclass(frozen=True)
class Lemma:
    name: str
    signature: str  # as the prompt shows it
    line: int  # 1-based
    is_fact: bool  # a lemma, or else a type, a function or a notation


@dataclass(frozen=True)
class RankedLemma:
    lemma: Lemma
    score: float
    named: bool  # the target or the goal uses its name


class LemmaRanker:
    """The declarations above one hole. `prefix` is the text above it, and nothing else is ever read."""

    def __init__(self, prefix: str) -> None:
        self.prefix = prefix
        self.file = parse(prefix + "?")
        last = len(self.file.lines)
        path = [item for item in self.file.walk() if item.start < last <= item.end]
        self.target = path[-1] if path and path[-1].kind == "definition" else None
        self.items: list[Declaration] = []
        self.lemmas: list[Lemma] = []
        around = {id(item) for item in path}
        for item in self.file.walk():
            if id(item) in around or item.kind not in _LISTED:
                continue
            whole = item.kind not in ("axiom", "definition")
            signature = self.file.source(item.start, item.end if whole else item.signature_end)
            if signature and not has_hole(signature):
                self.items.append(item)
                self.lemmas.append(Lemma(item.name, signature, item.start + 1, not whole and states_a_fact(signature)))

    @classmethod
    def from_source(cls, text: str, hole: str | None = None) -> LemmaRanker:
        """For a file with a hole in it. What stands at the hole or below it is cut off before anything is read."""
        return cls(cut_at_hole(text, hole).prefix)

    @cached_property
    def _documents(self) -> list[Counter[str]]:
        return [
            Counter([*symbols(_type_of(lemma.signature)), *name_words(lemma.name), lemma.name]) for lemma in self.lemmas
        ]

    @cached_property
    def _conclusions(self) -> list[set[str]]:
        return [set(symbols(conclusion(_type_of(lemma.signature)), self._bound(lemma))) for lemma in self.lemmas]

    @staticmethod
    def _bound(lemma: Lemma) -> set[str]:
        return _bound_names([token.text for token in tokenize(lemma.signature)])

    @cached_property
    def _rarity(self) -> dict[str, float]:
        count = Counter(word for document in self._documents for word in document)
        total = len(self._documents)
        return {word: math.log(1 + (total - n + 0.5) / (n + 0.5)) for word, n in count.items()}

    @cached_property
    def _uses(self) -> list[float]:
        """How often the finished proofs above name each declaration, on a scale from 0 to 1."""
        bodies = Counter(
            token.text for item in self.items if item.kind == "definition" for token in tokenize(self.file.body(item))
        )
        counts = [math.log1p(bodies[lemma.name]) for lemma in self.lemmas]
        top = max(counts, default=0.0) or 1.0
        return [count / top for count in counts]

    def _query(self, target: str, goal: str) -> tuple[Counter[str], set[str], set[str]]:
        """Weighted words, the words of the statement alone, and every name that is written out."""
        view = GoalView.read(goal)
        bound = _bound_names([token.text for token in tokenize(target)]) | set(view.names)
        wide = symbols(target, bound) + symbols(view.hypotheses, bound)
        narrow = symbols(view.statement or conclusion(_type_of(target)), bound)
        weights = Counter(dict.fromkeys(wide, 1.0))
        for word in dict.fromkeys(narrow):
            weights[word] += 2.0
        for word in list(weights):
            if word in _SPOKEN:
                weights[_SPOKEN[word]] += 0.5 * weights[word]
        return weights, set(narrow), set(wide) | set(narrow)

    def rank(self, goal: str = "", target: str | None = None) -> list[RankedLemma]:
        """All declarations, best first. `goal` is the checker's block for the hole, if there is one."""
        if target is None:
            target = self.file.signature(self.target) if self.target else ""
        if not self.lemmas:
            return []
        query, statement, written = self._query(target, goal)
        lengths = [sum(document.values()) for document in self._documents]
        average = sum(lengths) / len(lengths)
        base = []
        for document, length in zip(self._documents, lengths):
            norm = BM25_K1 * (1 - BM25_B + BM25_B * length / average)
            base.append(sum(
                weight * self._rarity[word] * document[word] * (BM25_K1 + 1) / (document[word] + norm)
                for word, weight in sorted(query.items()) if word in document
            ))
        top = max(base) or 1.0
        ranked = []
        for i, lemma in enumerate(self.lemmas):
            words = self._conclusions[i]
            weight = sum(self._rarity.get(word, 0.0) for word in sorted(words))
            known = sum(self._rarity.get(word, 0.0) for word in sorted(words & written))
            score = base[i] / top + (known / weight if weight else 0.0)
            score += 0.25 * bool(words & statement & _RELATIONS)
            score += USE_WEIGHT * self._uses[i]
            score += NEAR_WEIGHT * math.exp((i + 1 - len(self.lemmas)) / NEAR_ITEMS)
            if self.items[i].kind in ("fixity", "other"):
                score *= 0.25  # no proof can name one
            ranked.append(RankedLemma(lemma, round(score, 9), lemma.name.strip("◌") in written))
        order = sorted(range(len(ranked)), key=lambda i: (not ranked[i].named, -ranked[i].score, -i))
        return [ranked[i] for i in order]

    def select(
        self,
        goal: str = "",
        target: str | None = None,
        *,
        top_k: int = 40,
        max_tokens: int = 1536,
        count_tokens: Callable[[str], int] = estimate_tokens,
    ) -> list[RankedLemma]:
        """The best declarations that fit into the budget together, best first. One that is too long is passed over."""
        chosen, left = [], max_tokens
        for entry in self.rank(goal, target):
            if len(chosen) == top_k:
                break
            cost = count_tokens(entry.lemma.signature + "\n")
            if cost <= left:
                chosen.append(entry)
                left -= cost
        return chosen


def select_lemmas(text: str, goal: str = "", hole: str | None = None, **limits) -> list[RankedLemma]:
    """The declarations above a hole of `text` that fit its goal, best first. See `LemmaRanker.select`."""
    return LemmaRanker.from_source(text, hole).select(goal, **limits)


# ---- the prompt's context


def _emptied_blocks(items: Iterable[Declaration], dropped: set[int]) -> list[Declaration]:
    """Blocks with nothing left in them. Without its body `mod M where` would read as the header of the whole file."""
    found = []

    def is_empty(item: Declaration) -> bool:
        if item.kind not in ("block", "mutual"):
            return id(item) in dropped
        empty = all([is_empty(child) for child in item.children])
        if empty:
            found.append(item)
        return empty

    for item in items:
        is_empty(item)
    return found


def focused_context(
    prefix: str, goal: str = "", options: ExtractorOptions = ExtractorOptions(), ranker: LemmaRanker | None = None
) -> ExtractedContext:
    """`extract_context` for the hole behind `prefix`, but over budget the least relevant signatures go first.

    A file that fits as a whole comes out exactly as the extractor gives it.
    """
    count = options.count_tokens or estimate_tokens
    whole = extract_context(prefix + HOLE_MARK, HOLE_MARK, replace(options, max_tokens=UNLIMITED))
    if count(whole.render()) <= options.max_tokens:
        return whole
    ranker = ranker if ranker is not None and ranker.prefix == prefix else LemmaRanker(prefix)
    order = ranker.rank(goal)
    places = {id(lemma): item for lemma, item in zip(ranker.lemmas, ranker.items)}
    examples = replace(options, max_tokens=UNLIMITED, max_examples=options.min_examples)

    def context(kept: Sequence[RankedLemma]) -> ExtractedContext:
        shown = {id(places[id(entry.lemma)]) for entry in kept}
        dropped = [item for item in ranker.items if id(item) not in shown]
        lines = list(ranker.file.lines)
        for item in [*dropped, *_emptied_blocks(ranker.file.items, {id(item) for item in dropped})]:
            lines[item.start : item.end] = [""] * (item.end - item.start)
        text = "\n".join(lines).removesuffix("?") + HOLE_MARK
        found = extract_context(text, HOLE_MARK, examples)
        return replace(found, examples=near, omitted=len(dropped))

    near = whole.examples[-options.min_examples :] if options.min_examples else ()
    while True:
        left = options.max_tokens - count(context(()).render())
        if left > 0 or not near:
            break
        near = near[1:]
    kept: list[RankedLemma] = []
    for entry in order:
        cost = count(entry.lemma.signature + "\n")
        if cost <= left:
            kept.append(entry)
            left -= cost
    found = context(kept)
    while kept and (excess := count(found.render()) - options.max_tokens) > 0:  # headers of blocks were not counted
        while kept and excess > 0:
            excess -= count(kept.pop().lemma.signature + "\n")
        found = context(kept)
    return found
