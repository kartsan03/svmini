"""Choose the declarations above a hole that a proof of its goal is most likely to need.

A long file has more signatures above a hole than a prompt has room for, and the lemma that closes a goal is often far
away. So relevance decides, and not distance alone: BM25 over the symbols of each signature and the words of its name,
together with how much of a lemma's conclusion the goal mentions at all. A name that the target or the goal uses comes
before everything else. The extractor fills its budget in the order of `most_needed`, and `for_error` finds what a refused
answer was missing.

* Only the text above the hole is read. The cut comes before the parser, as in the extractor. Of a declaration with a hole
  of its own only the signature counts.
* The same input gives the same order on every machine: no hashing, no clock, no randomness.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property
import math
import re

from svmini.extractor import (
    CLOSERS, OPENERS, AnttFile, Declaration, ExtractedContext, ExtractorOptions, cut_at_hole, estimate_tokens,
    extract_context, find_top, has_hole, parse, states_a_fact, tokenize,
)

HOLE_MARK = "?here"  # stands for the hole while the text above it is read, whatever other holes there are
BM25_K1, BM25_B = 1.2, 0.4  # signatures are short, so their length says little
NEAR_WEIGHT, NEAR_ITEMS = 1.0, 15  # helpers of the target tend to stand right above it
USE_WEIGHT = 0.3
ERROR_WEIGHT = 3.0  # of a word in the checker's error, as much as one of the statement itself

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


def error_symbols(error: str) -> list[str]:
    """The names and operators that the checker's error quotes, without those of its warnings and of its advice on imports."""
    found = []
    for line in error.split("\n"):
        if ": warning: " not in line:
            for span in re.findall(r"`([^`]+)(?:`|$)", line.partition(" is not in scope")[0]):
                found += symbols(span)
    return list(dict.fromkeys(found))


def _stripped(text: str) -> str:
    """Lines without their indentation, so that a signature is found in a prompt wherever it stands there."""
    return "\n" + "\n".join(line.strip() for line in text.split("\n")) + "\n"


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

    def __init__(self, prefix: str, file: AnttFile | None = None) -> None:
        """`file` is `parse(prefix + "?")`, if the caller has it already."""
        self.file = parse(prefix + "?") if file is None else file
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
        proofs = (self.file.body(item) for item in self.items if item.kind == "definition")
        bodies = Counter(token.text for proof in proofs if not has_hole(proof) for token in tokenize(proof))
        counts = [math.log1p(bodies[lemma.name]) for lemma in self.lemmas]
        top = max(counts, default=0.0) or 1.0
        return [count / top for count in counts]

    @cached_property
    def _beside(self) -> str:
        """What the prompt shows of the target beside its signature: parameters of the blocks around it, and its clauses."""
        if self.target is None:
            return ""
        return "\n".join([*(parent.parameters for parent in self.target.ancestors()), self.file.body(self.target)])

    def _error_words(self, error: str) -> list[str]:
        """What an error quotes. Of a name that does not exist, `suc_mul`, the parts count, since a real one may be close."""
        words = []
        for word in error_symbols(error):
            if self.target is None or word != self.target.name.strip("◌"):
                words += [word] if word in self._rarity else [word, *name_words(word)]
        return list(dict.fromkeys(words))

    def _query(self, target: str, beside: str, goal: str, error: str) -> tuple[Counter[str], set[str], set[str]]:
        """Weighted words, the words of the statement alone, and every name that is written out."""
        view = GoalView.read(goal)
        bound = _bound_names([token.text for token in tokenize(f"{beside}\n{target}")]) | set(view.names)
        wide = symbols(target, bound) + symbols(beside, bound) + symbols(view.hypotheses, bound)
        narrow = symbols(view.statement or conclusion(_type_of(target)), bound)
        weights = Counter(dict.fromkeys(wide, 1.0))
        for word in dict.fromkeys(narrow):
            weights[word] += 2.0
        quoted = [word for word in self._error_words(error) if word not in bound]
        weights.update(dict.fromkeys(quoted, ERROR_WEIGHT))
        for word in list(weights):
            if word in _SPOKEN:
                weights[_SPOKEN[word]] += 0.5 * weights[word]
        return weights, set(narrow), {*wide, *narrow, *quoted}

    def _order(self, goal: str = "", target: str | None = None, error: str = "") -> list[tuple[int, RankedLemma]]:
        """All declarations with their places in `lemmas`, best first."""
        beside = self._beside if target is None else ""
        if target is None:
            target = self.file.signature(self.target) if self.target else ""
        if not self.lemmas:
            return []
        query, statement, written = self._query(target, beside, goal, error)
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
        return [(i, ranked[i]) for i in order]

    def rank(self, goal: str = "", target: str | None = None) -> list[RankedLemma]:
        """All declarations, best first. `goal` is the checker's block for the hole, if there is one."""
        return [entry for _, entry in self._order(goal, target)]

    def _needed_types(self, texts: Iterable[str]) -> set[int]:
        """Places of the `data` and `record` types that `texts` name, by a constructor or a field too, and of those behind them."""
        types = {i: self.lemmas[i].signature for i, item in enumerate(self.items) if item.kind in ("data", "record")}
        members = {}
        for i, text in types.items():
            heads = [line[: found[1]] for line in text.split("\n")[1:] if (found := find_top(line, ":"))]
            members[i] = {self.lemmas[i].name} | {token.text for head in heads for token in tokenize(head)}
        needed: set[int] = set()
        waiting = list(texts)
        while waiting:
            words = {token.text for token in tokenize(waiting.pop())}
            found = {i for i in types if i not in needed and members[i] & words}
            needed |= found
            waiting += [types[i] for i in sorted(found)]
        return needed

    def most_needed(self, goal: str = "") -> list[Declaration]:
        """The declarations in the order in which a prompt needs them. First come the types and names of the target."""
        order = self._order(goal)
        view = GoalView.read(goal)
        target = self.file.signature(self.target) if self.target else ""
        needed = self._needed_types([target, self._beside, view.hypotheses, view.statement])

        def worth(i: int, entry: RankedLemma) -> int:
            return 3 if i in needed else 2 if entry.named else 1 if self.items[i].kind in ("data", "record") else 0

        return [self.items[i] for i, entry in sorted(order, key=lambda pair: -worth(*pair))]

    def for_error(
        self,
        error: str,
        goal: str = "",
        shown: str = "",
        *,
        top_k: int = 8,
        max_tokens: int = 512,
        count_tokens: Callable[[str], int] = estimate_tokens,
    ) -> list[str]:
        """Signatures that share a telling word with the checker's error and that the prompt `shown` lacks, best first."""
        # What stands in more than half of the declarations, such as `≡`, says nothing about what is missing.
        telling = {word for word in self._error_words(error) if self._rarity.get(word, 0.0) >= math.log(2)}
        telling |= {_SPOKEN[word] for word in telling if word in _SPOKEN}
        seen = _stripped(shown)
        around = {id(parent) for parent in self.target.ancestors()} if self.target else set()
        chosen, left = [], max_tokens
        for i, entry in self._order(goal, error=error) if telling else ():
            if len(chosen) == top_k:
                break
            item, signature = self.items[i], entry.lemma.signature
            if item.kind in ("fixity", "other") or not telling & self._documents[i].keys() or _stripped(signature) in seen:
                continue
            if item.kind == "definition" and any(id(parent) not in around for parent in item.ancestors()):
                signature = self.file.closed_signature(item)  # its block, with the parameters, is not to be seen here
            signature = "\n".join(line[item.indent :] if not line[: item.indent].strip() else line for line in signature.split("\n"))
            cost = count_tokens(signature + "\n")
            if cost <= left:
                chosen.append(signature)
                left -= cost
        return chosen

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


def focused_context(prefix: str, goal: str = "", options: ExtractorOptions = ExtractorOptions()) -> ExtractedContext:
    """`extract_context` for the hole behind `prefix`, whatever other holes stand above it."""
    return extract_context(prefix + HOLE_MARK, HOLE_MARK, options, goal)
