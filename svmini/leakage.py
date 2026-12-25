"""Keep ProofBench, rat-sdk, the dev set and RattleBench-1000 out of the training data.

A training record is refused if its source file, its name or its statement is that of a frozen task. The
statement is compared as text, up to renaming of bound variables, and by 6-token n-grams. A record that gives
nothing to compare is refused too.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
import json
from pathlib import Path
import re

from svmini.extractor import (
    CLOSERS, OPENERS, AnttFile, Declaration, Token, blank_comments, parse, tokenize,
)
from svmini.proofbench import load_proofbench

# Alias in `antt/lib` -> the file that it links to. Both spellings are refused, and so is whatever resolves to them.
BLACKLISTED_FILES = {
    "antt/lib/src/Nat.antt": "antt/third_party/lean4/lib/src/Nat.antt",
    "antt/lib/src/Fin.antt": "antt/third_party/lean4/lib/src/Fin.antt",
    "antt/lib/src/Int.antt": "antt/third_party/cubical/lib/src/Int.antt",
    "antt/lib/src/List.antt": "antt/third_party/lean4/lib/src/List.antt",
    "antt/lib/native/src/List.antt": "antt/lib/native/src/List.antt",
}
BLACKLISTED_PATHS = frozenset(BLACKLISTED_FILES) | frozenset(BLACKLISTED_FILES.values())
TEST_ONLY_REPO = "rat-sdk"
RATTLEBENCH = Path(__file__).resolve().parents[1] / "benchmarks" / "rattlebench_1000.jsonl"

NGRAM = 6
# Two statements are near copies if they share this part of all their n-grams, or if one contains nearly all of
# the other's. The second rule needs a longer statement, since short ones are contained in many.
NEAR_COPY = 0.6
CONTAINED = 0.9
CONTAINED_MIN_NGRAMS = 10

_ASCII = {
    "->": "→", "=>": "↦", "|->": "↦", "<=": "≤", ">=": "≥", "/=": "≢", "!=": "≢", "<->": "↔", "\\": "λ", "fun": "λ",
    "Nat": "ℕ", "𝓁": "ℓ",
}
_MARK_WORDS = {"instance", "pattern", "unfoldable", "abbrev", "pub", "axiom", "theorem", "lemma"}


# ---- signatures


def _statement(signature: str) -> tuple[list[str], list[Token], str]:
    """Level names, the tokens of the type, and the comment-free text. Marks and the name are dropped."""
    text = blank_comments(signature)
    tokens = tokenize(text)
    depth, colon = 0, None
    for i, token in enumerate(tokens):
        if token.text in CLOSERS:
            depth -= 1
        elif token.text in OPENERS:
            depth += 1
        elif depth == 0 and token.text == ":":
            colon = i
            break
    if colon is None:
        # A bare type. Marks can still stand in front of it.
        return [], [token for token in tokens if token.text not in _MARK_WORDS], text
    levels = [t.text for t in tokens[:colon] if t.text not in _MARK_WORDS and t.text not in OPENERS and t.text not in CLOSERS]
    return levels[1:], tokens[colon + 1 :], text


def _symbol(token: Token) -> str:
    return _ASCII.get(token.text, token.text)


def normalize_antt_signature(sig: str) -> str:
    """The statement alone: no comments, marks, name or levels; one space between tokens; one spelling."""
    return " ".join(_symbol(token) for token in _statement(sig)[1])


def alpha_canonicalize_antt_signature(sig: str) -> str:
    """`normalize_antt_signature` up to the names of bound variables and the grouping of binders.

    `(n m : ℕ) → n ≡ m`, `(a : ℕ) (b : ℕ) → a ≡ b` and `(a : ℕ) → (b : ℕ) → a ≡ b` all give
    `(v0 : ℕ) (v1 : ℕ) → v0 ≡ v1`, apart from the spaces.
    """
    levels, tokens, text = _statement(sig)
    out: list[str] = []
    binder_ends: set[int] = set()  # places in `out`; the arrow behind one is dropped before another binder
    counter = 0

    def fresh() -> str:
        nonlocal counter
        counter += 1
        return f"v{counter - 1}"

    def closing(i: int) -> int:
        depth = 0
        for j in range(i, len(tokens)):
            depth += (tokens[j].text in OPENERS) - (tokens[j].text in CLOSERS)
            if depth == 0:
                return j
        return len(tokens)

    def binder_names(i: int, end: int) -> list[str] | None:
        """The names of a group `(x y : T)` that opens at `i`."""
        names = []
        for token in tokens[i + 1 : end]:
            if token.text == ":":
                return names or None
            if token.text in OPENERS or token.text in CLOSERS or token.text in ("=", ".", ",", ";"):
                return None
            names.append(token.text)
        return None

    def visit(i: int, end: int, scope: dict[str, str]) -> None:
        scope = dict(scope)
        while i < end:
            token = tokens[i]
            if token.text in OPENERS:
                close = min(closing(i), end)
                names = binder_names(i, close)
                if names is None:
                    out.append(token.text)
                    visit(i + 1, close, scope)
                    out.append(OPENERS[token.text])
                else:
                    if out and out[-1] == "→" and len(out) - 2 in binder_ends:
                        out.pop()
                    bound = {}
                    for name in names:
                        bound[name] = "_" if name == "_" else fresh()
                        out.extend([token.text, bound[name], ":"])
                        visit(i + len(names) + 2, close, scope)
                        binder_ends.add(len(out))
                        out.append(OPENERS[token.text])
                    scope.update(bound)
                i = close + 1
                continue
            if token.text in ("λ", "\\", "fun"):
                out.append("λ")
                i += 1
                while i < end and tokens[i].text not in (".", "=>", "↦", *OPENERS):
                    scope[tokens[i].text] = fresh()
                    out.append(scope[tokens[i].text])
                    i += 1
                continue
            is_field = i > 0 and tokens[i - 1].text == "." and tokens[i - 1].end == token.start and (
                i > 1 and tokens[i - 2].end == tokens[i - 1].start
            )
            is_label = i > 0 and tokens[i - 1].text == "{" and i + 1 < end and tokens[i + 1].text == "="
            symbol = _symbol(token)
            out.append(symbol if is_field or is_label else scope.get(token.text, symbol))
            i += 1

    visit(0, len(tokens), {name: f"l{i}" for i, name in enumerate(dict.fromkeys(levels))})
    return " ".join(out)


def signature_ngrams(sig: str, n: int = NGRAM) -> frozenset[tuple[str, ...]]:
    """The n-grams of the canonical statement. Empty for a statement of fewer than `n` tokens."""
    words = alpha_canonicalize_antt_signature(sig).split()
    return frozenset(tuple(words[i : i + n]) for i in range(len(words) - n + 1))


# ---- the index


@dataclass(frozen=True)
class Statement:
    origin: str  # proofbench, rat-sdk, dev or rattlebench
    name: str


def named_declarations(file: AnttFile) -> Iterator[Declaration]:
    return (item for item in file.walk() if item.name and item.kind in ("definition", "axiom", "data", "record"))


@dataclass
class ForbiddenIndex:
    rattle_dir: Path
    rat_sdk_dir: Path
    paths: set[str] = field(default_factory=set)
    real_paths: set[Path] = field(default_factory=set)
    names: dict[str, Statement] = field(default_factory=dict)
    normalized: dict[str, Statement] = field(default_factory=dict)
    canonical: dict[str, Statement] = field(default_factory=dict)
    ngrams: list[tuple[Statement, frozenset]] = field(default_factory=list)
    by_ngram: dict[tuple[str, ...], set[int]] = field(default_factory=lambda: defaultdict(set))

    @classmethod
    def build(
        cls,
        rattle_dir: Path | str,
        proofbench_dir: Path | str,
        rat_sdk_dir: Path | str,
        dev_records: Iterable[Mapping] | None = None,
        rattlebench_1000_records: Iterable[Mapping] | None = None,
    ) -> ForbiddenIndex:
        """`rattlebench_1000_records` defaults to the frozen file, if there is one.

        Only what is compared with RattleBench itself, or was frozen before it, may pass an empty list here.
        """
        if rattlebench_1000_records is None:
            rattlebench_1000_records = read_jsonl(RATTLEBENCH) if RATTLEBENCH.is_file() else ()
        index = cls(Path(rattle_dir).resolve(), Path(rat_sdk_dir).resolve())
        for path in BLACKLISTED_PATHS:
            if not (index.rattle_dir / path).is_file():
                raise FileNotFoundError(f"{path} is missing from the Rattle checkout")
            index.paths.add(path)
            index.real_paths.add((index.rattle_dir / path).resolve())

        bench = load_proofbench(index.rattle_dir, Path(proofbench_dir))
        files = {path: parse((index.rattle_dir / path).read_text(encoding="utf-8")) for path in {t.path for t in bench.tasks.values()}}
        for task in bench.tasks.values():
            file = files[task.path]
            # The innermost declaration whose clause stands on the task's line.
            item = [d for d in file.walk() if d.start < task.start <= d.end and d.kind == "definition"][-1]
            if item.name not in (task.law, task.law.strip("«»")):
                raise ValueError(f"{task.task_id}: found {item.name}, expected {task.law}")
            index.add("proofbench", item.name, file.signature(item), file.closed_signature(item))

        sources = sorted(path for path in index.rat_sdk_dir.rglob("*.antt") if path.is_file())
        if not sources:
            raise FileNotFoundError("the rat-sdk checkout holds no .antt file")
        for path in sources:
            file = parse(path.read_text(encoding="utf-8"))
            for item in named_declarations(file):
                index.add("rat-sdk", item.name, file.signature(item), file.closed_signature(item))

        for origin, records in (("dev", dev_records or ()), ("rattlebench", rattlebench_1000_records)):
            for record in records:
                index.add(origin, record["name"], record["signature"], record.get("closed_signature", ""))
        return index

    def add(self, origin: str, name: str, *signatures: str) -> None:
        statement = Statement(origin, name)
        self.names.setdefault(name, statement)
        for signature in dict.fromkeys(filter(None, signatures)):
            self.normalized.setdefault(normalize_antt_signature(signature), statement)
            self.canonical.setdefault(alpha_canonicalize_antt_signature(signature), statement)
            grams = signature_ngrams(signature)
            if grams:
                for gram in grams:
                    self.by_ngram[gram].add(len(self.ngrams))
                self.ngrams.append((statement, grams))

    def path_reason(self, path: str, repo: str = "") -> str | None:
        clean = Path(path).as_posix().removeprefix("./")
        if TEST_ONLY_REPO in repo or TEST_ONLY_REPO in Path(clean).parts:
            return "rat_sdk_source"
        if clean in self.paths or any(clean.endswith("/" + known) for known in self.paths):
            return "blacklisted_path"
        real = (self.rattle_dir / path).resolve()
        if real in self.real_paths:
            return "blacklisted_realpath"
        if real.is_relative_to(self.rat_sdk_dir):
            return "rat_sdk_source"
        return None

    def declaration_reasons(self, name: str, *signatures: str) -> dict[str, Statement]:
        """Why a declaration may not be trained on, by reason."""
        reasons: dict[str, Statement] = {}
        if name in self.names:
            reasons["name"] = self.names[name]
        for signature in dict.fromkeys(filter(None, signatures)):
            if (key := normalize_antt_signature(signature)) in self.normalized:
                reasons.setdefault("signature", self.normalized[key])
            if (key := alpha_canonicalize_antt_signature(signature)) in self.canonical:
                reasons.setdefault("alpha_signature", self.canonical[key])
            grams = signature_ngrams(signature)
            shared = Counter(i for gram in grams for i in self.by_ngram.get(gram, ()))
            for i, count in shared.items():
                statement, other = self.ngrams[i]
                smaller = min(len(grams), len(other))
                if count / (len(grams) + len(other) - count) >= NEAR_COPY or (
                    smaller >= CONTAINED_MIN_NGRAMS and count / smaller >= CONTAINED
                ):
                    reasons.setdefault("signature_ngrams", statement)
                    break
        return reasons


# ---- the audit


@dataclass(frozen=True)
class Violation:
    record: str
    reason: str
    detail: str


@dataclass(frozen=True)
class LeakageReport:
    passed: bool
    total_records: int
    violations: tuple[Violation, ...]
    counts_by_reason: dict[str, int]


TEXT_FIELDS = ("text", "prompt", "completion", "response", "source", "context", "target", "reference")
PATH_FIELDS = ("path", "source_path", "file")
NAME_FIELDS = ("name", "declaration", "law", "theorem_name")


def _texts(record: Mapping) -> Iterator[str]:
    for key in TEXT_FIELDS:
        if isinstance(record.get(key), str):
            yield record[key]
    for message in record.get("messages") or ():
        if isinstance(message, Mapping) and isinstance(message.get("content"), str):
            yield message["content"]


_FENCE = re.compile(r"```[^\n]*\n(.*?)```", re.S)


def _proved_declarations(text: str) -> Iterator[tuple[str, str, str]]:
    """Declarations that `text` states and gives a body for. A signature alone teaches no proof."""
    for block in [*_FENCE.findall(text), _FENCE.sub("\n", text)]:
        file = parse(block)
        for item in named_declarations(file):
            if item.clauses:
                yield item.name, file.signature(item), file.closed_signature(item)


def audit_training_records(records: Iterable[Mapping], forbidden_index: ForbiddenIndex) -> LeakageReport:
    """Check every record's source, its declared name and statement, and every proof inside its texts."""
    violations: list[Violation] = []
    total = 0
    for total, record in enumerate(records, 1):
        if not isinstance(record, Mapping):
            violations.append(Violation(f"#{total}", "unauditable", "the record is no JSON object"))
            continue
        label = str(record.get("id") or f"#{total}")
        paths = [record[key] for key in PATH_FIELDS if isinstance(record.get(key), str)]
        name = next((record[key] for key in NAME_FIELDS if isinstance(record.get(key), str)), "")
        signatures = [record[key] for key in ("signature", "closed_signature") if isinstance(record.get(key), str)]
        texts = list(_texts(record))
        if not (name or signatures or texts):
            violations.append(Violation(label, "unauditable", "no name, signature or text to compare"))
            continue
        found: dict[tuple[str, str], str] = {}
        repo = str(record.get("repo") or "")
        for path in paths or [""]:
            if (path or repo) and (reason := forbidden_index.path_reason(path, repo)):
                found[reason, path or repo] = path or repo
        declared = [(name, *signatures)] if name or signatures else []
        for declaration in [*declared, *(d for text in texts for d in _proved_declarations(text))]:
            for reason, statement in forbidden_index.declaration_reasons(*declaration).items():
                found.setdefault((reason, declaration[0]), f"{declaration[0]} matches {statement.origin} {statement.name}")
        violations += [Violation(label, reason, detail) for (reason, _), detail in found.items()]
    if total == 0:
        violations.append(Violation("dataset", "empty", "no records to audit"))
    counts = Counter(violation.reason for violation in violations)
    return LeakageReport(not violations, total, tuple(violations), dict(sorted(counts.items())))


def read_jsonl(path: Path | str) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
