"""Turn an AnTT file with a hole into a short prompt: imports, types, lemma signatures, nearby proofs, target.

The parser goes by layout and tokens alone and never runs a checker. Two properties matter:

* Nothing at or below the hole is read. `cut_at_hole` drops it before parsing.
* A declaration that holds a hole of its own (`?`, `?name`, `{! !}`, `HOLE`, `HOLE_Nat-88`) gives its
  signature only. This also holds for the clauses that stand above its hole.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from itertools import accumulate
import re

OPENERS = {"(": ")", "{": "}", "⦃": "⦄", "[": "]"}
CLOSERS = {close: open_ for open_, close in OPENERS.items()}
_DELIMITERS = "(){}⦃⦄.;,@\"«»"
_WORD = re.compile(rf"[^\s{re.escape(_DELIMITERS)}]+|[{re.escape(_DELIMITERS)}]")
_MARKS = {"instance", "pattern", "unfoldable", "abbrev", "pub", "axiom"}
_HOLE = re.compile(
    rf"(?<![^\s{re.escape(_DELIMITERS)}])(?:\?[^\s{re.escape(_DELIMITERS)}]*|HOLE(?:_[^\s{re.escape(_DELIMITERS)}]+)?)"
    rf"(?![^\s{re.escape(_DELIMITERS)}])"
)
# A type that ends in one of these states a fact, so its inhabitants are proofs and not data.
_RELATIONS = {
    "≡", "≢", "≤", "<", "≥", ">", "↔", "⊢", "⊣⊢", "∈", "∉", "⊆", "≃", "⊥", "¬", "~", "≈", "∣", "=", "≅", "∨₁",
}
_FACT_HEADS = re.compile(
    r"^(?:[Ii]s[A-Z]\w*|Path|PathP|Path_over|Mem|Perm|Square|Entails|NonExpansive\w*|Contractive|Persistent|Discrete)$"
)


# ---- text and tokens


_COMMENT_OR_TEXT = re.compile(rf"(?<![^\s{re.escape(_DELIMITERS)}])--|\{{-|\"")
_NESTED = re.compile(r"\{-|-\}")
_REST_OF_STRING = re.compile(r'(?:[^"\\\n]|\\.)*"?')
_NOT_NEWLINE = re.compile(r"[^\n]")


def blank_comments(text: str) -> str:
    """Replace `-- …` and nested `{- … -}` by spaces, so that every other character keeps its place."""
    out, position = [], 0
    while (found := _COMMENT_OR_TEXT.search(text, position)) is not None:
        start = found.start()
        if found.group() == '"':
            end = _REST_OF_STRING.match(text, found.end()).end()
            out.append(text[position:end])
        else:
            out.append(text[position:start])
            if found.group() == "--":
                end = text.find("\n", start)
                end = len(text) if end < 0 else end
            else:
                depth, end = 1, found.end()
                while depth:
                    mark = _NESTED.search(text, end)
                    if mark is None:
                        end = len(text)
                        break
                    depth += 1 if mark.group() == "{-" else -1
                    end = mark.end()
            out.append(_NOT_NEWLINE.sub(" ", text[start:end]))
        position = end
    out.append(text[position:])
    return "".join(out)


@dataclass(frozen=True)
class Token:
    text: str
    start: int
    end: int


def _tokens(text: str) -> Iterator[Token]:
    return (Token(m.group(), m.start(), m.end()) for m in _WORD.finditer(text))


def tokenize(text: str) -> list[Token]:
    """Words and delimiters of `text`, whose comments must be blank already. `[ ] : = |` are words in AnTT."""
    return list(_tokens(text))


def _bracket_depths(tokens: Iterable[Token]) -> Iterator[tuple[Token, int]]:
    depth = 0
    for token in tokens:
        if token.text in CLOSERS:
            depth = max(0, depth - 1)
        yield token, depth
        if token.text in OPENERS:
            depth += 1


def find_top(text: str, *words: str) -> tuple[str, int] | None:
    """The first of `words` that stands outside all brackets, with its offset."""
    for token, depth in _bracket_depths(_tokens(text)):
        if depth == 0 and token.text in words:
            return token.text, token.start
    return None


def has_hole(text: str) -> bool:
    if "?" not in text and "HOLE" not in text and "{!" not in text:
        return False
    text = blank_comments(text)
    return "{!" in text or _HOLE.search(text) is not None


# ---- declarations


@dataclass
class Declaration:
    """One item of a file. Line numbers are 0-based and half-open."""

    kind: str  # import, fixity, child, header, block, mutual, data, record, axiom, definition, other
    start: int
    end: int
    indent: int
    name: str = ""
    marks: tuple[str, ...] = ()
    signature_end: int = 0  # the signature is lines[start:signature_end]
    unfolding: list[tuple[int, int]] = field(default_factory=list)
    clauses: list[tuple[int, int]] = field(default_factory=list)
    children: list[Declaration] = field(default_factory=list)
    parent: Declaration | None = field(default=None, repr=False)
    parameters: str = ""  # of a header or block: what stands between its name and `where`

    def ancestors(self) -> list[Declaration]:
        found, node = [], self.parent
        while node is not None:
            found.append(node)
            node = node.parent
        return found[::-1]


@dataclass
class AnttFile:
    text: str
    lines: list[str]  # as written
    code: list[str]  # with comments blanked
    items: list[Declaration]

    @cached_property
    def blanked(self) -> str:
        """The whole text with comments blanked. Offsets in it are offsets in `text`."""
        return "\n".join(self.code)

    @cached_property
    def offsets(self) -> list[int]:
        """Where each line starts."""
        return [0, *accumulate(len(line) + 1 for line in self.code)]

    def walk(self) -> Iterator[Declaration]:
        def visit(items: list[Declaration]) -> Iterator[Declaration]:
            for item in items:
                yield item
                yield from visit(item.children)

        return visit(self.items)

    def source(self, start: int, end: int) -> str:
        """Lines without comments, blank lines and trailing spaces."""
        return "\n".join(line.rstrip() for line in self.code[start:end] if line.strip())

    def signature(self, item: Declaration) -> str:
        return self.source(item.start, item.signature_end)

    def closed_signature(self, item: Declaration) -> str:
        """The signature with the parameters of the blocks around it put in front of its type."""
        signature = self.signature(item)
        found = find_top(signature, ":")
        outer = " ".join(parent.parameters for parent in item.ancestors() if parent.parameters).strip()
        if not outer or found is None:
            return signature
        head, type_ = signature[: found[1]], signature[found[1] + 1 :]
        levels = [group for group in _bracket_groups(outer) if ":" not in group.split() and group.startswith("{")]
        binders = [group for group in _bracket_groups(outer) if group not in levels]
        return f"{head.rstrip()} {' '.join(levels)} : {' '.join(binders)} → {type_.strip()}"

    def body(self, item: Declaration) -> str:
        return "\n".join(self.source(*span) for span in [*item.unfolding, *item.clauses])


def _bracket_groups(text: str) -> list[str]:
    groups, start = [], None
    for token, depth in _bracket_depths(tokenize(text)):
        if depth == 0 and token.text in OPENERS:
            start = token.start
        elif depth == 0 and token.text in CLOSERS and start is not None:
            groups.append(" ".join(text[start : token.end].split()))
            start = None
    return groups


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _chunks(code: list[str], start: int, end: int) -> Iterator[tuple[int, int, int]]:
    """Split lines into runs that begin at the block's own column. Yields (start, end, column)."""
    rows = [i for i in range(start, end) if code[i].strip()]
    if not rows:
        return
    column = _indent(code[rows[0]])
    begin = rows[0]
    previous = rows[0]
    for row in rows[1:]:
        # A closing bracket at the block's column belongs to the item above it.
        if _indent(code[row]) <= column and code[row].lstrip()[0] not in ")]}⦄|":
            yield begin, previous + 1, column
            begin = row
        previous = row
    yield begin, previous + 1, column


def _classify(text: str) -> tuple[str, tuple[str, ...], str, int]:
    """Kind, marks, name and offset behind the name of an item, from its first words."""
    marks: list[str] = []
    word = follower = third = None
    stream = _tokens(text)
    for token in stream:
        if token.text not in _MARKS:
            word, follower, third = token, next(stream, None), next(stream, None)
            break
        marks.append(token.text)
    if word is None:
        return "other", tuple(marks), "", len(text)
    after = follower.text if follower else ""
    if word.text in ("use", "open", "from") and after != ":" and (word.text != "from" or find_top(text, "use")):
        return "import", tuple(marks), "", 0
    if word.text in ("infix", "infixl", "infixr"):
        return "fixity", tuple(marks), "", 0
    if word.text == "mutual" and word.end == len(text.split("\n", 1)[0].rstrip()):
        return "mutual", tuple(marks), "", word.end
    if word.text in ("mod", "data", "record", "ruleset") and follower and after != ":":
        name = third if after in _MARKS and third else follower
        return {"mod": "block", "ruleset": "other"}.get(word.text, word.text), tuple(marks), name.text, name.end
    found = find_top(text, ":", "=")
    if word.text == "unfolding":
        return ("other" if found and found[0] == "=" else "unfolding"), tuple(marks), "", 0
    if found and found[0] == ":":
        name = follower if word.text == "«" and follower else word
        return ("axiom" if "axiom" in marks else "definition"), tuple(marks), name.text, name.end
    return ("clause" if found else "other"), tuple(marks), word.text, 0


def parse(text: str) -> AnttFile:
    lines = text.split("\n")
    code = blank_comments(text).split("\n")

    def block(start: int, end: int, parent: Declaration | None) -> list[Declaration]:
        items: list[Declaration] = []
        for first, last, column in _chunks(code, start, end):
            chunk = "\n".join(code[first:last])
            kind, marks, name, after_name = _classify(chunk)
            open_item = items[-1] if items and items[-1].kind in ("definition", "axiom") else None
            if kind in ("clause", "unfolding") and open_item is not None:
                (open_item.clauses if kind == "clause" else open_item.unfolding).append((first, last))
                open_item.end = last
                continue
            item = Declaration(
                "other" if kind in ("clause", "unfolding") else kind,
                first, last, column, name, marks, last, parent=parent,
            )
            if kind == "block":
                where = find_top(chunk, "where")
                if where is None:
                    item.kind = "child"
                else:
                    item.parameters = " ".join(chunk[after_name : where[1]].split())
                    item.signature_end = first + chunk.count("\n", 0, where[1]) + 1
                    item.kind = "block" if item.signature_end < last else "header"
                    item.children = block(item.signature_end, last, item)
            elif kind == "mutual":
                item.signature_end = first + 1
                item.children = block(first + 1, last, item)
            items.append(item)
        # A header `mod M (x : A) where` without a body covers the rest of the file.
        for position, item in enumerate(items):
            if item.kind == "header":
                for later in items[position + 1 :]:
                    later.parent = item
                break
        return items

    return AnttFile(text, lines, code, block(0, len(code), None))


def states_a_fact(signature: str) -> bool:
    """Whether the type ends in a relation or a known predicate. Decides between proofs and definitions."""
    found = find_top(signature, ":")
    result = signature[found[1] + 1 :] if found else signature
    arrow = None
    for token, depth in _bracket_depths(tokenize(result)):
        if depth == 0 and token.text == "→":
            arrow = token.end
    words = [token.text for token in tokenize(result[arrow or 0 :])]
    # In a tuple of facts, `(a ≤ b) × (b < c)`, the relations stand inside brackets.
    return bool(words) and (any(word in _RELATIONS for word in words) or bool(_FACT_HEADS.match(words[0])))


# ---- the hole


@dataclass(frozen=True)
class CutSource:
    prefix: str  # everything above and left of the hole
    label: str  # the hole as it was written


def cut_at_hole(text: str, hole: str | None = None) -> CutSource:
    """Drop the hole and everything behind it. `hole` is its exact word; without it the file must have one hole."""
    found = [match for match in _HOLE.finditer(blank_comments(text)) if hole is None or match.group() == hole]
    if len(found) != 1:
        raise ValueError(f"expected exactly one hole{f' {hole}' if hole else ''}, found {len(found)}")
    return CutSource(text[: found[0].start()], found[0].group())


# ---- the extracted context


@dataclass(frozen=True)
class ExtractorOptions:
    max_tokens: int = 4096
    max_examples: int = 5
    min_examples: int = 3
    max_example_lines: int = 14
    max_abbrev_lines: int = 2  # clauses of an `abbrev` that are short enough to show
    count_tokens: Callable[[str], int] | None = None
    rank_lemmas: bool = True  # over budget keep the signatures that fit the target best, and not the nearest ones


@dataclass(frozen=True)
class ExtractedContext:
    imports: str
    declarations: str
    examples: tuple[str, ...]
    target: str  # ends in `= ?`, with closing brackets behind it if the hole is a record's field
    target_name: str
    omitted: int  # declarations left out to meet the token budget
    hole: str = "?"  # the hole that is asked for, as the target writes it

    def render(self) -> str:
        parts = []
        if self.imports:
            parts.append("-- Imports\n" + self.imports)
        if self.declarations:
            note = f" ({self.omitted} far ones left out)" if self.omitted else ""
            parts.append(f"-- In scope, proofs omitted{note}\n" + self.declarations)
        if self.examples:
            parts.append("-- Finished proofs from this file\n" + "\n\n".join(self.examples))
        parts.append(f"-- Goal: replace {self.hole}\n" + self.target)
        return "\n\n".join(parts) + "\n"


def estimate_tokens(text: str) -> int:
    """Upper estimate without a tokenizer: AnTT text gives 1.8 to 2.6 characters per Qwen3.5 token."""
    return int(len(text) / 1.8) + 1


def _price(text: str) -> int:
    """`estimate_tokens`, but higher for text full of symbols and short names, which ranking tends to pick.

    Fitted on library files with the Qwen3.5 tokenizer, plus a fifth: there the true count was at most 0.92 of this.
    """
    words, marks = len(re.findall(r"[A-Za-z]+", text)), len(re.findall(r"[!-@\[-`{-~]", text))
    symbols = len(text) - sum(map(str.isascii, text))
    return max(estimate_tokens(text), int(1.5 * words + 0.7 * marks + 2.7 * symbols) + 1)


def _shown(file: AnttFile, item: Declaration, options: ExtractorOptions) -> str:
    """An item above the target as the prompt shows it: whole if it is a type, else its signature."""
    if item.kind in ("data", "record", "fixity", "axiom", "other"):
        text = file.source(item.start, item.end)
        return "" if has_hole(text) else text
    if item.kind != "definition":
        return ""
    signature, body = file.signature(item), file.body(item)
    clause_lines = sum(len(file.source(*span).splitlines()) for span in item.clauses)
    is_notation = "abbrev" in item.marks and clause_lines <= options.max_abbrev_lines and not states_a_fact(signature)
    if is_notation and item.clauses and not has_hole(signature + "\n" + body):
        return signature + "\n" + body
    return "" if has_hole(signature) else signature


def _dedent(text: str, columns: int) -> str:
    return "\n".join(line[columns:] if not line[:columns].strip() else line for line in text.splitlines())


def _unclosed(text: str) -> str:
    stack = []
    for token in tokenize(blank_comments(text)):
        if token.text in OPENERS:
            stack.append(OPENERS[token.text])
        elif token.text in CLOSERS and stack:
            stack.pop()
    return " ".join(reversed(stack))


def extract_context(
    text: str, hole: str | None = None, options: ExtractorOptions = ExtractorOptions(), goal: str = ""
) -> ExtractedContext:
    """Compress the part of `text` above one hole. `hole` names it if there are several.

    `goal` is the checker's block for the hole, if the caller has it. It only helps to choose signatures over budget.
    """
    cut = cut_at_hole(text, hole)
    file = parse(cut.prefix + "?")
    last_line = len(file.lines)
    path = [item for item in file.walk() if item.start < last_line <= item.end]
    if not path or path[-1].kind != "definition" or not path[-1].clauses:
        raise ValueError("the hole does not stand in the body of a definition")
    target = path[-1]
    enclosing = [item for item in target.ancestors() if item.kind in ("block", "mutual")]

    imports = [file.source(item.start, item.end) for item in file.walk() if item.kind == "import"]
    headers = [file.source(item.start, item.signature_end) for item in file.items if item.kind == "header"]

    above = [item for item in file.walk() if item is not target and item.kind not in ("import", "header", "child")]
    shown = {id(item): _shown(file, item, options) for item in above}

    examples = []
    for item in reversed(above):
        body = file.body(item) if item.kind == "definition" else ""
        whole = f"{file.signature(item)}\n{body}"
        if (
            item.clauses
            and states_a_fact(file.signature(item))
            and not has_hole(whole)
            and len(whole.splitlines()) <= options.max_example_lines
        ):
            examples.append(_dedent(whole, item.indent))
        if len(examples) == options.max_examples:
            break
    examples.reverse()

    target_parts = [file.source(item.start, item.signature_end) for item in enclosing]
    if target.parent is not None and target.parent.kind == "mutual":
        siblings = [item for item in target.parent.children if item is not target]
        target_parts += [text_ for item in siblings if (text_ := shown[id(item)])]
    target_parts.append(file.signature(target))
    target_parts += [file.source(*span) for span in target.unfolding]
    target_parts += [file.source(*span) for span in target.clauses]
    target_text = "\n".join(target_parts)
    closers = _unclosed(file.source(*target.clauses[-1]))
    if closers:
        target_text += "\n" + " " * target.indent + closers

    def declarations(kept: set[int]) -> str:
        def visit(items: list[Declaration]) -> list[str]:
            rows = []
            for item in items:
                if item.kind in ("block", "mutual"):
                    inner = visit(item.children)
                    if inner:
                        rows += [file.source(item.start, item.signature_end), *inner]
                elif id(item) in kept and shown.get(id(item)):
                    rows.append(shown[id(item)])
            return rows

        return "\n".join(visit(file.items))

    count = options.count_tokens or estimate_tokens
    listed = [item for item in above if shown[id(item)]]
    kept = {id(item) for item in listed}
    wanted = {token.text for token in tokenize(target_text)}
    import_text = "\n".join([*headers, *imports])

    def result() -> ExtractedContext:
        return ExtractedContext(
            import_text, declarations(kept), tuple(examples), target_text, target.name, len(listed) - len(kept)
        )

    # Over budget: first fewer examples, then signatures. Types and names that the target mentions go last. Of the others the
    # least relevant goes first, or without `rank_lemmas` the farthest. What is kept stands in the order of the file.
    context = result()
    excess = count(context.render()) - options.max_tokens
    while excess > 0 and len(examples) > options.min_examples:
        examples.pop(0)
        context = result()
        excess = count(context.render()) - options.max_tokens
    order: list[Declaration] = []
    if excess > 0 and options.rank_lemmas:
        from svmini.lemma_ranker import LemmaRanker  # it is built on this module

        best = [item for item in LemmaRanker(cut.prefix, file).most_needed(goal) if id(item) in kept]
        kept.clear()
        price = options.count_tokens or _price
        while (left := options.max_tokens - price(result().render())) <= 0 and examples:
            examples.pop(0)
        for item in best:  # one that is too long is passed over
            cost = price(shown[id(item)] + "\n")
            if cost <= left:
                kept.add(id(item))
                left -= cost
                order.insert(0, item)
        context = result()
        excess = count(context.render()) - options.max_tokens  # the headers of blocks were not counted
    elif excess > 0:
        order = sorted(listed, key=lambda item: (item.kind in ("data", "record") or item.name in wanted, item.start))
    while excess > 0 and order:
        freed = 0
        while order and freed < excess:
            item = order.pop(0)
            kept.discard(id(item))
            freed += count(shown[id(item)])
        context = result()
        excess = count(context.render()) - options.max_tokens
    while excess > 0 and examples:
        examples.pop(0)
        context = result()
        excess = count(context.render()) - options.max_tokens
    return context


# ---- prompts

# Condensed from `skills/antt/SKILL.md` of the pinned Rattle commit (Apache-2.0).
ANTT_GUIDE = """\
AnTT is a cubical proof checker with Agda-like syntax. A proof is a term. There are no tactic scripts: rw, simp, omega and grind are terms too.

Syntax
- Spaces around every operator: `a + b`, `[ 1, 2 ]`. `a+b` is one name.
- `λ x y. e`, `(x : A) → B`, `f {x = e}`, `let x : T = e in b`. Projections are `.0 .1 .2` or `.field`.
- `A × B × C` is one flat triple, built by `(a, b, c)`. `A ⊎ B` is built by `inl a`, `inr b`. `A ↔ B` is a pair.
- Case split: `elim e [ p ↦ a | q ↦ b ]`. `(r → ih)` in a pattern names the induction hypothesis. No case: `elim i [ ]`.
- Records: `record { f = a; g = b }`, `record r { f = a }`.
- A recursive call of the theorem on a smaller argument is the induction hypothesis.

Equality
- `refl`, `sym p`, `p ∙ q`, `ap f p`, `subst P p x`, `fun_ext`. `ap (λ x. C x) p` rewrites at one place.
- A definition is shut unless it is an `abbrev` or stands on the `unfolding` line. Then `refl` does not see through it: use its lemmas.

Two kinds of ℕ
- Native (`Prim.Native.Nat`, laws in `native.Nat`): omega and grind do its arithmetic. `n + 0`, `n + 1` and `suc m + n` are stuck, so use omega or a lemma.
- Unary (`std.Nat`, or a file's own `data ℕ`): omega and grind do NOT do its arithmetic. `n + 0` and `n + suc m` compute; `zero + n` and `suc n + m` do not. Use induction, lemmas, `ap suc`.
- `n < m` is `suc n ≤ m`. Subtraction stops at 0.

Tactics (terms; lists in parentheses)
- `omega`, `omega (h, lemma x)`, `omega only (h, k)`: linear facts of native numbers. `absurd omega` closes a goal from clashing numbers.
- `grind (lemma, h)`: arithmetic with equations, functions and cases. `grind_qf only (h)`: code that branches on Bool, enums, Option.
- `rw (p, ← q) t`: rewrite the goal, then prove it by `t`; `rw p` ends in refl. `rw p at h` is a term. `simp (a, b) t` rewrites until nothing fits, by its list only.
- `cc`: equations, constructors apart or injective. `search L`: apply lemmas backward. `assumption`.
- A tactic call with a list is one argument only in parentheses: `f (omega h) x`.

Not AnTT: `by`, `fun x =>`, `->`, `rfl`, `symm`, `trans`, `cong`, `⟨a, b⟩`, `h.1`, `match`, `exact`, `intro`, `sorry`, `n + 1` or `0` as a pattern.
NEVER wrap ordinary proof terms in `first_of (...)`. It takes tactic calls only and refuses anything else. Give the one term that you believe in."""

ANSWER_RULES = """\
Answer with the AnTT term that replaces `?`, and nothing else.
- One line, at most 800 characters.
- Use only names that are imported, listed above, or bound on the left of the goal.
- No comments, no semicolons, no holes, no declarations. These words are refused: axiom, axioms, postulate, where, unproved, from, use, pub, data, abbrev, steps, mod.
- Never `first_of (...)` around ordinary terms."""

# For Rattle proofs, which hold records and stand on several lines.
BLOCK_RULES = """\
Answer with the AnTT term that replaces `?`, and nothing else.
- It may stand on several lines. Fields of a record end in semicolons: `record { a = x; b = y }`.
- Use only names that are imported, listed above, or bound on the left of the goal.
- No comments, no holes, no declarations.
- Never `first_of (...)` around ordinary terms."""

INTERACTIVE_RULES = """\
Answer with the AnTT term that replaces `?`, and nothing else.
- Use only names that are imported, listed above, or shown in the checker's context.
- No comments, no holes, no declarations.
- Never `first_of (...)` around ordinary terms."""

# AnTT reads a name of digits alone, `?1`, as `_` and not as a hole. So these have a letter.
HOLE_NAMES = ("?h1", "?h2")
BARE_HOLE = "?h"  # for a clause without binders: of `name = ?` AnTT shows no goal, and of `name = ?h` it does

SPLIT_RULES = """\
Split this goal. Answer with an AnTT term for `?` that leaves its hard parts open as `?h1`, or as `?h1` and `?h2`, and nothing else.
- Leave a hole only where its type is known from what stands around it.
- Use only names that are imported, listed above, or shown in the checker's context.
- No comments and no declarations.
- Never `first_of (...)` around ordinary terms."""

MAX_FEEDBACK_CHARS = 1600
Message = dict[str, str]


def build_strict_messages(context: ExtractedContext, rules: str = ANSWER_RULES) -> list[Message]:
    """Mode 1, first attempt. Built from file text alone, so no checker output can be in it.

    `rules` is ANSWER_RULES for a one-line AnTT term, as ProofBench takes it, or BLOCK_RULES for a Rattle proof.
    """
    return [
        {"role": "system", "content": f"You prove theorems in AnTT.\n\n{ANTT_GUIDE}"},
        {"role": "user", "content": f"```antt\n{context.render()}```\n\n{rules}"},
    ]


def format_strict_repair_message(error_log: str, lemmas: Sequence[str] = ()) -> str:
    """Mode 1, the single retry: the first 1600 characters of the checker's output, as in ProofBench.

    `lemmas` are signatures from above the hole that the error points at and that the first turn does not show.
    """
    log = error_log[:MAX_FEEDBACK_CHARS]
    found = "Relevant lemmas for this error:\n\n```antt\n" + "\n".join(lemmas) + "\n```\n\n" if lemmas else ""
    return f"AnTT refused this term:\n\n```\n{log}\n```\n\n{found}Correct it. The statement stays as it is.\n{ANSWER_RULES}"


def build_strict_repair_messages(
    first: list[Message], answer: str, error_log: str, extra_lemmas: Sequence[str] = ()
) -> list[Message]:
    """`extra_lemmas` come from `retrieve_error_lemmas`. Without any the retry has no block for them."""
    return [
        *first,
        {"role": "assistant", "content": answer},
        {"role": "user", "content": format_strict_repair_message(error_log, extra_lemmas)},
    ]


def retrieve_error_lemmas(
    source: str, hole: str | None, shown_text: str, error_text: str, *, max_lemmas: int = 8, max_tokens: int = 512
) -> list[str]:
    """Signatures above the hole that share a telling word with the checker's error and that `shown_text` lacks, best first.

    `source` and `hole` are those of the first prompt, so nothing at or below the hole is read, and a declaration with a
    hole of its own gives its signature only. Of the error counts what the retry shows of it.
    """
    from svmini.lemma_ranker import LemmaRanker  # it is built on this module

    ranker = LemmaRanker.from_source(source, hole)
    return ranker.for_error(error_text[:MAX_FEEDBACK_CHARS], shown=shown_text, top_k=max_lemmas, max_tokens=max_tokens)


def build_interactive_messages(context: ExtractedContext, checker_output: str, split: bool = False) -> list[Message]:
    """Mode 2: the same context with the output of `antt check --allow-holes`, unchanged.

    With `split` the answer is a term with one or two named holes in it, else a term that closes `context.hole`.
    """
    if "⊢" not in checker_output:
        raise ValueError("the checker's output shows no goal (`⊢ …`)")
    rules = (SPLIT_RULES if split else INTERACTIVE_RULES).replace("`?`", f"`{context.hole}`")
    return [
        {"role": "system", "content": f"You prove theorems in AnTT.\n\n{ANTT_GUIDE}"},
        {
            "role": "user",
            "content": f"```antt\n{context.render()}```\n\nThe checker's context and goal:\n\n```\n{checker_output}\n```"
            f"\n\n{rules}",
        },
    ]
