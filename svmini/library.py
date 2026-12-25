"""The AnTT libraries of a Rattle checkout: what a file imports, how it is checked alone, which holes are worth asking.

Shared by the frozen benchmarks and the training corpus, so that both cut holes by the same rules.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re

from svmini.antt_checker import AnttProject
from svmini.extractor import AnttFile, Declaration, blank_comments, tokenize
from svmini.leakage import named_declarations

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
    MATHLIB = ("antt/mathlib", "antt/mathlib/coded", "antt/lib/reals-classical")  # its 11 000 modules are not listed

    def __post_init__(self) -> None:
        for folder in (*self.FOLDERS, *self.MATHLIB):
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
            self.links[key] = (self._named_files(code, {self.folders[folder]: folder, **self.mounts[folder]}), names_an_axiom(code))
        return self.links[key]

    def _named_files(self, code: str, libraries: Mapping[str, str]) -> set[tuple[str, Path]]:
        found = set()
        for name in set(re.findall(r"(?<![^\s(){}⦃⦄;,])\w+(?:\.[^\s(){}⦃⦄.;,]+)+", code)):
            parts = name.split(".")
            if parts[0] in libraries:
                place = libraries[parts[0]]
                for length in range(2, len(parts) + 1):
                    file = self.root / place / "src" / Path(*parts[1:length]).with_suffix(".antt")
                    if file.is_file():
                        found.add((place, file))
        return found

    def imported_chars(self, folder: str, module: str, limit: int) -> int:
        """Characters in everything that a module may load, or a number above `limit` as soon as it is passed.

        AnTT checks all of it again with `--no-cache`, so this tells how long a check takes, on any machine alike.
        """
        return self._chars([(folder, self.root / folder / module)], limit)

    def _chars(self, waiting: list[tuple[str, Path]], limit: int) -> int:
        seen, total = set(), 0
        while waiting and total <= limit:
            key = waiting.pop()
            if key not in seen:
                seen.add(key)
                total += len(self.text(key[1]))
                waiting += self._links(*key)[0]
        return total

    def reaches_an_axiom(self, folder: str, module: str) -> bool:
        return self._any_axiom([(folder, self.root / folder / module)])

    def _any_axiom(self, waiting: list[tuple[str, Path]]) -> bool:
        seen = set()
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

    def outside(self, text: str, project: AnttProject, limit: int) -> tuple[bool, int]:
        """For a file of no library: whether it reaches an axiom through its mounts, and what `imported_chars` counts."""
        code = blank_comments(text)
        files = sorted(self._named_files(code, dict(project.mounts)))
        return names_an_axiom(code) or self._any_axiom(list(files)), len(text) + self._chars(list(files), limit)

    def project(self, folder: str, module: str) -> AnttProject:
        return AnttProject(self.folders[folder], module, tuple(self.mounts[folder].items()), self.extensions[folder], folder)


# ---- declarations as tasks


def provable(file: AnttFile) -> Iterator[Declaration]:
    return (item for item in named_declarations(file) if item.kind == "definition" and item.clauses)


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


# ---- Rattle files that need no build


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
