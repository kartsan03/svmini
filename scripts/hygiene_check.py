"""Scan the repository and its git history for names, secrets and private data that must not ship.

    python3 scripts/hygiene_check.py [ROOT]

Every file below ROOT is read, including ignored ones, except `.git/` and `__pycache__/`. If ROOT is
a git repository with commits, all reachable blobs, paths, refs, commit messages and identities are
scanned too. Exit code 0 means clean, 1 means violations (one `file:line: rule: detail` per line).

Banned names and private paths are stored as hex, so a plain grep of the repository stays clean.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
import os
from pathlib import Path
import re
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SKIPPED_DIRS = {".git", "__pycache__"}


def _hex(*values: str) -> str:
    return "|".join(re.escape(bytes.fromhex(value).decode()) for value in values)


LEGACY_NAME = _hex("6f70656e70726f746f")
OTHER_TUNES = _hex("50426c6f6f6d", "4c6f7264586d656e326b", "4472776f6c666963")
PRIVATE_PATHS = _hex("2f686f6d652f6465706c6f79", "2f6f70742f64655f6c6162")

_BYTE = r"(?:25[0-5]|2[0-4]\d|1?\d?\d)"
_TOOL = r"(?:an?\s+)?(?:ai|llm|claude|chatgpt|gpt-?\d[\w.]*|codex|copilot|gemini|cursor)\b"

RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("legacy project name", re.compile(LEGACY_NAME, re.I)),
    ("other fine-tune name", re.compile(OTHER_TUNES, re.I)),
    ("private path", re.compile(rf"(?:{PRIVATE_PATHS})|/(?:home|Users)/(?!(?:user|username|you)\b)[A-Za-z0-9._-]+")),
    ("private key", re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----")),
    ("key byte array", re.compile(rf"\[\s*{_BYTE}(?:\s*,\s*{_BYTE}){{63}}\s*,?\s*\]")),
    (
        "API token",
        re.compile(
            r"\b(?:hf_[A-Za-z0-9]{30,}|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}"
            r"|sk-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|AIza[A-Za-z0-9_-]{35}|xox[abprs]-[A-Za-z0-9-]{10,}"
            r"|npm_[A-Za-z0-9]{36}|pypi-[A-Za-z0-9_-]{40,})"
        ),
    ),
    (
        "hardcoded credential",
        re.compile(r"(?i)\b\w*(?:api_?key|secret|password|passwd|auth_?token)\w*['\"]?\s*[:=]\s*['\"][^'\"\s]{12,}['\"]"),
    ),
    (
        "authorship note",
        re.compile(
            rf"(?i)co-authored-by:[^\n]*\b{_TOOL}|\b(?:generated|written|created|made|assisted|authored|built)\s+"
            rf"(?:by|with|using)\s+(?:the\s+help\s+of\s+|help\s+from\s+)?{_TOOL}|\bai[- ](?:generated|assisted|written)\b"
        ),
    ),
)
EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@((?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,})\b")
ALLOWED_EMAIL = re.compile(r"(?i)^(?:git@|[^@]*no-?reply[^@]*@|.*@(?:.*\.)?(?:noreply\.github\.com|example\.(?:com|org|net)|example|invalid|test)$)")


@dataclass(frozen=True)
class Violation:
    where: str
    line: int
    rule: str
    detail: str

    def __str__(self) -> str:
        return f"{self.where}:{self.line}: {self.rule}: {self.detail}"


def _redact(text: str) -> str:
    return text[:4] + "..." if len(text) > 4 else text


def scan_text(where: str, text: str) -> Iterator[Violation]:
    for rule, pattern in RULES:
        for match in pattern.finditer(text):
            yield Violation(where, text.count("\n", 0, match.start()) + 1, rule, _redact(match.group()))
    for match in EMAIL.finditer(text):
        if not ALLOWED_EMAIL.match(match.group()):
            yield Violation(where, text.count("\n", 0, match.start()) + 1, "private email", _redact(match.group()))


def _decode(data: bytes) -> str:
    return data.decode("utf-8", errors="replace")


def scan_tree(root: Path) -> Iterator[Violation]:
    for folder, dirs, files in os.walk(root):
        linked = [name for name in dirs if os.path.islink(os.path.join(folder, name))]
        dirs[:] = sorted(name for name in dirs if name not in SKIPPED_DIRS and name not in linked)
        for name in sorted([*dirs, *linked, *files]):
            path = Path(folder, name)
            where = str(path.relative_to(root))
            yield from (Violation(where, 0, v.rule, "in file name") for v in scan_text(where, name))
            if path.is_symlink():
                yield from scan_text(where, os.readlink(path))
            elif path.is_file():
                yield from scan_text(where, _decode(path.read_bytes()))


def _git(root: Path, *args: str, stdin: bytes | None = None) -> bytes:
    return subprocess.run(["git", "-C", str(root), *args], input=stdin, stdout=subprocess.PIPE, check=True).stdout


def scan_history(root: Path) -> Iterator[Violation]:
    if not (root / ".git").exists() or not _git(root, "rev-list", "--all", "--max-count=1").strip():
        return
    yield from scan_text("git refs", _decode(_git(root, "for-each-ref", "--format=%(refname) %(contents)")))
    for entry in _git(root, "log", "--all", "--format=%H%n%an <%ae>%n%cn <%ce>%n%B%x00").split(b"\0"):
        commit, _, text = _decode(entry).strip().partition("\n")
        yield from scan_text(f"git commit {commit[:12]}", text)

    paths: dict[str, str] = {}
    for line in _decode(_git(root, "rev-list", "--all", "--objects")).splitlines():
        object_id, _, path = line.partition(" ")
        if path:
            paths[object_id] = path
            where = f"git object {object_id[:12]}"
            yield from (Violation(where, 0, v.rule, "in file name") for v in scan_text(where, path))
    output = _git(root, "cat-file", "--batch", stdin="".join(f"{name}\n" for name in paths).encode())
    position = 0
    while position < len(output):
        newline = output.index(b"\n", position)
        object_id, kind, size = output[position:newline].decode().split()
        body = output[newline + 1 : newline + 1 + int(size)]
        position = newline + 1 + int(size) + 1
        if kind == "blob":
            yield from scan_text(f"git object {object_id[:12]} {paths[object_id]}", _decode(body))


def scan_repository(root: Path) -> list[Violation]:
    root = root.resolve()
    return [*scan_tree(root), *scan_history(root)]


def main(argv: Sequence[str] | None = None) -> int:
    arguments: Iterable[str] = sys.argv[1:] if argv is None else argv
    roots = [Path(argument) for argument in arguments] or [REPO_ROOT]
    if len(roots) != 1 or not roots[0].is_dir():
        print("usage: hygiene_check.py [ROOT]", file=sys.stderr)
        return 2
    violations = scan_repository(roots[0])
    for violation in violations:
        print(violation)
    print(f"hygiene: {len(violations)} violations")
    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
