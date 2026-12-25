"""Frozen hole tasks: how a hole is cut out of a source file, and how it is put back for a prompt or a check.

A record of `dev_150.jsonl`, `rat_sdk_tasks.jsonl` or `rattlebench_1000.jsonl` names a file of a pinned checkout by its
hash and a hole by its place in that file. The files themselves are not copied. A RattleBench record holds no proof, and
its `masked` lists the proofs of other RattleBench tasks above the hole, which no prompt may show.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
import re

from svmini.antt_checker import AnttProject, HoleTask, valid_block_term, valid_proofbench_term
from svmini.extractor import CLOSERS, OPENERS, AnttFile, Declaration, find_top, parse, tokenize
from svmini.proofbench import FreezeError, sha256

TASK_SCHEMA = "svmini.benchmark_task.v2"


@dataclass(frozen=True)
class Hole:
    start: int  # offsets in the file's text
    end: int
    kind: str  # `clause`: the right side of a declaration's last clause; `field`: one field of its record
    field: str = ""


def clause_hole(file: AnttFile, item: Declaration) -> Hole | None:
    """The right side of the last clause."""
    if not item.clauses:
        return None
    first, last = item.clauses[-1]
    offset, text = file.offsets[first], "\n".join(file.code[first:last])
    found = find_top(text, "=")
    if found is None or not text[found[1] + 1 :].strip():
        return None
    start = found[1] + 1
    start += len(text[start:]) - len(text[start:].lstrip())
    return Hole(offset + start, offset + len(text.rstrip()), "clause")


def field_holes(file: AnttFile, item: Declaration) -> Iterator[Hole]:
    """One hole for each field of `name = record { a = x; b = y }`."""
    whole = clause_hole(file, item)
    if whole is None:
        return
    text = file.blanked[whole.start : whole.end]
    tokens = tokenize(text)
    brace = next((i for i, token in enumerate(tokens[:3]) if token.text == "{"), None)
    if brace is None or tokens[0].text != "record" or tokens[-1].text != "}":
        return
    depth, first, equals = 0, brace + 1, None
    for i in range(brace + 1, len(tokens)):
        word = tokens[i].text
        if depth == 0 and word in (";", "}"):
            if equals is not None and equals == first + 1 and i > equals + 1:
                yield Hole(
                    whole.start + tokens[equals + 1].start, whole.start + tokens[i - 1].end, "field", tokens[first].text
                )
            first, equals = i + 1, None
        elif depth == 0 and word == "=" and equals is None:
            equals = i
        depth += (word in OPENERS) - (word in CLOSERS)


def reference_of(file: AnttFile, hole: Hole) -> str:
    """The text in the hole without comments and blank lines."""
    text = file.blanked[hole.start : hole.end]
    return "\n".join(line.rstrip() for line in text.splitlines() if line.strip())


def one_line(term: str) -> str:
    return " ".join(line.strip() for line in term.splitlines())


def task_source(record: Mapping, checkout: Path | str) -> str:
    """The task's file, which must be the frozen one."""
    if "source" in record:
        return record["source"]
    data = (Path(checkout) / record["path"]).read_bytes()
    if sha256(data) != record["file_sha256"]:
        raise FreezeError(f"{record['id']}: {record['path']} is not the frozen file")
    return data.decode("utf-8")


def masked_above(text: str, start: int, spans: Iterable[Iterable[int]]) -> str:
    """The text above a hole, and `?`. The clauses in `spans` are blank, so their declarations show a signature only."""
    for first, last in spans:
        text = text[:first] + re.sub(r"[^\n]", " ", text[first:last]) + text[last:]
    return text[:start] + "?"


def prompt_source(record: Mapping, checkout: Path | str) -> str:
    """What the extractor may read: the file above the hole without the proofs of other tasks, and `?`."""
    if "source" in record:
        return record["source"]
    return masked_above(task_source(record, checkout), record["hole"]["start"], record.get("masked", ()))


def reference_term(record: Mapping, checkout: Path | str) -> str:
    """The proof that the checkout holds, as it is graded. Never a part of a prompt."""
    file = parse(task_source(record, checkout))
    hole = record["hole"]
    reference = reference_of(file, Hole(hole["start"], hole["end"], hole["kind"], hole.get("field", "")))
    reference = one_line(reference) if record["term_rule"] == "proofbench" else reference
    if sha256(reference) != record["reference_sha256"]:
        raise FreezeError(f"{record['id']}: the proof is not the frozen one")
    return reference


def filled_source(record: Mapping, checkout: Path | str, term: str) -> str:
    """The whole file with `term` in the hole, as a Rattle build reads it."""
    text = task_source(record, checkout)
    return text[: record["hole"]["start"]] + term + text[record["hole"]["end"] :]


def hole_task(record: Mapping, checkout: Path | str) -> HoleTask:
    """The task for `AnttChecker.grade_term`. What stands below the hole is left out, as in ProofBench."""
    check = record["check"]
    if check["tool"] != "antt" or record["hole"]["kind"] != "clause":
        raise ValueError(f"{record['id']} needs a Rattle build")
    # The checker reads the true text: a proof that a prompt may not show still holds the file together.
    above = task_source(record, checkout)
    above = above.rstrip("\n").removesuffix("?") if "source" in record else above[: record["hole"]["start"]]
    return HoleTask(
        record["id"],
        above,
        "\n",
        AnttProject.from_json(check),
        valid_proofbench_term if record["term_rule"] == "proofbench" else valid_block_term,
        float(check["timeout_s"]),
    )
