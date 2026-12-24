"""Rebuild the frozen ProofBench inputs from the pinned sources, and refuse any byte that differs.

ProofBench's own code is not run. Its `study/freeze.json` names every task's place in Rattle and the hash of
every template, answer and masked view, so what is rebuilt here is either identical or an error.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

from svmini.constants import RATTLE_COMMIT

FREEZE_SHA256 = "4fc68197447fef2cfda629e8b0e526c7c4d33aa2a124395c001e22f929b81d5d"
MODULES = ("Nat", "Int", "Fin", "List")
MASKED_VIEWS = tuple(f"{name}.txt" for name in MODULES)
GUIDE_PATH = "skills/antt/SKILL.md"
TASK_COUNT = 100


class FreezeError(ValueError):
    """The sources are not the frozen ones."""


def sha256(data: bytes | str) -> str:
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


@dataclass(frozen=True)
class ProofBenchTask:
    task_id: str
    module: str
    law: str
    path: str
    start: int  # 1-based line of the masked clause
    end: int
    source: str  # the file up to the task, with every earlier proof in place; ends in `= HOLE`
    reference: str

    @property
    def view(self) -> str:
        return f"{self.module}.txt"


@dataclass(frozen=True)
class ProofBench:
    tasks: dict[str, ProofBenchTask]
    views: dict[str, str]
    freeze: dict


def load_proofbench(rattle_dir: Path, proofbench_dir: Path) -> ProofBench:
    raw = (Path(proofbench_dir) / "study" / "freeze.json").read_bytes()
    if sha256(raw) != FREEZE_SHA256:
        raise FreezeError("study/freeze.json is not the official ProofBench freeze")
    freeze = json.loads(raw)
    if freeze["pin"] != RATTLE_COMMIT or len(freeze["tasks"]) != TASK_COUNT:
        raise FreezeError("the freeze names another Rattle commit or another number of tasks")

    tasks: dict[str, ProofBenchTask] = {}
    views: dict[str, str] = {}
    for module in MODULES:
        rows = {key: row for key, row in freeze["tasks"].items() if key.startswith(module + "-")}
        path = next(iter(rows.values()))["path"]
        lines = (Path(rattle_dir) / path).read_text(encoding="utf-8").splitlines()
        if module == "Nat":
            lines = ["" if re.match(r"^pub mod (Compare|Fin|Identity)$", line) else line for line in lines]
        masked, last = list(lines), 0
        for key, row in rows.items():
            first, last = row["start"] - 1, row["end"]
            clause = " ".join(line.strip() for line in lines[first:last])
            left, separator, reference = re.split(r"( = )(?=[^}]*?(?:\{|$))", clause, maxsplit=1)
            left = lines[first][: len(lines[first]) - len(lines[first].lstrip())] + left
            source = "\n".join([*lines[:first], left + " = HOLE"]) + "\n"
            if not separator or sha256(source) != row["template"] or sha256(reference) != row["answer"]:
                raise FreezeError(f"{key} differs from the frozen task")
            tasks[key] = ProofBenchTask(key, module, row["law"], path, row["start"], row["end"], source, reference)
            masked[first:last] = [f"{left} = HOLE_{key}"] + [""] * (last - first - 1)
        kept = [line for line in masked[:last] if line.strip() and not line.lstrip().startswith("--")]
        views[f"{module}.txt"] = "\n".join(kept) + "\n"
    for name, view in views.items():
        verify_view(name, view, freeze)
    if sha256((Path(rattle_dir) / GUIDE_PATH).read_bytes()) != freeze["files"]["guide.md"]:
        raise FreezeError(f"{GUIDE_PATH} differs from the frozen guide")
    return ProofBench(tasks, views, freeze)


def verify_view(name: str, text: str, freeze: dict) -> None:
    if name not in MASKED_VIEWS or sha256(text) != freeze["files"][name]:
        raise FreezeError(f"{name} is not one of the four frozen masked views")
