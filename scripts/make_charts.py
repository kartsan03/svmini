"""Draw the release figures from saved scores, as PNG and SVG.

    python3 scripts/recompute_scores.py runs/eval --json-out scores.json
    python3 scripts/make_charts.py --scores-json scores.json --track2-json TRACK2_summary.json --proofbench-dir PROOFBENCH \
        --freeze-manifest freeze_manifest.json --gguf-report gguf_build_report.json --out-dir figures [--style dark]

    hero_proofbench     ProofBench under the strict protocol, with the CPU search in a panel of its own
    s3_trajectory       dev_150 by training stage, RattleBench-1000 by domain, loss from quantization
    solana_and_lean     rat-sdk by module, the 50 Lean tasks, and the chat mask bug if --s1b-json is given

No score stands in this file. Each one comes from the given files, and the published baseline is counted from the per-task table
in the ProofBench checkout. What was not measured is left out or marked as such, and what does not add up is refused.

A folder of `scores.json` plays the role that its name says: base, v1, s2, s3_r1, s3_r2, s3_r3, s3_dpo, v2, fp16, bf16, q4, hybrid, q5,
with `v2_` in front and `_think` or `_nothink` behind if you like. The names of the GGUF files work as well, such as
`SVMini-4B-v2-Q4_K_M-deltanet-q6k-imatrix` for hybrid. `--run v2=FOLDER` says so for any other name. Quantized files are compared with
fp16, which is what `merge_lora.py` saves, or with bf16 if only that was scored.
`--extra-baseline "Qwen4-35B-A3B=runs/eval/qwen4_35ba3b"` shows one more model beside base, v1 and v2, up to three times. Its scores come
from the entry that `recompute_scores.py` wrote for this folder, and it must have been run under the same protocol.
`--s1b-json` holds {"buggy_mask": SCORE, "fixed_mask": SCORE}. A SCORE is {"passed": 3, "total": 40} or a list of
{"id": ..., "passed": true}. It may also hold {"tasks_with_valid_call": {"buggy_mask": SCORE, "fixed_mask": SCORE}, "valid_calls":
{"buggy_mask": COUNT, "fixed_mask": COUNT}}, as `eval_s1b_tools.py` counts them. The figure shows them if the strict score did not move.

The PNG files need Pillow. Without it only the SVG files are written. Exit code 0 means drawn, 2 means refused.
"""
from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping, Sequence
import csv
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, NamedTuple
from xml.sax.saxutils import escape

REPO_ROOT = Path(__file__).resolve().parents[1]
for entry in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from hygiene_check import scan_text

from svmini.constants import BASE_MODEL_ID, FULL_ATTENTION_PROJECTIONS, MLP_PROJECTIONS

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    Image = ImageDraw = ImageFont = None

MODEL = "SVMini-4B"
BASELINE = "GPT-5.6 Luna"
TRACK2 = "proofbench_track2_cpu_search"
V1_PROJECTIONS = FULL_ATTENTION_PROJECTIONS + MLP_PROJECTIONS  # v1 put no adapter on the DeltaNet mixers
S1B_CONFIG = REPO_ROOT / "configs" / "s1b_v1_mask_fix.json"  # the rerun of v1 with the fixed mask
STRICT_TO_LEAD = 36  # the release plan names the baseline in a headline from here on
SEARCH_TO_LEAD = 50


class Refused(ValueError):
    """The inputs do not support what would be published."""


# ---- text that may be published


def _hex(*values: str) -> str:
    return "|".join(re.escape(bytes.fromhex(value).decode()) for value in values)


# Stored as hex, as in `hygiene_check.py`, so that a plain search of the repository stays clean.
_RESERVED = _hex("736f6c", "70726f746f")
_HANDLE = _hex("40746f6c79")
_TOOLS = _hex("636c61756465", "616e7468726f706963", "6f70656e6169", "63686174677074", "636f646578", "636f70696c6f74", "67656d696e69")
_KIND = _hex("6169", "6c6c6d", "6c6c6d73", "6172746966696369616c20696e74656c6c6967656e6365")
# Published baselines and sources may be named, and so may a flag of `eval_vllm.py`.
CITED = re.compile(rf"{re.escape(BASELINE)}|anthropics/rattle|--backend openai\b", re.I)
PUBLIC_RULES = (
    ("reserved name", re.compile(rf"\b(?:{_RESERVED})\b", re.I)),
    ("tagged person", re.compile(rf"{_HANDLE}\b", re.I)),
    ("name of a tool", re.compile(rf"(?<![a-z])(?:{_TOOLS}|{_hex('677074')}(?:-?\d[\w.]*)?)(?![a-z])", re.I)),
    ("authorship note", re.compile(rf"\b(?:{_KIND})\b", re.I)),
    ("claim to be the first", re.compile(r"\bfirst\s+(?:[\w-]+\s+){0,4}models?\s+(?:for|on|to|that|in)\b", re.I)),
)


def public_problems(where: str, text: str) -> list[str]:
    """Why a text must not be published, as `place:line: rule`."""
    found = [f"{violation.where}:{violation.line}: {violation.rule}" for violation in scan_text(where, text)]
    plain = CITED.sub(lambda match: " " * len(match.group()), text)
    for rule, pattern in PUBLIC_RULES:
        found += [f"{where}:{plain.count(chr(10), 0, match.start()) + 1}: {rule}" for match in pattern.finditer(plain)]
    return list(dict.fromkeys(found))


def require_public(texts: Mapping[str, str]) -> None:
    problems = [problem for where, text in texts.items() for problem in public_problems(where, text)]
    if problems:
        raise Refused("this must not be published:\n" + "\n".join(problems))


# ---- scores


class Rate(NamedTuple):
    passed: int
    total: int

    @property
    def percent(self) -> float:
        return 100 * self.passed / self.total

    def __str__(self) -> str:
        return f"{self.passed}/{self.total}"


def read_rate(value: Any, where: str) -> Rate | None:
    """A score as `recompute_scores.py` writes it, or a list of records with `passed`. None if nothing was scored."""
    if isinstance(value, list):
        if not all(isinstance(item, Mapping) and isinstance(item.get("passed"), bool) for item in value):
            raise Refused(f"{where}: every record needs `passed`, true or false")
        value = {"passed": sum(item["passed"] for item in value), "total": len(value)}
    passed, total = (value.get(key) if isinstance(value, Mapping) else None for key in ("passed", "total"))
    if type(passed) is not int or type(total) is not int or not 0 <= passed <= total:
        raise Refused(f"{where}: {value!r} is not a score")
    if total and value.get("pct") is not None and value["pct"] != round(100 * passed / total, 1):
        raise Refused(f"{where}: {value['pct']}% is not {passed}/{total}")
    return Rate(passed, total) if total else None


class Result(NamedTuple):
    """One benchmark of one run."""

    folder: str
    run: Mapping[str, Any]
    attempt1: Rate | None
    final: Rate | None
    final_means: str
    unscored: int
    groups: Mapping[str, tuple[Rate | None, Rate | None, int]]  # attempt 1, final, tasks without a verdict
    frontier: Mapping[str, Mapping[str, bool]]

    @property
    def sha256(self) -> str:
        return self.run["benchmark_sha256"]


def read_result(folder: str, name: str, entry: Mapping) -> Result:
    where, scores = f"{folder}/{name}", entry["scores"]
    pairs = {
        group: (*(read_rate(pair[key], f"{where}/{group}") for key in ("attempt1", "final")), pair["unscored"])
        for group, pair in scores["by_group"].items()
    }
    total = [read_rate(scores[key], where) for key in ("attempt1", "final")]
    for place, rate in enumerate(total):
        parts = [pair[place] for pair in pairs.values() if pair[place]]
        if (rate or Rate(0, 0)) != Rate(sum(part.passed for part in parts), sum(part.total for part in parts)):
            raise Refused(f"{where}: the groups do not add up to the total")
    return Result(
        folder, entry["run"], *total, scores["final_means"], scores["unscored"], pairs,
        scores.get("frontier_hard", {}).get("tasks", {}),
    )


ROLES = {
    "base": r"base(?:_qwen35_4b)?", "v1": r"v1", "s2": r"s2(?:_sft)?", "s3_r1": r"s3_r(?:ound)?_?1", "s3_r2": r"s3_r(?:ound)?_?2",
    "s3_r3": r"s3_r(?:ound)?_?3", "s3_dpo": r"(?:s3_)?dpo", "v2": r"v2(?:_final)?", "fp16": r"fp16|f16|float16",
    "bf16": r"bf16|bfloat16", "q4": r"q4(?:_k_m)?(?:_imatrix)?", "q5": r"q5(?:_k_m)?(?:_imatrix)?",
    "hybrid": r"(?:q4_(?:k_m_)?)?(?:(?:deltanet_)?hybrid|deltanet_q6k)(?:_imatrix)?",
}


def role_of(folder: str) -> str | None:
    name = re.sub(r"_(?:no_?)?think(?:ing)?$", "", folder.lower().replace("-", "_")).removeprefix("svmini_4b_")
    for candidate in (name, name.removeprefix("v2_")):
        for role, pattern in ROLES.items():
            if re.fullmatch(pattern, candidate):
                return role
    return None


# What an extra baseline is shown on, and the protocol that the figures and the card name there.
COMPARED = {"proofbench_strict": "1+1", "rattlebench_1000": "1+1", "rat_sdk": "1+1", "lean_50": "pass@4"}
MAX_EXTRAS = 3  # one muted colour each


def read_extras(items: Iterable[str]) -> dict[str, str]:
    """Folder names by label, from `Label=FOLDER`. A `scores.json` knows each folder by its name alone."""
    found: dict[str, str] = {}
    taken = {name.lower() for name in (*ROLES, *BENCH_LABELS.values(), BASELINE)}
    for item in items:
        label, _, folder = (part.strip() for part in item.partition("="))
        if not re.fullmatch(r"\w[\w .:/()+-]{0,23}", label) or not Path(folder).name:
            raise Refused(f"--extra-baseline {item!r}: write Label=FOLDER, with at most 24 plain characters in the label")
        if label.lower() in taken:
            raise Refused(f"--extra-baseline {item!r}: the label is taken")
        taken.add(label.lower())
        found[label] = Path(folder).name
    if len(found) > MAX_EXTRAS:
        raise Refused(f"--extra-baseline: {len(found)} are given, and the figures have room for {MAX_EXTRAS}")
    return found


class ScoreBook:
    """The runs of a `scores.json`, by the role that each of them plays. The role of an extra baseline is its label."""

    def __init__(self, data: Mapping, chosen: Mapping[str, str] = {}, extras: Mapping[str, str] = {}) -> None:
        if data.get("problems"):
            raise Refused("recompute_scores.py found problems: " + "; ".join(data["problems"][:5]))
        results = {
            run["folder"]: {name: read_result(run["folder"], name, entry) for name, entry in run["benchmarks"].items()}
            for run in data["runs"]
        }
        for role, folder in chosen.items():
            if role not in ROLES or folder not in results:
                raise Refused(f"--run {role}={folder}: roles are {', '.join(ROLES)}; folders are {', '.join(results)}")
        hashes: dict[str, str] = {}
        for found in results.values():
            for name, result in found.items():
                if hashes.setdefault(name, result.sha256) != result.sha256:
                    raise Refused(f"{name}: the runs were made on different benchmark files")
        self.hashes = hashes
        self.roles: dict[str, list[Mapping[str, Result]]] = {role: [results[folder]] for role, folder in chosen.items()}
        self.unused = []
        for folder, found in results.items():
            role = role_of(folder)
            if role and role not in chosen:
                self.roles.setdefault(role, []).append(found)
            elif folder not in (*chosen.values(), *extras.values()):
                self.unused.append(folder)
        self.extras = tuple(extras)
        for label, folder in extras.items():
            self._add_extra(label, folder, results)

    def _add_extra(self, label: str, folder: str, results: Mapping[str, Mapping[str, Result]]) -> None:
        where = f"--extra-baseline {label}={folder}"
        if folder not in results:
            raise Refused(f"{where}: scores.json has no such folder, only {', '.join(results)}")
        found = results[folder]
        for role, runs in self.roles.items():
            if any(run is found for run in runs):
                raise Refused(f"{where}: this folder is already shown as {role}")
        if any(result.run["model"] == BASE_MODEL_ID and not result.run["lora_sha256"] for result in found.values()):
            raise Refused(f"{where}: this run names {BASE_MODEL_ID}, which `eval_vllm.py` takes if --model is not given, so it is no other model")
        for name, protocol in COMPARED.items():
            if name in found and found[name].final_means != protocol:
                raise Refused(f"{where}: {name} was run as {found[name].final_means}, and not as {protocol} like the others")
        self.roles[label] = [found]

    @property
    def compared(self) -> tuple[str, ...]:
        """The roles that stand side by side on the benchmarks. v2 comes last."""
        return ("base", "v1", *self.extras, "v2")

    def color(self, role: str) -> str:
        """The name of a colour in LIGHT and DARK."""
        return f"extra{self.extras.index(role) + 1}" if role in self.extras else role

    def by_mode(self, role: str, benchmark: str) -> dict[str, Result]:
        """Results of a role by thinking mode, `none` or `think`."""
        found: dict[str, Result] = {}
        for run in self.roles.get(role, ()):
            if benchmark in run:
                result = run[benchmark]
                other = found.setdefault(result.run["thinking_mode"], result)
                if other is not result:
                    raise Refused(
                        f"{role}: {other.folder} and {result.folder} both have {benchmark}. Say which one counts: --run {role}=FOLDER"
                    )
        return found

    def get(self, role: str, benchmark: str) -> Result | None:
        found = list(self.by_mode(role, benchmark).values())
        if len(found) > 1:
            folders = " and ".join(result.folder for result in found)
            raise Refused(f"{role}: {folders} both have {benchmark}. Say which one counts: --run {role}=FOLDER")
        return found[0] if found else None

    def final(self, role: str, benchmark: str) -> Rate | None:
        result = self.get(role, benchmark)
        return result.final if result else None

    def strict(self, role: str) -> Result | None:
        """ProofBench, track 1: one attempt without the checker and one repair, on every task."""
        result = self.get(role, "proofbench_strict")
        if result and (result.final is None or result.final_means != "1+1" or result.unscored):
            raise Refused(f"{result.folder}/proofbench_strict is no complete 1+1 run, so it cannot stand on the strict track")
        return result


class Published(NamedTuple):
    """The published baseline, and the tasks that every model of that study missed at first."""

    attempt1: Rate
    final: Rate
    missed_by_all: tuple[str, ...]
    others: tuple[Rate, ...]  # what the other models of the study closed in the end


def read_published(proofbench_dir: Path) -> Published:
    """Count the baseline from the per-task table of the ProofBench study."""
    with open(proofbench_dir / "study" / "paired.csv", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    frozen = json.loads((REPO_ROOT / "benchmarks" / "proofbench_strict" / "manifest.json").read_text(encoding="utf-8"))
    if sorted(row["task"] for row in rows) != sorted(task["id"] for task in frozen["tasks"]):
        raise Refused("study/paired.csv does not list the frozen ProofBench tasks")
    firsts = [key for key in rows[0] if key.endswith("_first")]
    passed = {key: Rate(sum(row[key] == "pass" for row in rows), len(rows)) for key in rows[0] if key.endswith(("_first", "_final"))}
    return Published(
        passed["luna_first"], passed["luna_final"], tuple(row["task"] for row in rows if all(row[key] != "pass" for key in firsts)),
        tuple(rate for key, rate in passed.items() if key.endswith("_final") and key != "luna_final"),
    )


class Search(NamedTuple):
    """ProofBench, track 2. Never a number of the strict track."""

    solved: Rate
    max_checks: int
    decomposed: int
    model_label: str
    model: str | None = None  # the file that was searched with
    peak_rss_mb: float | None = None  # of the checker and the model server together


def read_search(path: Path) -> Search:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("track") != TRACK2 or data.get("strict_track_comparable") is not False:
        raise Refused(f"{path.name} is no summary of track 2")
    if data["complete"] is not True:
        raise Refused(f"{path.name}: the run of track 2 is not complete")
    if data["run"]["backend"] != "llama-server":
        raise Refused(f"{path.name}: this run used {data['run']['backend']}, so it is no search on a CPU")
    solved = read_rate(data["scores"]["solved"], path.name)
    if solved is None or solved.total != data["benchmark_tasks"]:
        raise Refused(f"{path.name}: the score does not cover the benchmark")
    return Search(
        solved, data["run"]["search"]["max_checks"], data["scores"]["solved_via_decomposition"], data["run"]["model_label"],
        data["run"].get("model"), data.get("cost", {}).get("peak_rss_mb"),
    )


class Weights(NamedTuple):
    name: str
    bytes: int
    sha256: str
    ram_gb: float | None
    tokens_per_second: float | None

    @property
    def size(self) -> str:
        return f"{self.bytes / 1e9:.1f} GB"


def read_weights(manifest: Mapping, report: Mapping | None, name: str | None) -> Weights:
    """The frozen GGUF file, with the memory that the build measured for exactly this file."""
    files = {item["name"]: item for item in manifest["files"] if item["name"] in manifest["gguf"]}
    if name is None and len(files) != 1:
        raise Refused(f"the manifest holds {len(files)} GGUF files. Choose one with --gguf-name: {', '.join(files)}")
    item = files.get(name) if name else next(iter(files.values()))
    if item is None:
        raise Refused(f"--gguf-name {name}: the manifest has {', '.join(files)}")
    if not re.fullmatch(r"[0-9a-f]{64}", item["sha256"]) or type(item["bytes"]) is not int or item["bytes"] <= 0:
        raise Refused(f"{item['name']}: no valid hash and size in the manifest")
    cpu: Mapping = {}
    if report is not None:
        measured = [variant["cpu"] for variant in report["variants"] if variant["sha256"] == item["sha256"]]
        if not measured:
            raise Refused(f"the GGUF report has no file with the frozen hash of {item['name']}")
        cpu = measured[0]
    return Weights(item["name"], item["bytes"], item["sha256"], cpu.get("peak_rss_gb"), cpu.get("tg128_tokens_per_second"))


class MaskFix(NamedTuple):
    """The strict scores of the tool tasks. If they were counted, also the tasks with a valid tool call, and all valid calls."""

    buggy: Rate
    fixed: Rate
    valid_call_buggy: Rate | None = None
    valid_call_fixed: Rate | None = None
    valid_calls_buggy: int | None = None
    valid_calls_fixed: int | None = None

    @property
    def has_calls(self) -> bool:
        return self.valid_call_buggy is not None and self.valid_call_fixed is not None

    @property
    def leads_with_calls(self) -> bool:
        """Whether the strict score did not move, so that only the valid calls can tell the runs apart."""
        return self.has_calls and self.fixed.passed == self.buggy.passed


def read_valid_calls(tasks: Any, calls: Any, where: str, total: int) -> tuple[Rate, int]:
    """The tasks with a valid tool call, and all valid calls. Each such task has at least one."""
    rate = read_rate(tasks, where)
    if rate is None or rate.total != total:
        raise Refused(f"{where}: the valid calls must be counted over all {total} tasks")
    if type(calls) is not int or calls < rate.passed or (calls > 0 and not rate.passed):
        raise Refused(f"{where}: {calls!r} valid calls do not fit {rate} tasks with one")
    return rate, calls


def read_mask_fix(path: Path) -> MaskFix:
    data = json.loads(path.read_text(encoding="utf-8"))
    buggy, fixed = (read_rate(data[key], f"{path.name}/{key}") for key in ("buggy_mask", "fixed_mask"))
    if buggy is None or fixed is None or buggy.total != fixed.total:
        raise Refused(f"{path.name}: both runs must cover the same tasks")
    tasks, calls = data.get("tasks_with_valid_call"), data.get("valid_calls")
    if tasks is None and calls is None:
        return MaskFix(buggy, fixed)
    if tasks is None or calls is None:
        raise Refused(f"{path.name}: `tasks_with_valid_call` and `valid_calls` belong together")
    (some_buggy, all_buggy), (some_fixed, all_fixed) = (
        read_valid_calls(tasks[key], calls[key], f"{path.name}/{key}", buggy.total) for key in ("buggy_mask", "fixed_mask"))
    return MaskFix(buggy, fixed, some_buggy, some_fixed, all_buggy, all_fixed)


def rerun_trains_more() -> bool:
    """Whether the rerun with the fixed mask also trains projections that v1 left alone, so that the gain is not the mask alone."""
    config = json.loads(S1B_CONFIG.read_text(encoding="utf-8"))
    return not set(config["target_modules"]) <= set(V1_PROJECTIONS)


class Inputs(NamedTuple):
    book: ScoreBook
    published: Published | None
    search: Search | None
    weights: Weights | None
    mask_fix: MaskFix | None
    manifest: Mapping | None
    gguf_report: Mapping | None = None


def add_input_arguments(parser: argparse.ArgumentParser) -> None:
    value = os.environ.get("SVMINI_PROOFBENCH_DIR")
    parser.add_argument("--scores-json", type=Path, required=True, help="written by recompute_scores.py --json-out")
    parser.add_argument("--run", action="append", default=[], metavar="ROLE=FOLDER", help="which folder plays a role; may be repeated")
    parser.add_argument("--extra-baseline", action="append", default=[], metavar="LABEL=FOLDER",
                        help=f"one more model of scores.json to compare with; up to {MAX_EXTRAS} times")
    parser.add_argument("--track2-json", type=Path, help="summary written by eval_track2_search.py")
    parser.add_argument("--proofbench-dir", type=Path, default=Path(value) if value else None,
                        help="pinned ProofBench checkout, for the published baseline (default: $SVMINI_PROOFBENCH_DIR)")
    parser.add_argument("--freeze-manifest", type=Path, help="written by freeze_weights.py")
    parser.add_argument("--gguf-name", help="the file of the manifest that is meant, if it holds several")
    parser.add_argument("--gguf-report", type=Path, help="gguf_build_report.json, for the measured memory")
    parser.add_argument("--s1b-json", type=Path, help="tool tasks before and after the fix of the chat mask")
    parser.add_argument("--out-dir", type=Path, required=True)


def load_inputs(args: argparse.Namespace) -> Inputs:
    def load(path: Path | None) -> Any:
        return None if path is None else json.loads(path.read_text(encoding="utf-8"))

    chosen = dict(item.partition("=")[::2] for item in args.run)
    manifest, gguf_report = load(args.freeze_manifest), load(args.gguf_report)
    if args.gguf_report and manifest is None:
        raise Refused("--gguf-report needs --freeze-manifest")
    book = ScoreBook(load(args.scores_json), chosen, read_extras(args.extra_baseline))
    published = read_published(args.proofbench_dir) if args.proofbench_dir else None
    search = read_search(args.track2_json) if args.track2_json else None
    strict = [book.strict(role) for role in book.compared]
    rates = [*(result.final for result in strict if result), published and published.final, search and search.solved]
    totals = {rate.total for rate in rates if rate}
    if len(totals) > 1:
        raise Refused(f"ProofBench scores of different sizes: {sorted(totals)}")
    return Inputs(
        book, published, search, read_weights(manifest, gguf_report, args.gguf_name) if manifest else None,
        read_mask_fix(args.s1b_json) if args.s1b_json else None, manifest, gguf_report,
    )


def scenario(strict: Rate, search: Rate | None) -> str:
    """Which headline the scores allow: A, B or C of the release plan."""
    if strict.passed >= STRICT_TO_LEAD:
        return "A"
    return "B" if search is not None and search.passed >= SEARCH_TO_LEAD else "C"


# ---- fonts

FAMILIES = {
    "sans": ("Inter", "Geist", "DejaVuSans", "LiberationSans", "Arial"),
    "mono": ("JetBrainsMono", "GeistMono", "DejaVuSansMono", "LiberationMono", "Menlo", "DejaVuSans"),
}
FONT_FOLDERS = ("/usr/share/fonts", "/usr/local/share/fonts", "~/.local/share/fonts", "~/.fonts", "/Library/Fonts", "/System/Library/Fonts")
SVG_FAMILIES = {
    "sans": "Inter, Geist, 'Helvetica Neue', Arial, 'DejaVu Sans', sans-serif",
    "mono": "'JetBrains Mono', 'Geist Mono', Menlo, 'DejaVu Sans Mono', 'DejaVu Sans', monospace",
}


class Fonts:
    """Fonts of `folder` first, then those of the system. A character that a font lacks is taken from the next one."""

    def __init__(self, folder: Path | None = None) -> None:
        self.files: dict[str, Path] = {}
        for place in (*([folder] if folder else ()), *(Path(name).expanduser() for name in FONT_FOLDERS)):
            if place.is_dir():
                for path in sorted(place.rglob("*.[to]tf")):
                    self.files.setdefault(path.stem, path)
        self._opened: dict[tuple, list] = {}
        self._known: dict[tuple, bool] = {}

    def _chain(self, kind: str, bold: bool, size: int) -> list:
        key = kind, bold, size
        if key not in self._opened:
            styles = ("-Bold", "-SemiBold", "[wght]") if bold else ("-Regular", "", "[wght]")
            fonts = []
            for family in FAMILIES[kind]:
                path = next((self.files[family + style] for style in styles if family + style in self.files), None)
                if path is None:
                    continue
                font = ImageFont.truetype(str(path), size, layout_engine=ImageFont.Layout.BASIC)
                try:
                    font.set_variation_by_axes([700 if bold else 400])
                except (OSError, NotImplementedError):  # not a variable font
                    pass
                fonts.append(font)
            self._opened[key] = fonts or [ImageFont.load_default(size)]
        return self._opened[key]

    def _has(self, font: Any, character: str) -> bool:
        key = id(font), character
        if key not in self._known:
            shape, missing = font.getmask(character), font.getmask("\U0010ffff")
            self._known[key] = character.isspace() or shape.size != missing.size or bytes(shape) != bytes(missing)
        return self._known[key]

    def pieces(self, text: str, kind: str, bold: bool, size: int) -> list[tuple[Any, str]]:
        """The text in runs of one font each."""
        chain = self._chain(kind, bold, size)
        runs: list[tuple[Any, str]] = []
        for character in text:
            font = next((font for font in chain if self._has(font, character)), chain[0])
            if runs and runs[-1][0] is font:
                runs[-1] = font, runs[-1][1] + character
            else:
                runs.append((font, character))
        return runs


# ---- a canvas that is written as SVG and as PNG

LIGHT = {
    "ground": "#FAFAFA", "ink": "#0B1220", "soft": "#475569", "mute": "#64748B", "grid": "#E2E8F0", "base": "#C3CBD8", "v1": "#8D9BB0",
    "baseline": "#475569", "v2": "#2563EB", "search": "#059669", "panel": "#EEF6F2",
    "extra1": "#56657B", "extra2": "#A8B2C1", "extra3": "#7C8A9E",
}
DARK = {
    "ground": "#0F172A", "ink": "#F8FAFC", "soft": "#CBD5E1", "mute": "#94A3B8", "grid": "#1E2B42", "base": "#51617A", "v1": "#74869F",
    "baseline": "#A3B1C6", "v2": "#3B82F6", "search": "#10B981", "panel": "#122B33",
    "extra1": "#B4C0D0", "extra2": "#64748B", "extra3": "#8E9CB1",
}
STYLES = {"light": LIGHT, "dark": DARK}
OVERSAMPLE = 2  # Pillow does not smooth the edges of shapes


@lru_cache(maxsize=None)
def _guess(character: str) -> float:
    if character in "iljtfrI.,:;|!'()[] ·":
        return 0.33
    return 0.88 if character in "mwMW@%" else 0.68 if character.isupper() else 0.58


class Canvas:
    def __init__(self, width: int, height: int, colors: Mapping[str, str], fonts: Fonts) -> None:
        self.width, self.height, self.colors, self.fonts = width, height, colors, fonts
        self.shapes: list[tuple[str, dict[str, Any]]] = []

    def _add(self, kind: str, **shape: Any) -> None:
        self.shapes.append((kind, shape))

    def rect(self, x: float, y: float, w: float, h: float, color: str, radius: float = 0, *, bar: bool = False) -> None:
        """With `bar` only the right end is round, as the left one stands on the baseline."""
        if w > 0:
            self._add("rect", x=x, y=y, w=w, h=h, color=self.colors[color], radius=min(radius, w / (1 if bar else 2), h / 2), bar=bar)

    def line(self, points: Sequence[tuple[float, float]], color: str, width: float = 1) -> None:
        self._add("line", points=list(points), color=self.colors[color], width=width)

    def dot(self, x: float, y: float, radius: float, color: str, hollow: bool = False) -> None:
        """A marker with a ring in the color of the ground, so that it stays readable where marks overlap."""
        self._add("dot", x=x, y=y, r=radius + 2, color=self.colors["ground"])
        self._add("dot", x=x, y=y, r=radius, color=self.colors[color])
        if hollow:
            self._add("dot", x=x, y=y, r=radius - 2.5, color=self.colors["ground"])

    def text(
        self, x: float, y: float, text: str, size: int, color: str = "ink", *, bold: bool = False, mono: bool = False, anchor: str = "start"
    ) -> None:
        """`y` is the baseline."""
        face = "mono" if mono else "sans"
        self._add("text", x=x, y=y, text=text, size=size, color=self.colors[color], bold=bold, face=face, anchor=anchor)

    def measure(self, text: str, size: int, bold: bool = False, mono: bool = False) -> float:
        if ImageFont is None:
            return size * sum(0.61 if mono else _guess(character) * (1.06 if bold else 1) for character in text)
        return sum(font.getlength(run) for font, run in self.fonts.pieces(text, "mono" if mono else "sans", bold, size))

    def fit(self, text: str, size: int, width: float, bold: bool = False) -> int:
        """The largest size up to `size` at which the text is no wider than `width`."""
        while size > 10 and self.measure(text, size, bold) > width:
            size -= 1
        return size

    def paragraph(self, x: float, y: float, text: str, size: int, color: str, width: float) -> float:
        """Text with line breaks. Returns the baseline of the line that would follow."""
        line = ""
        for word in text.split():
            longer = f"{line} {word}".strip()
            if line and self.measure(longer, size) > width:
                self.text(x, y, line, size, color)
                y, longer = y + round(size * 1.4), word
            line = longer
        self.text(x, y, line, size, color)
        return y + round(size * 1.4)

    def words(self) -> str:
        return "\n".join(shape["text"] for kind, shape in self.shapes if kind == "text")

    def svg(self) -> str:
        def n(value: float) -> str:
            return f"{value:.2f}".rstrip("0").rstrip(".")

        parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" height="{self.height}" viewBox="0 0 {self.width} {self.height}">',
            f'<rect width="{self.width}" height="{self.height}" fill="{self.colors["ground"]}"/>',
        ]
        for kind, s in self.shapes:
            if kind == "rect" and s["bar"]:
                x, y, w, h, r = s["x"], s["y"], s["w"], s["h"], s["radius"]
                path = f"M{n(x)} {n(y)}h{n(w - r)}a{n(r)} {n(r)} 0 0 1 {n(r)} {n(r)}v{n(h - 2 * r)}a{n(r)} {n(r)} 0 0 1 {n(-r)} {n(r)}h{n(r - w)}z"
                parts.append(f'<path d="{path}" fill="{s["color"]}"/>')
            elif kind == "rect":
                box = f'x="{n(s["x"])}" y="{n(s["y"])}" width="{n(s["w"])}" height="{n(s["h"])}"'
                parts.append(f'<rect {box} rx="{n(s["radius"])}" fill="{s["color"]}"/>')
            elif kind == "line":
                points = " ".join(f"{n(x)},{n(y)}" for x, y in s["points"])
                parts.append(
                    f'<polyline points="{points}" fill="none" stroke="{s["color"]}" stroke-width="{n(s["width"])}" '
                    'stroke-linejoin="round" stroke-linecap="round"/>'
                )
            elif kind == "dot":
                parts.append(f'<circle cx="{n(s["x"])}" cy="{n(s["y"])}" r="{n(s["r"])}" fill="{s["color"]}"/>')
            else:
                weight = ' font-weight="700"' if s["bold"] else ""
                parts.append(
                    f'<text x="{n(s["x"])}" y="{n(s["y"])}" font-family="{SVG_FAMILIES[s["face"]]}" font-size="{s["size"]}"{weight} '
                    f'fill="{s["color"]}" text-anchor="{s["anchor"]}">{escape(s["text"])}</text>'
                )
        return "\n".join([*parts, "</svg>\n"])

    def image(self, scale: int = 2) -> Any:
        k = scale * OVERSAMPLE
        image = Image.new("RGB", (self.width * k, self.height * k), self.colors["ground"])
        draw = ImageDraw.Draw(image)
        for kind, s in self.shapes:
            if kind == "rect":
                box = (s["x"] * k, s["y"] * k, (s["x"] + s["w"]) * k - 1, (s["y"] + s["h"]) * k - 1)
                corners = (False, True, True, False) if s["bar"] else None
                draw.rounded_rectangle(box, s["radius"] * k, fill=s["color"], corners=corners)
            elif kind == "line":
                points = [(x * k, y * k) for x, y in s["points"]]
                draw.line(points, fill=s["color"], width=max(1, round(s["width"] * k)), joint="curve")
            elif kind == "dot":
                draw.circle((s["x"] * k, s["y"] * k), s["r"] * k, fill=s["color"])
            else:
                runs = self.fonts.pieces(s["text"], s["face"], s["bold"], s["size"] * k)
                width = sum(font.getlength(run) for font, run in runs)
                x = s["x"] * k - {"start": 0, "middle": width / 2, "end": width}[s["anchor"]]
                for font, run in runs:
                    draw.text((x, s["y"] * k), run, font=font, fill=s["color"], anchor="ls")
                    x += font.getlength(run)
        return image.resize((self.width * scale, self.height * scale), Image.Resampling.LANCZOS)


# ---- figures

MARGIN = 72
BENCH_LABELS = {"base": "Qwen3.5-4B Base", "v1": f"{MODEL} v1", "v2": f"{MODEL} v2"}


def hero(inputs: Inputs, colors: Mapping[str, str], fonts: Fonts) -> Canvas | None:
    """One thought: how many of the 100 proofs each model closes under the same strict rules."""
    v2 = inputs.book.strict("v2")
    if v2 is None:
        return None
    canvas = Canvas(1600, 900, colors, fonts)
    before = {role: result.final for role in ("v1", "base") if (result := inputs.book.strict(role))}
    luna, search = inputs.published, inputs.search
    total = v2.final.total

    if scenario(v2.final, None) == "A" and luna and v2.final.passed > luna.final.passed:
        title = f"A 4B model closes {v2.final.passed} of {total} proofs. {BASELINE}: {luna.final.passed}."
    elif before:
        role, rate = next(iter(before.items()))
        title = f"{BENCH_LABELS[role]} closed {rate.passed} of {total} proofs. v2 closes {v2.final.passed}."
    else:
        title = f"{MODEL} v2 closes {v2.final.passed} of {total} proofs"
    canvas.text(MARGIN, 88, f"{total} proof holes in AnTT, the proof language of Rattle", 22, "mute", bold=True)
    canvas.text(MARGIN, 152, title, canvas.fit(title, 50, 1600 - 2 * MARGIN, bold=True), bold=True)

    right = 1040 if search else 1600 - MARGIN
    canvas.text(MARGIN, 232, "ProofBench Track 1 · Exact 1+1 Strict Protocol", 27, bold=True)
    canvas.text(MARGIN, 264, "0 checker calls before attempt 1, then one repair from the checker's error", 20, "soft")
    rows = [(BENCH_LABELS[role], before[role], role, "") for role in ("v1", "base") if role in before]
    if luna:
        rows.append((BASELINE, luna.final, "baseline", "published ProofBench result"))
    for label in inputs.book.extras:
        if result := inputs.book.strict(label):
            mode = "no-think" if result.run["thinking_mode"] == "none" else "<think>"
            rows.append((label, result.final, inputs.book.color(label), f"same harness, {mode}"))
    rows.append((f"{MODEL} v2 (Strict)", v2.final, "v2", ""))
    # Up to four rows are equally high. With more of them v2 keeps its size, and the others share what is above it.
    crowded = len(rows) > 4
    pitch, bar_end = (510 - 150) / (len(rows) - 1) if crowded else 510 / len(rows), right - 150
    for place, (name, rate, color, note) in enumerate(rows):
        own = color == "v2"
        if own or not crowded:
            size, under, bar, number, digits = 28 if own else 24, 20, (36, 44), 90 if own else 75, 100 if own else 46
            y = 318 + 510 - 125 if crowded else 318 + pitch * place + (pitch - 125) / 2
        else:
            high = min(44, pitch - 38)
            digits = min(46, round(high) + 10)
            size, under, bar, number, y = 20, 16, (24, high), 24 + high / 2 + 0.36 * digits, 318 + pitch * place
        canvas.text(MARGIN, y + under, name, size, bold=own, color="ink" if own else "soft")
        if note:
            canvas.text(MARGIN + canvas.measure(name, size) + 16, y + under, note, min(18, size - 2), "mute")
        canvas.rect(MARGIN, y + bar[0], bar_end - MARGIN, bar[1], "grid", 6, bar=True)
        canvas.rect(MARGIN, y + bar[0], (bar_end - MARGIN) * rate.passed / total, bar[1], color, 6, bar=True)
        canvas.text(right, y + number, str(rate.passed), digits, bold=True, color="ink" if own else "soft", anchor="end")
    canvas.text(right, 850, f"of {total}", 20, "mute", anchor="end")
    how = "Attempt 1 plus one repair on the same frozen tasks."
    if luna:
        how += f" {BASELINE.split()[-1]} got them in one batch, {MODEL} one at a time."
    canvas.text(MARGIN, 850, how, canvas.fit(how, 18, right - 90 - MARGIN), "mute")

    if search:
        canvas.line([(1086, 206), (1086, 850)], "mute", 1.5)
        x, width = 1160, 340
        canvas.rect(1128, 206, 400, 644, "panel", 18)
        canvas.rect(x, 250, 36, 8, "search", 4)
        gpu_sweep = bool(search.peak_rss_mb and search.peak_rss_mb > 5000)
        name = f"{MODEL} v2 + svmini prove" if gpu_sweep else f"{MODEL} v2 + svmini prove (CPU)"
        canvas.text(x, 300, name, canvas.fit(name, 24, width, bold=True), bold=True)
        note = f"Separate protocol · hole-search ≤{search.max_checks} checks" if gpu_sweep else f"Separate protocol · local CPU search ≤{search.max_checks} checks"
        canvas.text(x, 332, note, canvas.fit(note, 20, width), "soft")
        number = str(search.solved.passed)
        canvas.text(x - 3, 452, number, 92, bold=True)
        canvas.text(x + canvas.measure(number, 92, bold=True) + 8, 452, f"/{search.solved.total}", 34, "soft", bold=True)
        canvas.rect(x, 484, width, 14, "grid", 7)
        canvas.rect(x, 484, width * search.solved.passed / search.solved.total, 14, "search", 7)
        facts = ["runs on CPU" if gpu_sweep else "CPU only", "no teacher model"]
        if inputs.weights:
            memory = [f"{inputs.weights.ram_gb:.1f} GB RAM"] if inputs.weights.ram_gb else []
            facts = [f"{inputs.weights.size} GGUF", *memory, *facts]
        y = 548
        line: list[str] = []
        for fact in [*facts, ""]:
            if line and (not fact or canvas.measure(" · ".join([*line, fact]), 19, bold=True) > width - 32):
                pill = " · ".join(line)
                canvas.rect(x, y, canvas.measure(pill, 19, bold=True) + 32, 40, "ground", 20)
                canvas.text(x + 16, y + 27, pill, 19, bold=True)
                y, line = y + 52, []
            line.append(fact)
        canvas.paragraph(x, 766, "The checker answers during this search, so the score is not comparable with the bars on the left.", 18, "soft", width)
    return canvas


STAGES = {"base": "Base", "s2": "S2 SFT", "s3_r1": "S3 Round 1", "s3_r2": "S3 Round 2", "s3_r3": "S3 Round 3", "s3_dpo": "+DPO"}
UNQUANTIZED = {"fp16": "FP16", "bf16": "BF16"}  # the first one that was scored is what the others are compared with
FORMATS = UNQUANTIZED | {"q4": "Q4_K_M + imatrix", "hybrid": "DeltaNet hybrid", "q5": "Q5_K_M + imatrix"}


def heading(canvas: Canvas, x: float, y: float, title: str, note: str) -> None:
    canvas.text(x, y, title, 25, bold=True)
    canvas.text(x, y + 28, note, 18, "soft")


def not_measured(canvas: Canvas, x: float, y: float, width: float) -> None:
    canvas.rect(x, y, width, 90, "grid", 12)
    canvas.text(x + width / 2, y + 52, "Not measured yet", 20, "soft", anchor="middle")


def legend(canvas: Canvas, x: float, y: float, entries: Iterable[tuple[str, str, bool]], width: float = math.inf) -> float:
    """Returns the baseline of the last line, as there is a new one where `width` ends."""
    left = x
    for name, color, hollow in entries:
        wide = 22 + canvas.measure(name, 18)
        if x > left and x + wide > left + width:
            x, y = left, y + 26
        canvas.dot(x + 7, y - 6, 7, color, hollow)
        canvas.text(x + 22, y, name, 18, "soft")
        x += wide + 26
    return y


def _stages(canvas: Canvas, book: ScoreBook, x: float, y: float, width: float) -> bool:
    found = {stage: modes for stage in STAGES if (modes := book.by_mode(stage, "dev_150"))}
    points = {
        mode: [(place, modes[mode].final) for place, modes in enumerate(found.values()) if mode in modes and modes[mode].final]
        for mode in ("none", "think")
    }
    known = [rate for line in points.values() for _, rate in line]
    sizes = {rate.total for rate in known}
    if len(sizes) > 1:
        raise Refused(f"dev_150 was scored on different numbers of tasks: {sorted(sizes)}")
    note = f"accepted after 1+1, {sizes.pop()} tasks that antt alone can grade" if sizes else "accuracy by stage"
    heading(canvas, x, y, "dev_150 by training stage", note)
    if len(found) < 2 or not known:
        not_measured(canvas, x, y + 60, width)
        return False
    top = min(100, 10 * math.ceil(max(rate.percent for rate in known) / 10 + 0.5))
    y0, y1, left = y + 330, y + 90, x + 56
    for tick in range(0, top + 1, 10 if top <= 50 else 20):
        level = y0 - (y0 - y1) * tick / top
        canvas.line([(left, level), (x + width, level)], "grid")
        canvas.text(left - 12, level + 6, f"{tick}%", 16, "mute", anchor="end")
    step = (x + width - left - 90) / (len(found) - 1)
    for place, stage in enumerate(found):
        canvas.text(left + 45 + step * place, y0 + 30, STAGES[stage], 17, "soft", anchor="middle")
    for mode, color in (("think", "baseline"), ("none", "v2")):
        line = [(left + 45 + step * place, y0 - (y0 - y1) * rate.percent / top, rate) for place, rate in points[mode]]
        if len(line) > 1:
            canvas.line([(px, py) for px, py, _ in line], color, 3)
        for px, py, rate in line:
            canvas.dot(px, py, 7, color, hollow=mode == "think")
            if mode == "none" or not points["none"]:
                canvas.text(px, py - 18, f"{rate.percent:.0f}%", 19, bold=True, anchor="middle")
    legend(canvas, x + width - 270, y, [entry for mode, entry in (
        ("none", ("no-think", "v2", False)), ("think", ("<think>", "baseline", True))) if points[mode]])
    return True


def _domains(canvas: Canvas, book: ScoreBook, x: float, y: float, width: float, bottom: float) -> bool:
    found = {role: result for role in book.compared if (result := book.get(role, "rattlebench_1000"))}
    shares = {role: f"{role} {result.final.percent:.0f}%" for role, result in found.items() if result.final}
    totals = " → ".join(share for role, share in shares.items() if role not in book.extras)
    heading(canvas, x, y, "RattleBench-1000 by domain", f"accepted after 1+1 · {totals}" if totals else "Base, v1 and v2")
    if "v2" not in found:
        not_measured(canvas, x, y + 60, width)
        return False
    # A hollow dot is a model that was only measured, so its colour is not all that tells it apart.
    under = legend(canvas, x, y + 66, [
        (shares.get(role, role) if role in book.extras else role, book.color(role), role in book.extras) for role in found], width)
    rows = sorted(
        ((group, final) for group, (_, final, _) in found["v2"].groups.items() if final), key=lambda row: (-row[1].percent, row[0])
    )
    left, right, y1 = x + 220, x + width - 64, under + 46
    pitch = (bottom - 34 - y1) / len(rows)
    for tick in range(0, 101, 25):
        level = left + (right - left) * tick / 100
        canvas.line([(level, y1 - 8), (level, bottom - 34)], "grid")
        canvas.text(level, bottom - 6, f"{tick}%", 16, "mute", anchor="middle")
    for place, (group, own) in enumerate(rows):
        level = y1 + pitch * (place + 0.5)
        shares = {role: rate.percent for role, result in found.items() if (rate := result.groups.get(group, (None, None, 0))[1])}
        name = canvas.fit(group, 18, 160)
        canvas.text(x, level + 6, group, name, "ink")
        canvas.text(left - 16, level + 6, str(own.total), 15, "mute", anchor="end")
        ends = [left + (right - left) * share / 100 for share in shares.values()]
        canvas.line([(min(ends), level), (max(ends), level)], "grid", 3)
        for role, share in shares.items():
            canvas.dot(left + (right - left) * share / 100, level, 7, book.color(role), hollow=role in book.extras)
        canvas.text(x + width, level + 6, f"{own.percent:.0f}%", 18, bold=True, anchor="end")
    return True


def _quantized(canvas: Canvas, book: ScoreBook, x: float, y: float, width: float) -> bool:
    found = {role: rate for role in FORMATS if (rate := book.final(role, "dev_150"))}
    heading(canvas, x, y, "Quantization fidelity", "dev_150 after 1+1, against the unquantized weights")
    reference = next((role for role in UNQUANTIZED if role in found), None)
    if reference is None or found.keys() <= UNQUANTIZED.keys():
        not_measured(canvas, x, y + 60, width)
        return False
    left, right, pitch = x + 230, x + width - 90, min(62, 190 / (len(found) - 1))
    for place, (role, rate) in enumerate(found.items()):
        level = y + 62 + pitch * place
        canvas.text(x, level + 16, FORMATS[role], 19)
        if role != reference:
            points = round(rate.percent - found[reference].percent, 1) + 0.0
            canvas.text(x, level + 38, f"{points:+.1f} points".replace("-", "−"), 16, "mute")
        canvas.rect(left, level, right - left, 24, "grid", 4, bar=True)
        canvas.rect(left, level, (right - left) * rate.percent / 100, 24, "baseline" if role in UNQUANTIZED else "v2", 4, bar=True)
        canvas.text(x + width, level + 20, f"{rate.percent:.1f}%", 20, bold=True, anchor="end")
    return True


def trajectory(inputs: Inputs, colors: Mapping[str, str], fonts: Fonts) -> Canvas | None:
    canvas = Canvas(1600, 1000, colors, fonts)
    rounds = any(inputs.book.by_mode(stage, "dev_150") for stage in STAGES if stage.startswith("s3"))
    canvas.text(MARGIN, 88, "Trained on its own accepted proofs" if rounds else "Training, domains and quantization", 42, bold=True)
    if rounds:
        note = "The model proposes, the checker decides, and accepted proofs become the next training set. No teacher model."
        canvas.text(MARGIN, 122, note, 20, "soft")
    drawn = [
        _stages(canvas, inputs.book, MARGIN, 200, 740),
        _domains(canvas, inputs.book, 900, 200, 628, 950),
        _quantized(canvas, inputs.book, MARGIN, 660, 740),
    ]
    return canvas if any(drawn) else None


MODULES = ("curve", "checks", "extensions", "walk", "escrow", "rules")


def _bars(canvas: Canvas, x: float, y: float, width: float, rows: Iterable[tuple[str, Rate, str]], label: float, pitch: float = 54) -> None:
    right = x + width - 90
    for place, (name, rate, color) in enumerate(rows):
        level = y + pitch * place
        own = color == "v2"
        canvas.text(x, level + 18, name, canvas.fit(name, 19, label - 14, bold=own), bold=own)
        canvas.rect(x + label, level, right - x - label, 24, "grid", 4, bar=True)
        canvas.rect(x + label, level, (right - x - label) * rate.passed / rate.total, 24, color, 4, bar=True)
        canvas.text(x + width, level + 20, str(rate), 21, bold=True, anchor="end")


def _modules(canvas: Canvas, book: ScoreBook, x: float, y: float, width: float, bottom: float) -> bool:
    found = {role: result for role in book.compared if (result := book.get(role, "rat_sdk"))}
    heading(canvas, x, y, "fwmu/rat-sdk: Solana program proofs", "holes closed after 1+1, by module")
    if "v2" not in found:
        not_measured(canvas, x, y + 60, width)
        return False
    under = legend(canvas, x, y + 66, [(role, book.color(role), False) for role in found], width)
    groups = found["v2"].groups
    order = sorted(groups, key=lambda group: (MODULES.index(group) if group in MODULES else len(MODULES), group))
    scored = [group for group in order if groups[group][1]]
    others = [f"{group} {groups[group][2]}" for group in order if groups[group][2]]
    pitch = min(150, (bottom - 40 - under - 30) / max(1, len(scored)))
    step = min(26, (pitch - 14) / len(found))
    left, right = x + 180, x + width - 76
    for place, group in enumerate(scored):
        level = under + 34 + pitch * place
        first = group == "curve"
        canvas.text(x, level + 24, group, 26 if first else 21, bold=first)
        if first:
            canvas.text(x, level + 48, "bonding curve", 16, "mute")
        for row, (role, result) in enumerate(found.items()):
            rate = result.groups.get(group, (None, None, 0))[1]
            if rate is None:
                continue
            top, high, own = level + step * row, step * 20 / 26, role == "v2"
            canvas.rect(left, top, right - left, high, "grid", 4, bar=True)
            canvas.rect(left, top, (right - left) * rate.passed / rate.total, high, book.color(role), 4, bar=True)
            size = min(19 if own else 17, round(step * 0.85))
            canvas.text(x + width, top + high * 0.85, str(rate), size, "ink" if own else "soft", bold=own, anchor="end")
    if others:
        canvas.text(x, bottom, f"Not scored here, because they need a full Rattle build: {', '.join(others)}.", 16, "mute")
    return bool(scored)


def solana_and_lean(inputs: Inputs, colors: Mapping[str, str], fonts: Fonts) -> Canvas | None:
    canvas = Canvas(1600, 900, colors, fonts)
    book = inputs.book
    title = "Solana proofs and Lean"
    if (result := book.get("v2", "rat_sdk")) and result.final:
        curve = result.groups.get("curve", (None, None, 0))[1]
        what, rate = ("Solana bonding curve", curve) if curve and curve.passed else ("Solana program proofs", result.final)
        title = f"{what}: {rate.passed} of {rate.total} scored holes closed"
    canvas.text(MARGIN, 88, title, 42, bold=True)
    drawn = [_modules(canvas, book, MARGIN, 160, 820, 850)]
    lean = {role: rate for role in book.compared if (rate := book.final(role, "lean_50"))}
    x, width = 980, 548
    heading(canvas, x, 160, "Lean 4: 50 tasks from the v1 release", "solved in 4 samples each, kept as a regression check")
    if "v2" in lean:
        rows = [(BENCH_LABELS.get(role, role), rate, book.color(role)) for role, rate in lean.items()]
        _bars(canvas, x, 226, width, rows, 190, min(54, 220 / len(rows)))
        drawn.append(True)
    else:
        not_measured(canvas, x, 220, width)
    if fix := inputs.mask_fix:
        y = 480
        also = "; the rerun adds DeltaNet layers" if rerun_trains_more() else ""
        note, before, after, color = f"tool tasks, same v1 data{also}", fix.buggy, fix.fixed, "baseline"
        if fix.leads_with_calls:
            note = f"tasks with valid tool calls (strict plan pass: {fix.buggy} → {fix.fixed}){also}"
            before, after = fix.valid_call_buggy, fix.valid_call_fixed
            color = "v2" if after.passed > before.passed else "baseline"
        canvas.text(x, y, "The v1 chat mask bug", 25, bold=True)
        under = canvas.paragraph(x, y + 28, note, 18, "soft", width)  # as in `heading`, but the longer note needs two lines
        _bars(canvas, x, under + 13, width, [("v1, buggy mask", before, "v1"), ("rerun, fixed mask", after, color)], 190)
        drawn.append(True)
    return canvas if any(drawn) else None


FIGURES = {"hero_proofbench": hero, "s3_trajectory": trajectory, "solana_and_lean": solana_and_lean}


def draw_all(inputs: Inputs, out_dir: Path, style: str = "light", font_dir: Path | None = None) -> list[Path]:
    """Draw what the inputs allow. Nothing is written if a figure would say what must not be published."""
    fonts = Fonts(font_dir)
    figures = {name: figure for name, draw in FIGURES.items() if (figure := draw(inputs, STYLES[style], fonts))}
    require_public({name: figure.words() for name, figure in figures.items()})
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, figure in figures.items():
        written.append(out_dir / f"{name}.svg")
        written[-1].write_text(figure.svg(), encoding="utf-8")
        if Image is not None:
            written.append(out_dir / f"{name}.png")
            figure.image().save(written[-1], optimize=True, dpi=(144, 144))
    return written


def notes_on(inputs: Inputs) -> list[str]:
    """What the figures do not show, so that nobody has to find out by looking."""
    found = [f"{folder} plays no known role and is not shown (use --run ROLE={folder})" for folder in inputs.book.unused]
    found += [f"no strict ProofBench run of {role}" for role in ("base", "v1") if inputs.book.strict(role) is None]
    found += [
        f"no {name} run of {label}, so it is not shown there" for label in inputs.book.extras for name in COMPARED if not inputs.book.get(label, name)
    ]
    for value, what in (
        (inputs.published, f"no --proofbench-dir, so {BASELINE} is not shown"), (inputs.search, "no --track2-json, so the CPU search is not shown"),
        (inputs.weights, "no --freeze-manifest, so the file size is not shown"),
    ):
        if value is None:
            found.append(what)
    return found


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_input_arguments(parser)
    parser.add_argument("--style", choices=STYLES, default="light")
    parser.add_argument("--font-dir", type=Path, help="folder with .ttf files of Inter or Geist (default: the fonts of the system)")
    args = parser.parse_args(argv)
    try:
        inputs = load_inputs(args)
        written = draw_all(inputs, args.out_dir, args.style, args.font_dir)
    except (OSError, ValueError, KeyError) as error:
        print(f"make_charts: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    notes = notes_on(inputs) + [f"{name} is not drawn: its scores are missing" for name in FIGURES if not (args.out_dir / f"{name}.svg") in written]
    if Image is None:
        notes.append("Pillow is not installed, so there are only SVG files")
    for note in notes:
        print(f"NOTE {note}", file=sys.stderr)
    for path in written:
        print(path)
    return 0 if written else 2


if __name__ == "__main__":
    raise SystemExit(main())
