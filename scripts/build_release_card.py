"""Write the model card and the thread draft from saved scores and the freeze manifest.

    python3 scripts/build_release_card.py --scores-json scores.json --track2-json TRACK2_summary.json --proofbench-dir PROOFBENCH \
        --freeze-manifest freeze_manifest.json --gguf-report gguf_build_report.json --out-dir release

Writes `MODEL_CARD.md` and `X_THREAD_DRAFT.md`. Every score is read from the given files, as in `make_charts.py`, and what was not
measured is not mentioned. The strict score of ProofBench picks the headline:

    A   36 or more                                  names the published baseline
    B   less, and 50 or more with the CPU search    the way from v1 to v2, without the baseline
    C   anything weaker                             the same, with the bonding curve and the bug of v1

The search is a protocol of its own. It never stands in one table or sentence with the strict scores.

Models of `--extra-baseline` stand in the tables of the results, with what their runs depended on, and in a reply behind the planned
posts. They never change the headline.

`--r4hu1k-json` holds {"received_at": "2026-12-27 15:00 UTC", "proofs": SCORE}, for the proofs that were sent after the freeze.
Earlier ones are refused. Nothing is written if one of the texts holds what must not be published. Links that are not given stay
as <placeholders> and are listed in the draft. Exit code 0 means written, 2 means refused.
"""
from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
import json
from pathlib import Path
import re
import sys
from typing import NamedTuple

REPO_ROOT = Path(__file__).resolve().parents[1]
for entry in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from make_charts import (
    BASELINE, BENCH_LABELS, COMPARED, FIGURES, FORMATS, MODEL, MODULES, STAGES, V1_PROJECTIONS, Inputs, Rate, Refused, Result,
    add_input_arguments, load_inputs, read_rate, require_public, rerun_trains_more, scenario,
)

from svmini import cli
from svmini.constants import (
    BASE_MODEL_ID, BASE_MODEL_REVISION, DEFAULT_MAX_LENGTH, DELTANET_LAYERS, EXPECTED_LORA_PAIR_COUNT, FULL_ATTENTION_LAYERS, LEAN_VERSION,
    LORA_ALPHA, LORA_DROPOUT, LORA_R, LORA_TARGET_MODULES, NUM_LAYERS, RATTLE_COMMIT,
)
from svmini.eval_engine import BENCHMARK_FILES, FROZEN_LIST

CARD, THREAD = "MODEL_CARD.md", "X_THREAD_DRAFT.md"
TIME = "%Y-%m-%d %H:%M UTC"
SERVER_CONTEXT = 8192  # as in the measurement of the memory
SAVED_AS = {"float16": "FP16", "float32": "FP32"}  # `freeze_weights.py` refuses merged weights in any other format
FP16_FILE = re.compile(r"(?:^|[-_.])f(?:p|loat)?16\.gguf$", re.I)
CPU_SEARCH_MB = 5000  # a server that needs more than this has a GPU backend loaded: the measurement on a CPU stays below
BENCHMARK_NOTES = {
    "proofbench_strict": "holes in the Nat, Int, Fin and List libraries of AnTT",
    "rattlebench_1000": "holes in the AnTT files of Rattle",
    "dev_150": "holes that chose the checkpoints, so no test set",
    "rat_sdk": "holes in proofs about Solana programs",
    "lean_50": "Lean tasks from the v1 release",
}


class Links(NamedTuple):
    repo: str
    weights: str
    dataset: str


class Proofs(NamedTuple):
    """What the model did with proofs that arrived after its weights were frozen."""

    received_at: str
    solved: Rate


def read_proofs(path: Path, frozen_at: str) -> Proofs:
    data = json.loads(path.read_text(encoding="utf-8"))
    if datetime.strptime(data["received_at"], TIME) <= datetime.strptime(frozen_at, TIME):
        raise Refused(f"{path.name}: the proofs arrived at {data['received_at']}, but the weights were frozen at {frozen_at}")
    solved = read_rate(data["proofs"], path.name)
    if solved is None:
        raise Refused(f"{path.name} holds no proof")
    return Proofs(data["received_at"], solved)


def read_saved_format(manifest: Mapping, gguf_report: Mapping | None = None) -> str | None:
    """The format of the merged weights, from the merge report that was frozen with them.

    If they were not frozen, the report of the GGUF build counts, as long as it names the frozen adapter. Else None.
    """
    if "merged" in manifest:
        report = manifest["merged"].get("merge_report")
    else:
        report = ((gguf_report or {}).get("merged") or {}).get("merge_report")
        frozen = manifest.get("adapter", {}).get("sha256")
        if report is not None and (frozen is None or report.get("adapter_sha256") != frozen):
            report = None
    if report is None:
        return None
    if report["merge_dtype"] != "float32" or report["save_dtype"] not in SAVED_AS:
        raise Refused(f"the weights were merged in {report['merge_dtype']} and saved as {report['save_dtype']}, which no frozen release is")
    return SAVED_AS[report["save_dtype"]]


def frozen_hashes() -> dict[str, str]:
    """The hash of each benchmark file, by the name of the benchmark."""
    lines = (REPO_ROOT / "benchmarks" / FROZEN_LIST).read_text(encoding="utf-8").splitlines()
    listed = dict(reversed(line.split("  ", 1)) for line in lines if line)
    return {name: listed[f"benchmarks/{file}"] for name, file in BENCHMARK_FILES.items()}


class Release:
    """The checked inputs, and what the headline may say."""

    def __init__(self, inputs: Inputs, proofs: Proofs | None, links: Links) -> None:
        book = inputs.book
        if inputs.manifest is None or inputs.weights is None:
            raise Refused("the card needs the hashes of the frozen weights: --freeze-manifest")
        self.hashes = frozen_hashes()
        for name, sha256 in book.hashes.items():
            if self.hashes.get(name) != sha256:
                raise Refused(f"{name}: the scores were made on another file than the frozen one")
        strict = {role: result for role in ("base", "v1", "v2") if (result := book.strict(role))}
        if "v2" not in strict or len(strict) < 2:
            raise Refused("the headline needs a strict ProofBench run of v2, and one of v1 or the base model")
        self.inputs, self.book, self.proofs, self.links = inputs, book, proofs, links
        self.weights, self.search, self.published = inputs.weights, inputs.search, inputs.published
        self.frozen_at = inputs.manifest["frozen_at"]
        self.saved_as = read_saved_format(inputs.manifest, inputs.gguf_report)
        self.strict = strict
        self.before = "v1" if "v1" in strict else "base"
        self.old, self.new = strict[self.before].final, strict["v2"].final
        if self.new.passed <= self.old.passed:
            raise Refused(f"v2 closes {self.new} under the strict protocol and {self.before} {self.old}. No planned headline fits that")
        self.scenario = scenario(self.new, self.search.solved if self.search else None)
        if self.scenario == "A" and not (self.published and self.new.passed > self.published.final.passed):
            raise Refused(f"scenario A compares with {BASELINE}: give --proofbench-dir, and a strict score above the baseline")

    def rate(self, role: str, benchmark: str, group: str | None = None) -> Rate | None:
        result = self.book.get(role, benchmark)
        if result is None or group is None:
            return result.final if result else None
        return result.groups.get(group, (None, None, 0))[1]

    @property
    def curve(self) -> Rate | None:
        rate = self.rate("v2", "rat_sdk", "curve")
        return rate if rate and rate.passed else None

    @property
    def hard_firsts(self) -> list[str]:
        """Tasks that all models of the study missed at first and v2 closed at its first attempt."""
        solved = self.strict["v2"].frontier
        return [task for task in (self.published.missed_by_all if self.published else ()) if solved.get(task, {}).get("attempt1")]


def listed(items: Sequence[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


# ---- the thread


def search_line(release: Release) -> str:
    search = release.search
    if not search:
        return ""
    how = "recursive hole-search" if (search.peak_rss_mb and search.peak_rss_mb > CPU_SEARCH_MB) else "proof search on the CPU"
    return f"separate protocol, with {how} and up to {search.max_checks} checker runs per hole: {search.solved}"


def hard_line(release: Release) -> str:
    tasks = release.hard_firsts
    if not tasks:
        return ""
    missed = len(release.published.missed_by_all)
    return f"{missed} tasks were missed by every model of the ProofBench study on the first try. v2 closed {listed(tasks)} on attempt 1"


def opening_post(release: Release) -> list[str]:
    old, new = release.old, release.new
    name = "v1" if release.before == "v1" else "the base model"
    size = f"one {release.weights.size} file, runs on CPU"
    if release.scenario == "C":
        curve = release.curve
        return [
            "you asked for a flop. here is what came out",
            f"{old.passed} → {new.passed} out of {new.total} on ProofBench over a weekend, under the exact 1+1 protocol. no teacher model",
            f"it closes {curve.passed} of the {curve.total} scored holes in the proofs of a Solana bonding curve (fwmu/rat-sdk)" if curve else "",
            "v1 also had a bug of mine in the chat mask. postmortem below",
            search_line(release),
            size,
        ]
    result = f"{old.passed} → {new.passed} out of {new.total} on ProofBench under the exact 1+1 protocol"
    if release.scenario == "A":
        result = f"now it closes {new} on ProofBench under the exact 1+1 protocol. {BASELINE} gets {release.published.final.passed}"
    return [
        "someone in my replies wanted to see my 4B model flop on Rattle",
        f"fair. {name} did: {old}",
        "so i left it alone with the compiler for a weekend. no teacher model, just open source proofs and a checker that says no",
        result,
        hard_line(release) if release.scenario == "A" else "",
        search_line(release),
        size,
    ]


def freeze_post(release: Release) -> list[str]:
    weights, proofs = release.weights, release.proofs
    if proofs:
        sent = f"then @r4hu1k sent theirs. v2 closed {proofs.solved.passed} of {proofs.solved.total}"
    else:
        sent = "@r4hu1k your turn. send me your proofs, nobody can say i trained on them"
    return [
        f"i froze the weights on {release.frozen_at}, before any new proof came in",
        f"{weights.name}\nsha256 {weights.sha256}",
        sent,
        "how the search works: the model may answer with holes. it writes one step with ?h1 and ?h2 in it, antt checks that the step fits, "
        "and each hole becomes a smaller goal. if a branch dies it goes back and tries another one. only the checker decides what counts",
        hard_line(release) if release.scenario != "A" else "",
    ]


def bug_post(release: Release) -> list[str]:
    fix = release.inputs.mask_fix
    layers = (
        f"v1 also trained {len(V1_PROJECTIONS)} of the {len(LORA_TARGET_MODULES)} projections, so the mixers of {len(DELTANET_LAYERS)} of the "
        f"{NUM_LAYERS} layers got no adapter at all. v2 trains all of them"
    )
    if fix and rerun_trains_more():
        layers += ". the rerun does too, so the difference is not the mask alone"
    score = ""
    if fix and fix.leads_with_calls:
        score = (
            f"same v1 data with the fixed mask: tasks making valid tool calls went {fix.valid_call_buggy} → {fix.valid_call_fixed} "
            f"({fix.valid_calls_buggy} → {fix.valid_calls_fixed} valid calls), while strict end-to-end plan pass stayed {fix.buggy} → {fix.fixed}"
        )
    elif fix:
        score = f"tool tasks, same data: {fix.buggy} with the old mask, {fix.fixed} with the fixed one"
    return [
        "v1 had a bug, and it was mine",
        "the chat template puts an empty <think> block only in front of the last answer. my mask counted it for every answer, so all "
        "earlier labels slid by the length of that block. v1 never learned how a tool call starts, and it did learn how the next user "
        "message starts",
        score,
        layers,
        "now an example is thrown out unless its labels decode back to exactly the answer",
    ]


def install_commands(release: Release) -> list[str]:
    return [
        f"pip install git+{release.links.repo}",
        f"hf download {release.links.weights} {release.weights.name} --local-dir .",
        f"llama-server -m {release.weights.name} -c {SERVER_CONTEXT} -np 1 &\nsvmini prove YOUR_FILE.antt",
    ]


def run_post(release: Release) -> list[str]:
    links = release.links
    return [
        "run it on your laptop, no GPU",
        "\n".join(install_commands(release)),
        "you also need llama.cpp and the antt binary from anthropics/rattle",
        f"code: {links.repo}\nweights: https://huggingface.co/{links.weights}\ndata: {links.dataset}",
    ]


def comparison_reply(release: Release) -> list[str]:
    """The extra baselines, which no planned post names."""
    book = release.book
    titles = {"proofbench_strict": "ProofBench, exact 1+1 protocol", "rattlebench_1000": "RattleBench-1000, 1+1", "rat_sdk": "fwmu/rat-sdk, 1+1"}
    parts = ["other models on the same frozen tasks, with the same checker"]
    for name, title in titles.items():
        if any(release.rate(label, name) for label in book.extras):
            rates = {BENCH_LABELS.get(role, role): release.rate(role, name) for role in (*book.extras, "v2")}
            parts.append("\n".join([title, *(f"{label}: {rate}" for label, rate in rates.items() if rate)]))
    return [*parts, "the prompts were made for my model, so the others may do better with their own. settings and revisions are in the model card"]


def before_posting(release: Release) -> list[str]:
    """What the draft cannot know or do by itself."""
    found = [f"Fill in `{link}`." for link in release.links if link.startswith("<")]
    run = release.strict["v2"].run
    if run["backend"] == "vllm":
        found.append(
            f"The strict score of v2 was measured with vLLM (`{run['model_label']}`), and not with the GGUF file. Post 1 names both. "
            "Run ProofBench once with the GGUF file if they are to stand together."
        )
    for label in release.book.extras:
        rate = release.rate(label, "proofbench_strict")
        if rate and rate.passed >= release.new.passed:
            found.append(f"{label} closes {rate} under the strict protocol, and v2 closes {release.new}. Post 1 does not say so.")
        if any(result.run["revision"] is None for name in COMPARED if (result := release.book.get(label, name))):
            found.append(f"The runs of {label} do not all name a revision (`eval_vllm.py --revision`), so nobody can repeat them exactly.")
    if "prove" in getattr(cli, "PLANNED_COMMANDS", {}):
        found.append("`svmini prove` is not connected to the command line yet, so the commands of post 4 do not work.")
    if release.proofs is None:
        found.append("There are no results on the proofs of @r4hu1k yet, so post 2 asks for them.")
    if release.inputs.mask_fix is None:
        found.append("There is no `--s1b-json`, so post 3 gives no score for the fixed mask.")
    if release.saved_as is None:
        found.append(
            "Neither the freeze manifest (`freeze_weights.py --merged-dir`) nor a `--gguf-report` for the frozen adapter has a merge report, "
            "so the card does not say how they were merged."
        )
    return [*found, "Quote the reply of @r4hu1k with post 1, and attach `demo_prove_cpu.mp4` and `hero_proofbench.png`."]


def thread(release: Release) -> str:
    parts = [f"# Thread, scenario {release.scenario}"]
    posts = {"hook": opening_post, "hash first, then proofs": freeze_post, "the bug of v1": bug_post, "run it": run_post}
    for number, (title, write) in enumerate(posts.items(), 1):
        text = "\n\n".join(paragraph for paragraph in write(release) if paragraph)
        parts += [f"## Post {number}: {title} ({len(text)} characters)", f"```text\n{text}\n```"]
    if release.book.extras:
        text = "\n\n".join(comparison_reply(release))
        parts += [f"## Reply, if someone asks for other models ({len(text)} characters)", f"```text\n{text}\n```"]
    parts += ["## Before posting", "\n".join(f"- {item}" for item in before_posting(release))]
    return "\n\n".join(parts) + "\n"


# ---- the model card


def table(head: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join("–" if cell is None else str(cell) for cell in line) + " |" for line in lines)


def run_name(result: Result, server: str = "llama-server") -> str:
    think = ", `<think>`" if result.run["thinking_mode"] != "none" else ""
    return f"`{result.run['model_label']}`, {'vLLM' if result.run['backend'] == 'vllm' else server}{think}"


def summary(release: Release) -> str:
    old, new = release.old, release.new
    if release.scenario == "A":
        line = (
            f"Under the exact 1+1 protocol of ProofBench it closes **{new.passed} of {new.total}** proof holes. "
            f"{BASELINE} closes {release.published.final.passed}, and {BENCH_LABELS[release.before]} closed {old.passed}."
        )
    else:
        line = (
            f"{BENCH_LABELS[release.before]} closed {old.passed} of {old.total} ProofBench holes under the exact 1+1 protocol. "
            f"v2 closes **{new.passed}**."
        )
        if release.scenario == "C" and release.curve:
            line += f" It closes {release.curve.passed} of the {release.curve.total} scored holes in the proofs of a Solana bonding curve."
    memory = f"needs {release.weights.ram_gb:.1f} GB of RAM and " if release.weights.ram_gb else ""
    return (
        f"A 4B model that writes proofs for [Rattle](https://github.com/anthropics/rattle) and its proof language AnTT. {line}\n\n"
        f"It is one {release.weights.size} file that {memory}runs on a CPU. No teacher model wrote its training data."
    )


def strict_section(release: Release) -> str:
    rows = [(BENCH_LABELS[role], result.attempt1, result.final, run_name(result)) for role, result in release.strict.items() if role != "v2"]
    if release.published:
        rows.append((BASELINE, release.published.attempt1, release.published.final, "published ProofBench study"))
    extras = {label: result for label in release.book.extras if (result := release.book.strict(label))}
    rows += [(label, result.attempt1, result.final, run_name(result, "model server")) for label, result in extras.items()]
    own = release.strict["v2"]
    rows.append((f"**{BENCH_LABELS['v2']}**", f"**{own.attempt1}**", f"**{own.final}**", run_name(own)))
    parts = [
        "### ProofBench, track 1: exact 1+1 strict protocol",
        "No checker call before attempt 1. A refused answer gets one repair, with the first 1,600 characters of the checker's output.",
        table(("Model", "Attempt 1", "After one repair", "Run"), rows),
    ]
    if release.published and release.published.missed_by_all:
        missed = release.published.missed_by_all
        solved = [task for task in missed if own.frontier.get(task, {}).get("final")]
        parts.append(
            f"Every model of the published study missed {listed(missed)} at first. Of these, v2 closed "
            f"{listed(release.hard_firsts) if release.hard_firsts else 'none'} on attempt 1 and {len(solved)} of {len(missed)} after the repair."
        )
    return "\n\n".join(parts)


def search_section(release: Release) -> str:
    search = release.search
    gpu_sweep = bool(search.peak_rss_mb and search.peak_rss_mb > CPU_SEARCH_MB)
    kind = "hole search" if gpu_sweep else "CPU search"
    system = f"{BENCH_LABELS['v2']} + `svmini prove`" if gpu_sweep else f"{BENCH_LABELS['v2']} + `svmini prove` (CPU)"
    return "\n\n".join([
        f"### ProofBench, track 2: {kind} with at most {search.max_checks} checks",
        "This is a separate protocol. The checker answers during the search, and the prompt shows the file above a hole with its earlier "
        "proofs in place. Do not compare it with track 1.",
        table(("System", "Closed", "Closed by splitting the goal", "Run"), [(
            system, search.solved, search.decomposed, f"`{search.model_label}`, llama-server")]),
    ])


def group_table(release: Release, benchmark: str, first: str, order: Sequence[str] = ()) -> str:
    groups = release.book.get("v2", benchmark).groups
    roles = [role for role in release.book.compared if release.book.get(role, benchmark)]
    names = sorted(groups, key=lambda name: (order.index(name) if name in order else len(order), name))
    waiting = any(groups[name][2] for name in names)
    rows = [(name, *(release.rate(role, benchmark, name) for role in roles), *((groups[name][2],) if waiting else ())) for name in names]
    return table((first, *(BENCH_LABELS.get(role, role) for role in roles), *(("Not scored",) if waiting else ())), rows)


def other_sections(release: Release) -> list[str]:
    book, parts = release.book, []
    names = {"rattlebench_1000": "RattleBench-1000, after 1+1", "rat_sdk": "fwmu/rat-sdk, after 1+1", "lean_50": "Lean 50, 4 samples each"}
    rows = [
        (title, *(release.rate(role, name) for role in book.compared)) for name, title in names.items()
        if any(release.rate(role, name) for role in book.compared)
    ]
    if rows:
        parts += ["### Other frozen benchmarks", table(("Benchmark", *(BENCH_LABELS.get(role, role) for role in book.compared)), rows)]
    if book.get("v2", "rat_sdk"):
        parts += ["### Solana program proofs by module (fwmu/rat-sdk)", group_table(release, "rat_sdk", "Module", MODULES)]
        if book.get("v2", "rat_sdk").unscored:
            parts.append("Holes that need a full Rattle build are not scored. They do not count as closed or as failed.")
    if book.get("v2", "rattlebench_1000"):
        parts += ["### RattleBench-1000 by domain", group_table(release, "rattlebench_1000", "Domain")]
    dev = [(title, rate) for titles in (STAGES, FORMATS) for role, title in titles.items()
           for mode in book.by_mode(role, "dev_150").values() if (rate := mode.final)
           for title in [f"{title}, `<think>`" if mode.run["thinking_mode"] != "none" else title]]
    if dev:
        parts += ["### dev_150 by training stage and file format", table(("Weights", "After 1+1"), dev)]
    if release.proofs:
        parts += [
            "### Proofs that were sent after the freeze",
            f"The weights were frozen at {release.frozen_at}. The proofs of r4hu1k arrived at {release.proofs.received_at}. "
            f"v2 closed {release.proofs.solved.passed} of {release.proofs.solved.total}.",
        ]
    return parts


def extras_section(release: Release) -> str:
    """What the scores of the extra baselines depended on, for each benchmark, as each is a run of its own."""
    rows = []
    for label in release.book.extras:
        for name in COMPARED:
            if not (result := release.book.get(label, name)):
                continue
            run = result.run
            weights = f"`{run['model']}` at " + (f"`{run['revision']}`" if run["revision"] else "no named revision")
            adapter = f", adapter `{run['lora_sha256']}`" if run["lora_sha256"] else ""
            think = "off" if run["thinking_mode"] == "none" else f"up to {run['think_budget']} tokens"
            rows.append((
                label, f"`{name}`", weights + adapter, "vLLM" if run["backend"] == "vllm" else "model server", f"`{run['prompt_style']}`", think,
                f"n={run['n']}, temperature {run['temperature']}, seed {run['seed']}, up to {run['answer_budget']} tokens", f"`{result.folder}`",
            ))
    return "\n\n".join([
        "### Provenance of the extra baselines",
        "These models were not trained here. `scripts/eval_vllm.py` ran them on the frozen files listed below, and `scripts/recompute_scores.py` "
        "counted their scores again from the saved records.",
        table(("Model", "Benchmark", "Weights", "Run with", "Prompt", "Thinking", "Sampling", "Folder"), rows),
    ])


def bug_section(release: Release) -> str:
    fix = release.inputs.mask_fix
    text = (
        "The chat template of the base model puts an empty `<think>` block only in front of the last answer. The training code of v1 counted it "
        "for every answer, so the labels of all earlier answers were shifted by its length. The start of each tool call was not trained, and "
        "the start of the next user message was. v2 renders a chat once, takes the labels from positions in that one string, and drops an "
        "example unless its labels decode back to exactly the answer."
    )
    parts = ["## What was wrong in v1", text]
    if fix:
        if fix.has_calls:
            parts += [
                table(("Training on the v1 data", "Tasks with valid tool calls", "Valid calls", "Strict plan pass"), [
                    ("v1, buggy mask", fix.valid_call_buggy, fix.valid_calls_buggy, fix.buggy),
                    ("Rerun, fixed mask", fix.valid_call_fixed, fix.valid_calls_fixed, fix.fixed),
                ]),
                "A call is valid if a tool of the task accepted it. A strict pass also needs enough valid calls, the right operations in the right "
                "order with exact parameters, and the right state at the end.",
            ]
        else:
            parts.append(table(("Training on the v1 data", "Tool tasks"), [("v1, buggy mask", fix.buggy), ("Rerun, fixed mask", fix.fixed)]))
        if rerun_trains_more():
            parts.append(
                f"The rerun also trains all {len(LORA_TARGET_MODULES)} projections, where v1 trained {len(V1_PROJECTIONS)}. So the difference is "
                "not due to the mask alone."
            )
    return "\n\n".join(parts)


def model_section(release: Release) -> str:
    rounds = sum(bool(release.book.by_mode(role, "dev_150")) for role in ("s3_r1", "s3_r2", "s3_r3"))
    loop = f" After that came {rounds} round{'s' * (rounds != 1)} of training on its own answers, of which the checker let through only correct ones." if rounds else ""
    merge = (
        f"- **Merge:** the adapter is merged in FP32, and the merged weights are saved as {release.saved_as}. BF16 is used for neither, because it "
        "would round small changes away."
    )
    return "\n".join([
        "## Model",
        "",
        f"- **Base:** [{BASE_MODEL_ID}](https://huggingface.co/{BASE_MODEL_ID}) at `{BASE_MODEL_REVISION}`: {NUM_LAYERS} layers, of which "
        f"{len(DELTANET_LAYERS)} use Gated DeltaNet and {len(FULL_ATTENTION_LAYERS)} use full attention.",
        f"- **LoRA:** r={LORA_R}, alpha={LORA_ALPHA}, dropout {LORA_DROPOUT}, on {len(LORA_TARGET_MODULES)} projections: "
        f"{', '.join(f'`{name}`' for name in LORA_TARGET_MODULES)}. With the DeltaNet mixers that makes {EXPECTED_LORA_PAIR_COUNT} adapter pairs "
        "on all layers. The vision and MTP parts are not trained.",
        f"- **Data:** masked holes from the open source libraries of Rattle at `{RATTLE_COMMIT}` (standalone holes checked by `antt`, "
        f"Rattle-build proofs taken from the pinned commit), and a small share of the "
        f"v1 data for Lean and tools.{loop} No row was written by a teacher model. Tasks of the benchmarks are excluded by "
        "`scripts/check_leakage.py`.",
        *([merge] if release.saved_as else []),
        "- **Quantization:** GGUF by llama.cpp, with an importance matrix (`imatrix`) from proof prompts.",
    ])


def frozen_section(release: Release) -> str:
    counts = json.loads((REPO_ROOT / "benchmarks" / "manifest.json").read_text(encoding="utf-8"))["counts"]
    sizes = {
        "proofbench_strict": counts["proofbench_strict"], "rattlebench_1000": counts["rattlebench_1000"]["tasks"], "rat_sdk": counts["rat_sdk_scored"],
        "lean_50": counts["lean_50"], "dev_150": counts["dev_150"]["checked_by_antt_alone"] + counts["dev_150"]["need_a_rattle_build"],
    }
    return "\n\n".join([
        "## Frozen files",
        f"Weights, frozen at {release.frozen_at}:",
        table(("File", "Bytes", "SHA-256"), [(f"`{item['name']}`", item["bytes"], f"`{item['sha256']}`") for item in release.inputs.manifest["files"]]),
        "Benchmarks, frozen before training:",
        table(("Benchmark", "Tasks", "What", "SHA-256"), [
            (f"`{name}`", sizes[name], note, f"`{release.hashes[name]}`") for name, note in BENCHMARK_NOTES.items()]),
    ])


def commands_section(release: Release) -> str:
    install, download, prove = install_commands(release)
    run = release.strict["v2"].run
    source = "--backend vllm --model MERGED_WEIGHTS" if run["backend"] == "vllm" else "--backend openai --api-base http://127.0.0.1:8080"
    names = ",".join(name for name in BENCHMARK_FILES if release.book.get("v2", name))
    style = "".join(
        f" --{key.replace('_', '-')} {run[key]}" for key, usual in (("thinking_mode", "none"), ("prompt_style", "v2_strict")) if run[key] != usual
    )
    search = (
        f"python3 scripts/eval_track2_search.py --api-base http://127.0.0.1:8080 --max-checks {release.search.max_checks} \\\n"
        f"    --model-label {release.search.model_label} --out-dir runs/track2\n" if release.search else ""
    )
    return f"""## Run it

You need [llama.cpp](https://github.com/ggml-org/llama.cpp) and the `antt` binary of [Rattle](https://github.com/anthropics/rattle) at `{RATTLE_COMMIT}`.
Building `antt` takes about 15 minutes and 9 GiB of memory, and is needed once.

```bash
(cd rattle/antt && cargo build --release -p antt -p antt-core)
export SVMINI_ANTT_BIN=$PWD/rattle/antt/target/release/antt SVMINI_RATTLE_DIR=$PWD/rattle

{install}
{download}
{prove}
```

`svmini prove` looks for `?` in the file, closes the holes from top to bottom, and checks the whole file with `antt check --no-cache`.

## Reproduce the scores

In a checkout of the code, with the pinned Rattle and ProofBench checkouts in `SVMINI_RATTLE_DIR` and `SVMINI_PROOFBENCH_DIR`:

```bash
python3 scripts/eval_vllm.py {source} --model-label {run['model_label']}{style} \\
    --benchmarks {names} --out-dir runs/eval/{release.strict['v2'].folder}
{search}python3 scripts/recompute_scores.py runs/eval --recheck-antt --json-out scores.json
sha256sum -c benchmarks/{FROZEN_LIST}
```

Every number of this card is read from these files by `scripts/build_release_card.py`."""


def strict_weights(release: Release) -> str | None:
    """What was measured under the strict protocol, if that was not the frozen file."""
    title, frozen, run = "**Weights behind the strict score.**", release.weights.name, release.strict["v2"].run
    if run["backend"] == "vllm":
        return f"{title} It was measured with vLLM, and not with the GGUF file. The GGUF file may score lower."
    used = Path(run["model"]).name
    if used == frozen:
        return None
    what = f"the unquantized FP16 weights (`{used}`)" if FP16_FILE.search(used) else f"`{used}`"
    text = f"{title} The strict scores of track 1 were measured on {what}, and not on the frozen file `{frozen}`, which may score differently."
    checks = [
        f"on dev_150 ({result.final})"
        for role in ("q4", "hybrid", "q5") for result in release.book.by_mode(role, "dev_150").values()
        if result.final and Path(result.run["model"]).name == frozen
    ]
    if release.search and release.search.model and Path(release.search.model).name == frozen:
        checks.append("in the search of track 2")
    return f"{text} The frozen file itself was checked {listed(checks)}." if checks else text


def search_hardware(release: Release) -> str | None:
    """Where the search ran, if its memory shows that this was not the CPU alone."""
    search = release.search
    if not search or not search.peak_rss_mb or search.peak_rss_mb <= CPU_SEARCH_MB:
        return None
    file = "the frozen GGUF file" if search.model and Path(search.model).name == release.weights.name else f"`{search.model_label}`"
    measured = (
        " The memory and the speed in `gguf_build_report.json` were measured on the CPU alone (`-ngl 0`)." if release.weights.ram_gb else ""
    )
    return (
        f"**Hardware of the search.** The sweep of track 2 over {search.solved.total} tasks ran {file} in `llama-server` with GPU offload, to save "
        f"time, and reached {search.peak_rss_mb * 1024**2 / 1e9:.1f} GB of memory. `svmini prove` on a single file needs no GPU, but takes longer without one.{measured}"
    )


def limitations(release: Release) -> str:
    book, published, items = release.book, release.published, []
    if published:
        others = f" The other models of that study close {listed([str(rate.passed) for rate in sorted(published.others)])}." if published.others else ""
        items += [
            f"**Batch against single tasks.** {BASELINE} got all {release.new.total} ProofBench tasks in one batch, with the masked files. "
            f"{MODEL} gets one task at a time, with the imports, definitions and signatures above the hole from the same masked files, in at most "
            f"{DEFAULT_MAX_LENGTH} tokens. The tasks, the checker and the single repair are the same, the prompts are not.",
            f"**One run.** The strict scores come from one greedy run, and the published baseline is one run as well. A gap of a few tasks does not rank two "
            f"models.{others}",
        ]
    else:
        items.append("**One run.** The strict scores come from one greedy run. A gap of a few tasks does not rank two models.")
    if book.extras:
        items.append(
            f"**Prompts of the extra baselines.** {listed(book.extras)} got the prompts of this harness, which were made for {MODEL}. Another prompt or "
            "a larger token budget may give a higher score."
        )
    if release.search:
        kind = "hole search" if (release.search.peak_rss_mb and release.search.peak_rss_mb > CPU_SEARCH_MB) else "CPU search"
        items.append(
            f"**Two protocols.** The score of the {kind} is no strict score. The search may ask the checker, and it sees the proofs above a hole, "
            "which track 1 hides."
        )
    items += [item for item in (search_hardware(release), strict_weights(release)) if item]
    sdk = book.get("v2", "rat_sdk")
    if sdk and sdk.unscored:
        items.append(
            f"**rat-sdk is scored in part.** {sdk.unscored} of its {sdk.unscored + (sdk.final.total if sdk.final else 0)} holes need a full Rattle "
            "build and have no verdict here."
        )
    items += [
        "**Files that `svmini prove` can check.** It runs `antt` alone. A file that imports modules which Rattle generates needs a Rattle build, "
        "so the search cannot close holes in it directly.",
        f"**Pinned versions.** The model learned the libraries of Rattle at `{RATTLE_COMMIT[:12]}`. Names that changed since then will be wrong more "
        "often.",
    ]
    if book.get("v2", "lean_50"):
        items.append(
            f"**Lean 50 is old.** These tasks (Lean {LEAN_VERSION}) are known since the v1 release. They show whether v2 lost something, and "
            "nothing about new tasks."
        )
    if release.inputs.mask_fix and rerun_trains_more():
        items.append("**The rerun of v1 changed two things.** It has the fixed mask and more trained projections.")
    items.append("**A verdict is only as good as the checker.** Rattle and AnTT are research software with known holes of their own.")
    return "\n".join(["## LIMITATIONS", "", *(f"- {item}" for item in items)])


def model_card(release: Release, figures: Sequence[str] = ()) -> str:
    front = "\n".join([
        "---", "license: apache-2.0", f"base_model: {BASE_MODEL_ID}", "pipeline_tag: text-generation", "language:", "- en", "tags:",
        *(f"- {tag}" for tag in ("rattle", "antt", "theorem-proving", "formal-verification", "lean4", "solana", "gguf")), "---",
    ])
    return "\n\n".join([
        front,
        f"# {MODEL} v2",
        summary(release),
        *(f"![{name}]({name}.png)" for name in figures),
        "## Results",
        strict_section(release),
        *([search_section(release)] if release.search else []),
        *other_sections(release),
        *([extras_section(release)] if release.book.extras else []),
        model_section(release),
        bug_section(release),
        frozen_section(release),
        commands_section(release),
        limitations(release),
        "## License\n\nApache-2.0, like the code, the base model and the sources of the training data. The notices are in `benchmarks/NOTICE`.",
    ]) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_input_arguments(parser)
    parser.add_argument("--r4hu1k-json", type=Path, help="results on the proofs that were sent after the freeze")
    parser.add_argument("--repo-url", default="<repo-url>", help="https address of the code")
    parser.add_argument("--hf-repo", default="<hf-repo>", help="name of the weights on Hugging Face, such as someone/name")
    parser.add_argument("--dataset-url", default="<dataset-url>")
    args = parser.parse_args(argv)
    try:
        inputs = load_inputs(args)
        proofs = read_proofs(args.r4hu1k_json, inputs.manifest["frozen_at"]) if args.r4hu1k_json and inputs.manifest else None
        release = Release(inputs, proofs, Links(args.repo_url, args.hf_repo, args.dataset_url))
        figures = [name for name in FIGURES if (args.out_dir / f"{name}.png").is_file()]
        texts = {CARD: model_card(release, figures), THREAD: thread(release)}
        require_public(texts)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        for name, text in texts.items():
            (args.out_dir / name).write_text(text, encoding="utf-8")
    except (OSError, ValueError, KeyError) as error:
        print(f"build_release_card: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    print(f"scenario {release.scenario}")
    for name in texts:
        print(args.out_dir / name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
