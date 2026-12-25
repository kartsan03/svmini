"""Recompute every score from the saved raw answers, and say so if anything does not add up.

    python3 scripts/recompute_scores.py runs/eval                     # each folder in it that holds predictions
    python3 scripts/recompute_scores.py runs/eval/base runs/eval/v2   # or these folders
    python3 scripts/recompute_scores.py runs/eval --recheck-antt      # and ask AnTT again about every accepted proof
    python3 scripts/recompute_scores.py runs/eval --verify-lean       # first grade the Lean answers that were saved without Lean

Only `<name>_predictions.jsonl` counts. The tasks, their groups and what can be graded come from the frozen files, whose hashes
must be those of `FROZEN_BENCHMARKS.sha256` and of the records. Each term is cut out of its raw answer again, each verdict
flag is derived again, and an existing `<name>_summary.json` must say the same. That of the strict track must also say that the
checker did not start before attempt 1 was complete. Prints JSON, then Markdown tables. Exit code 0 means that everything
agrees, 1 that something does not (`PROBLEM` lines on stderr), 2 that nothing could be computed.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
for entry in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from eval_vllm import add_source_arguments

from svmini.antt_checker import AnttChecker, HoleTask, ProofBenchTrack
from svmini.benchmarks import hole_task
from svmini.eval_engine import (
    ACCEPTED, BENCHMARK_DIR, BENCHMARK_FILES, NEEDS_BUILD, UNSCORED, UNVERIFIED, FrozenBenchmark, LeanVerifier, accepted_answers,
    candidate_of, load_frozen, outcome, predictions_path, read_jsonl, run_of, samples_of, summarize, summary_path,
    verify_saved_lean,
)
from svmini.extractor import MAX_FEEDBACK_CHARS
from svmini.proofbench import load_proofbench


def problems_of(frozen: FrozenBenchmark, records: Sequence[Mapping]) -> list[str]:
    """What is wrong with the records, apart from the verdicts themselves."""
    rows = {row["id"]: row for row in frozen.rows}
    ids = [record["id"] for record in records]
    found = []
    if len(set(ids)) != len(ids):
        found.append("a task is answered twice")
    if set(ids) != set(rows):
        found.append(f"{len(set(rows) - set(ids))} tasks are missing and {len(set(ids) - set(rows))} are unknown")
    if any(record["benchmark_sha256"] != frozen.sha256 for record in records):
        found.append("benchmark_sha256 is not that of the frozen file")
    if any((record["schema"], run_of(record)) != (records[0]["schema"], run_of(records[0])) for record in records):
        found.append("the records come from different runs")
    for record in records:
        row = rows.get(record["id"])
        if row is not None:
            found += [f"{record['id']}: {problem}" for problem in _record_problems(frozen, row, record)]
    return found


def _record_problems(frozen: FrozenBenchmark, row: Mapping, record: Mapping) -> list[str]:
    first = samples_of(record)
    second = {key.removeprefix("attempt2_"): value for key, value in record.items() if key.startswith("attempt2_")}
    retried = second["status"] is not None
    answers = [*first, second] if retried else first
    candidates = [candidate_of(frozen, row, answer["raw"]) for answer in answers]
    unscored = {"antt": set(), "rattle_build": {NEEDS_BUILD}, "lean": {UNVERIFIED}}[frozen.scoring(row)]
    states = {answer["status"] in UNSCORED for answer in answers}
    flags = [candidate.had_misused_first_of for candidate in candidates]
    tests = {
        "group is not the frozen one": record["group"] == frozen.group(row),
        "another number of answers than n": len(first) == record["n"],
        "attempt1 is not the first sample": all(record[f"attempt1_{key}"] == value for key, value in first[0].items()),
        "a term is not what the raw answer holds": [answer["term"] for answer in answers] == [c.term for c in candidates],
        "a first_of flag is wrong": [answer["had_misused_first_of"] for answer in answers] == flags
        and record["had_misused_first_of"] == any(flags),
        "a verdict that this task cannot have": all(answer["status"] in unscored for answer in answers if answer["status"] in UNSCORED)
        and len(states) == 1 and (frozen.scoring(row) != "rattle_build" or states == {True}),
        "passed_attempt1 or passed_final is wrong": (record["passed_attempt1"], record["passed_final"]) == outcome(record),
        "a second answer without need or without a repair turn": not retried
        or record["repair_turns"] == 1 and first[0]["status"] not in (ACCEPTED, *UNSCORED),
        "a refused answer was not retried": retried or not record["repair_turns"] or first[0]["status"] in (ACCEPTED, *UNSCORED),
        "feedback is too long": all(len(answer["feedback"]) <= MAX_FEEDBACK_CHARS for answer in answers),
    }
    return [problem for problem, passed in tests.items() if not passed]


def protocol_problems(protocol: Mapping) -> list[str]:
    """Whether the summary of a strict run says that it kept to the strict protocol. The records alone cannot tell."""
    found = []
    if protocol.get("track") != ProofBenchTrack.STRICT_1PLUS1.value:
        found.append(f"the track is {protocol.get('track')!r}, not {ProofBenchTrack.STRICT_1PLUS1.value!r}")
    early = (protocol.get("checker_runs") or {}).get("before_attempt_1")
    if early != 0:
        found.append(f"the checker must not start before attempt 1 is complete: before_attempt_1 is {early!r}, not 0")
    return found


def recompute(folder: Path, frozen: FrozenBenchmark) -> tuple[dict, list[str], list[dict]]:
    """Run, scores, problems and records of one benchmark in one folder."""
    records = read_jsonl(predictions_path(folder, frozen.name))
    if not records:
        return {}, ["the file is empty"], []
    problems = problems_of(frozen, records)
    order = {row["id"]: place for place, row in enumerate(frozen.rows)}
    records.sort(key=lambda record: order.get(record["id"], len(order)))
    run = run_of(records[0])
    scores = summarize(frozen.name, records)
    if summary_path(folder, frozen.name).is_file():
        summary = json.loads(summary_path(folder, frozen.name).read_text(encoding="utf-8"))
        if summary["run"] != run:
            problems.append("the summary file describes another run")
        if summary["scores"] != scores:
            changed = sorted(key for key in summary["scores"].keys() | scores.keys() if summary["scores"].get(key) != scores.get(key))
            problems.append(f"the summary file says something else: {', '.join(changed)}")
        if frozen.name == "proofbench_strict":
            problems += protocol_problems(summary.get("protocol") or {})
    return {"run": run, "scores": scores}, problems, records


def recheck(records: Sequence[Mapping], task_of: Callable[[str], HoleTask], checker: AnttChecker, workers: int) -> tuple[int, list[str]]:
    """Ask the checker again about every accepted proof. Returns how many there are, and those that it refuses now."""
    answers = list(accepted_answers(records))
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(lambda answer: checker.grade_term(task_of(answer[0]), answer[1]), answers))
    refused = [
        f"{task}: recorded as accepted, AnTT now says {result.status.value}" for (task, _), result in zip(answers, results)
        if not result.accepted
    ]
    return len(answers), refused


def tasks_for(args: argparse.Namespace, frozen: FrozenBenchmark) -> Callable[[str], HoleTask]:
    if args.rattle_dir is None or args.antt_bin is None:
        raise ValueError("--recheck-antt needs --rattle-dir and --antt-bin")
    if frozen.name == "proofbench_strict":
        if args.proofbench_dir is None:
            raise ValueError("--recheck-antt of proofbench_strict needs --proofbench-dir")
        bench = load_proofbench(args.rattle_dir, args.proofbench_dir)
        return lambda key: HoleTask.from_proofbench(bench.tasks[key])
    rows = {row["id"]: row for row in frozen.rows}
    # A rat-sdk task that AnTT can check alone carries its own source, so its checkout is not needed.
    return lambda key: hole_task(rows[key], args.rat_sdk_dir if frozen.name == "rat_sdk" else args.rattle_dir)


# ---- tables


def shown(rate: Mapping | None) -> str:
    return "–" if not rate or not rate["total"] else f"{rate['passed']}/{rate['total']} ({rate['pct']}%)"


def lines_of(name: str, scores: Mapping) -> dict[str, str]:
    """Label -> cell, in the order of the table."""
    labels = ("pass@1", "pass@4") if name == "lean_50" else ("attempt 1", "final")
    rows = {labels[0]: shown(scores["attempt1"]), labels[1]: shown(scores["final"])}
    if name != "lean_50":
        rows["final means"] = scores["final_means"]
    if "sample_accept_rate" in scores:
        rows["single samples"] = shown(scores["sample_accept_rate"])
    if "frontier_hard" in scores:
        hard = scores["frontier_hard"]
        rows["frontier-hard 4, attempt 1"], rows["frontier-hard 4, final"] = shown(hard["attempt1"]), shown(hard["final"])
        rows |= {f"– {key}": "attempt 1" if t["attempt1"] else "final" if t["final"] else "no" for key, t in hard["tasks"].items()}
    for group, pair in scores["by_group"].items():
        label = f"**{group}**" if name == "rat_sdk" and group == "curve" else group
        rows[label] = f"{shown(pair['attempt1'])} → {shown(pair['final'])}" + (f", {pair['unscored']} unscored" if pair["unscored"] else "")
    if scores["unscored"]:
        rows["saved without a verdict"] = str(scores["unscored"])
    if name != "lean_50":
        rows["misused first_of"] = shown(scores["misused_first_of"])
    return rows


def markdown(runs: Sequence[Mapping]) -> str:
    parts = []
    for name in BENCHMARK_FILES:
        columns = [(run["title"], lines_of(name, run["benchmarks"][name]["scores"])) for run in runs if name in run["benchmarks"]]
        if not columns:
            continue
        labels = dict.fromkeys(label for _, rows in columns for label in rows)
        parts.append(
            f"### {name}\n\n| | {' | '.join(title for title, _ in columns)} |\n|---|{'---:|' * len(columns)}\n"
            + "".join(f"| {label} | {' | '.join(rows.get(label, '–') for _, rows in columns)} |\n" for label in labels)
        )
    return "\n".join(parts)


def title_of(run: Mapping) -> str:
    thinking = f"think {run['think_budget']}" if run["thinking_mode"] == "think" else "no think"
    return f"{run['model_label']} ({run['prompt_style']}, {thinking})"


def model_folders(paths: Sequence[Path]) -> list[Path]:
    """The given folders that hold predictions, and for the others those folders right below them that do."""
    found = []
    for path in paths:
        inside = [path] if any(path.glob("*_predictions.jsonl")) else sorted({file.parent for file in path.glob("*/*_predictions.jsonl")})
        if not inside:
            raise FileNotFoundError(f"no *_predictions.jsonl in {path} or right below it")
        found += inside
    return list(dict.fromkeys(found))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="+", type=Path, help="folders of single models, or one that holds such folders")
    parser.add_argument("--recheck-antt", action="store_true", help="run AnTT again on every accepted proof")
    parser.add_argument("--verify-lean", action="store_true", help="grade Lean answers that are still `unverified`, in place")
    parser.add_argument("--workers", type=int, default=2, help="checks at a time")
    parser.add_argument("--benchmark-dir", type=Path, default=BENCHMARK_DIR, help="folder of the frozen files")
    parser.add_argument("--json-out", type=Path, default=None, help="also write the JSON here")
    parser.add_argument("--markdown-out", type=Path, default=None, help="also write the tables here")
    add_source_arguments(parser)
    args = parser.parse_args(argv)

    runs, problems = [], []
    try:
        for folder in model_folders(args.folders):
            entry: dict = {"folder": folder.name, "title": "", "benchmarks": {}}
            for name in BENCHMARK_FILES:
                if not predictions_path(folder, name).is_file():
                    continue
                frozen = load_frozen(name, args.benchmark_dir)
                if name == "lean_50" and args.verify_lean:
                    lake = args.lake_bin or shutil.which("lake")
                    if lake is None:
                        raise ValueError("--verify-lean needs --lake-bin")
                    verify_saved_lean(folder, frozen, LeanVerifier(lake), args.workers)
                result, wrong, records = recompute(folder, frozen)
                if args.recheck_antt and records and name != "lean_50":
                    checker = AnttChecker(args.antt_bin, args.rattle_dir)
                    asked, refused = recheck(records, tasks_for(args, frozen), checker, args.workers)
                    result["recheck"] = {"accepted_answers": asked, "false_positives": len(refused)}
                    wrong += refused
                problems += [f"{folder.name}/{name}: {problem}" for problem in wrong]
                if result:
                    entry["benchmarks"][name] = result
                    entry["title"] = entry["title"] or title_of(result["run"])
            runs.append(entry)
    except (OSError, ValueError, KeyError) as error:
        print(f"recompute_scores: {type(error).__name__}: {error}", file=sys.stderr)
        return 2

    text = json.dumps({"runs": runs, "problems": problems}, indent=2, ensure_ascii=False)
    tables = markdown(runs)
    for path, content in ((args.json_out, text + "\n"), (args.markdown_out, tables)):
        if path is not None:
            path.write_text(content, encoding="utf-8")
    print(f"{text}\n\n{tables}")
    for problem in problems:
        print(f"PROBLEM {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
