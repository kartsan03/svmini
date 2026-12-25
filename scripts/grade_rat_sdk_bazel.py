"""Grade the 12 rat-sdk tasks that need a Rattle build, and join them with the 15 that AnTT graded alone: 27 in all.

eval_vllm.py saves an answer to every rat-sdk task, but `antt` cannot check those 12, so their verdict is `requires_rattle_build`.
This script needs no GPU and no model. It needs Bazel, the pinned rat-sdk checkout and a built Rattle, which rat-sdk's own
`.github/workflows/check.yml` shows how to get. Unpack it into `.rattle` in the checkout, or name its folder with `--rattle-prebuilt`:

    python3 scripts/grade_rat_sdk_bazel.py --predictions runs/eval/v2/rat_sdk_predictions.jsonl --rat-sdk-dir rat-sdk \
        --bazel-args="--disk_cache=$HOME/bazel-disk"
    python3 scripts/grade_rat_sdk_bazel.py --predictions runs/eval/v2/rat_sdk_predictions.jsonl --rat-sdk-dir rat-sdk --dry-run

`--dry-run` does everything but the builds: it checks the answers, puts each into its file and back, and prints the commands.

How an answer is graded:

    - it must keep the rule for terms: no hole, no axiom, no `first_of` around an ordinary term. The file must declare what it
      declared before. Whatever fails here is refused without a build
    - it goes into a copy of `proofs/`, alone, and `bazel build //<module>` runs. The checkout itself is never written, and the
      file in the copy is put back in any case
    - it is accepted if the build exits with 0 and names neither an axiom nor an open goal

Before the first answer the untouched proofs must build, and a proof that is wrong on purpose must be refused. If not, there is no
score at all, since the verdicts would be about the machine or the flags.

These tasks have one answer each, or n samples, and no repair turn, so a proof that a second attempt would have fixed counts as
failed. The 15 other verdicts are taken from the predictions file, after the checks of recompute_scores.py. That file is not
changed. The folder gets `rat_sdk_bazel_verdicts.jsonl`, `rat_sdk_full_summary.json` and the logs of the builds, which hold paths
of this machine and are not for publishing. Exit code 0 means written, 2 means refused.
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for entry in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from eval_vllm import path_from
from make_charts import public_problems
from recompute_scores import problems_of

from svmini.antt_checker import HoleTask, Status, mentions_axioms, statement_is_unchanged, valid_block_term, valid_proofbench_term
from svmini.benchmarks import filled_source, task_source
from svmini.eval_engine import (
    CHECKER_FAULTS, FrozenBenchmark, has_misused_first_of, load_frozen, outcome, read_jsonl, run_of, samples_of, summarize, write_atomically,
)
from svmini.extractor import MAX_FEEDBACK_CHARS
from svmini.proofbench import FreezeError, sha256

Json = dict[str, Any]

VERDICT_SCHEMA, SUMMARY_SCHEMA = "svmini.rat_sdk_bazel_verdict.v1", "svmini.rat_sdk_full.v1"
VERDICTS_FILE, SUMMARY_FILE, LOGS = "rat_sdk_bazel_verdicts.jsonl", "rat_sdk_full_summary.json", "rat_sdk_bazel_logs"
TARGETS = ("//curve", "//checks", "//extensions", "//walk", "//escrow", "//rules")  # curve is the one to look at first
BAZEL_FLAGS = ("--color=no", "--curses=no", "--show_progress_rate_limit=30", "--symlink_prefix=/")
WRONG_ON_PURPOSE = "a_name_that_no_library_declares"
GRACE_S = 30.0

# Rattle's own words, beside those of `antt check`. The crates of rat-sdk allow no axiom, so a build should fail by itself.
_AXIOM = re.compile(r"\brests on the axiom\b")
_OPEN = re.compile(r"\bhas goals that\b|\b[1-9]\d* with holes\b|^\S+: goal \S+ in `", re.M)


class NoScore(Exception):
    """The verdicts would not be about the answers."""


# ---- before a build


def refusal_without_build(row: Mapping, checkout: Path, term: str) -> tuple[Status, str] | None:
    """What is wrong with an answer that needs no build to be refused."""
    valid = valid_proofbench_term if row["term_rule"] == "proofbench" else valid_block_term
    if not valid(term):
        return Status.INVALID_TERM, "the answer breaks the rule for terms: empty, too long, a hole, an axiom, a comment or an open bracket"
    if has_misused_first_of(term):
        return Status.INVALID_TERM, "first_of around an ordinary term: it takes tactic calls only"
    text, hole = task_source(row, checkout), row["hole"]
    if not statement_is_unchanged(HoleTask(row["id"], text[: hole["start"]], text[hole["end"] :]), term):
        return Status.ALTERED_STATEMENT, "the answer changes what the file declares"
    return None


def require_pinned(checkout: Path, commit: str) -> None:
    """The proofs also rest on the programs and the build files, whose hashes no task holds."""

    def git(*args: str) -> str:
        done = subprocess.run(["git", "-C", str(checkout), *args], capture_output=True, text=True)
        if done.returncode:
            raise ValueError(f"git {args[0]} in the rat-sdk checkout: {done.stderr.strip()}")
        return done.stdout.strip()

    if (head := git("rev-parse", "HEAD")) != commit:
        raise ValueError(f"the rat-sdk checkout is at {head}, not at {commit}")
    # `programs` is filled by the first step of the workflow, and no module of the proofs builds on it.
    if changed := git("status", "--porcelain", "--", "proofs", ":!proofs/programs", ":!proofs/MODULE.bazel.lock"):
        raise ValueError(f"the rat-sdk checkout is changed:\n{changed}")


@contextmanager
def workspace(checkout: Path, prebuilt: Path) -> Iterator[Path]:
    """A copy of `proofs/`, with the built Rattle where its MODULE.bazel looks for it."""
    with tempfile.TemporaryDirectory(prefix="rat_sdk_") as name:
        root = Path(name).resolve()
        shutil.copytree(checkout / "proofs", root / "proofs", symlinks=True, ignore=shutil.ignore_patterns("bazel-*"))
        (root / ".rattle").symlink_to(prebuilt.resolve(), target_is_directory=True)
        yield root


@contextmanager
def answer_in_place(root: Path, row: Mapping, term: str) -> Iterator[str]:
    """The task's file with the answer in it, for as long as the block runs."""
    path = root / row["path"]
    before = path.read_bytes()
    filled = filled_source(row, root, term)  # refuses a file that is not the frozen one, so also one that was not put back
    try:
        path.write_text(filled, encoding="utf-8", newline="")
        yield filled
    finally:
        path.write_bytes(before)


# ---- a build


class Bazel:
    def __init__(self, binary: str, flags: Sequence[str], root: Path, logs: Path) -> None:
        self.binary, self.flags, self.root, self.logs = binary, (*BAZEL_FLAGS, *flags), root, logs

    def command(self, *targets: str) -> list[str]:
        return [self.binary, "build", *self.flags, *targets]

    def run(self, command: Sequence[str], log: str, timeout: float) -> tuple[int | None, str]:
        """Exit code and output. The code is None if the time ran out."""
        self.logs.mkdir(parents=True, exist_ok=True)
        path = self.logs / f"{log}.log"
        with open(path, "wb") as output:  # a pipe would stay open as long as anything that Bazel started
            process = subprocess.Popen(
                command, cwd=self.root / "proofs", stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT)
            try:
                code = process.wait(timeout)
            except subprocess.TimeoutExpired:
                code = None
            finally:
                _stop(process)
        return code, path.read_text(encoding="utf-8", errors="replace")

    def build(self, log: str, timeout: float, *targets: str) -> tuple[Status, int | None, str]:
        code, output = self.run(self.command(*targets), log, timeout)
        return status_of(code, output), code, output


def _stop(process: subprocess.Popen) -> None:
    """End a client that still runs. The third interrupt makes it end its server too, which would otherwise go on with the build."""
    for _ in range(3):
        if process.poll() is not None:
            return
        process.send_signal(signal.SIGINT)
        try:
            process.wait(GRACE_S)
        except subprocess.TimeoutExpired:
            pass
    if process.poll() is None:
        process.kill()
        process.wait()


def status_of(code: int | None, output: str) -> Status:
    if code is None:
        return Status.TIMEOUT
    if code:
        return {1: Status.REFUSED, 2: Status.BAD_CALL}.get(code, Status.CRASHED)
    if mentions_axioms(output) or _AXIOM.search(output):
        return Status.WITH_AXIOMS
    return Status.WITH_HOLES if _OPEN.search(output) else Status.ACCEPTED


def feedback_of(output: str, root: Path) -> str:
    """The output from its first error on, without paths of this machine."""
    found = re.search(r"^error\b", output, re.M) or re.search(r"^ERROR\b", output, re.M)
    text = output[found.start() if found else 0 :].replace(f"{root}/", "").strip()[:MAX_FEEDBACK_CHARS]
    return "only the log has the output, since it names something private" if public_problems("feedback", text) else text


# ---- all answers


def answers_of(frozen: FrozenBenchmark, records: Sequence[Mapping]) -> list[tuple[Mapping, int, str]]:
    """Task, number of the sample and term of each answer that needs a build, by target."""
    by_id = {record["id"]: record for record in records}
    rows = [row for row in frozen.rows if frozen.scoring(row) == "rattle_build"]
    rows.sort(key=lambda row: TARGETS.index(row["check"]["package"]))
    return [(row, number, sample["term"]) for row in rows for number, sample in enumerate(samples_of(by_id[row["id"]]))]


def verdict(row: Mapping, number: int, term: str, status: Status, feedback: str = "", code: int | None = None, elapsed: float = 0.0) -> Json:
    return {
        "schema": VERDICT_SCHEMA, "id": row["id"], "group": row["module"], "target": row["check"]["package"], "path": row["path"],
        "sample": number, "term": term, "status": status.value, "passed": status is Status.ACCEPTED, "exit_code": code,
        "feedback": feedback, "elapsed_s": round(elapsed, 1),
    }


def grade(answers: Sequence[tuple[Mapping, int, str]], bazel: Bazel, timeout: float, baseline_timeout: float) -> list[Json]:
    """The verdict on every answer, each built alone among the proofs of the checkout."""
    root = bazel.root
    refused = [refusal_without_build(row, root, term) for row, _, term in answers]
    to_build = [row for (row, _, _), problem in zip(answers, refused) if problem is None]
    if to_build:
        targets = list(dict.fromkeys(row["check"]["package"] for row in to_build))
        print(f"the untouched proofs of {' '.join(targets)}", flush=True)
        status, _, output = bazel.build("untouched", baseline_timeout, *targets)
        if status is not Status.ACCEPTED:
            raise NoScore(f"the untouched proofs do not build ({status.value}):\n{feedback_of(output, root)}")
        with answer_in_place(root, to_build[0], WRONG_ON_PURPOSE):
            status, _, output = bazel.build("wrong_on_purpose", timeout, targets[0])
        if status is not Status.REFUSED:
            raise NoScore(f"a wrong proof must be refused, but the build says {status.value}: do the flags leave the proofs out?")

    verdicts: list[Json] = []
    built: dict[tuple[str, str], tuple[Status, str, int | None, float]] = {}
    for (row, number, term), problem in zip(answers, refused):
        if problem is not None:
            verdicts.append(verdict(row, number, term, *problem))
        else:
            if (row["id"], term) not in built:
                started = time.monotonic()
                with answer_in_place(root, row, term):
                    status, code, output = bazel.build(f"{row['id'].replace('/', '_')}_{number}", timeout, row["check"]["package"])
                feedback = "" if status is Status.ACCEPTED else feedback_of(output, root)
                built[row["id"], term] = status, feedback, code, time.monotonic() - started
            verdicts.append(verdict(row, number, term, *built[row["id"], term]))
        print(f"{verdicts[-1]['status']:>18}  {row['id']}", flush=True)
    return verdicts


def dry_run(answers: Sequence[tuple[Mapping, int, str]], bazel: Bazel) -> None:
    """Everything but the builds."""
    counts: Counter[str] = Counter()
    for row, _, term in answers:
        problem = refusal_without_build(row, bazel.root, term)
        counts["refused without a build" if problem else "to build"] += 1
        if problem:
            print(f"{row['id']}: {problem[0].value}: {problem[1]}")
            continue
        with answer_in_place(bazel.root, row, term) as filled:
            if (bazel.root / row["path"]).read_text(encoding="utf-8") != filled:
                raise NoScore(f"{row['id']}: the answer did not reach {row['path']}")
        task_source(row, bazel.root)  # the file is the frozen one again
        print(f"{row['id']}: {row['path']} patched and put back\n    cd proofs && {shlex.join(bazel.command(row['check']['package']))}")
    print(f"dry run, nothing graded: {', '.join(f'{count} {what}' for what, count in counts.items())}")


# ---- the whole score


def merge(frozen: FrozenBenchmark, records: Sequence[Mapping], verdicts: Sequence[Mapping]) -> Json:
    """The scores of all tasks, in the form of eval_vllm.py, with `curve` first."""
    found: dict[str, list[Mapping]] = {}
    for item in verdicts:
        found.setdefault(item["id"], []).append(item)
    by_id = {record["id"]: record for record in records}
    merged = []
    for row in sorted(frozen.rows, key=lambda row: TARGETS.index(f"//{row['module']}")):
        record = by_id[row["id"]]
        if frozen.scoring(row) == "rattle_build":
            samples = [
                {**sample, "status": item["status"], "feedback": item["feedback"]}
                for sample, item in zip(samples_of(record), found[row["id"]], strict=True)
            ]
            record = {**record, **{f"attempt1_{key}": value for key, value in samples[0].items()}}
            if record.get("samples"):
                record["samples"] = samples
        merged.append(record)
    scores = summarize(frozen.name, merged)
    if scores["unscored"]:
        raise NoScore(f"{scores['unscored']} tasks still have no verdict")
    tools = {row["id"]: row["check"]["tool"] for row in frozen.rows}
    by_tool = {
        tool: {key: summarize(frozen.name, [record for record in merged if tools[record["id"]] == tool])[key] for key in ("attempt1", "final")}
        for tool in ("antt", "rattle_build")
    }
    tasks = []
    for record in merged:
        first, final = outcome(record)
        tasks.append({"id": record["id"], "tool": tools[record["id"]], "attempt1": first, "final": final})
    means = f"pass@{records[0]['n']}" if records[0]["n"] > 1 else "attempt 1, since these tasks get no repair turn"
    return {
        "schema": SUMMARY_SCHEMA, "curve": scores["curve"], "attempt1": scores["attempt1"], "final": scores["final"],
        "final_means": {"antt": scores["final_means"], "rattle_build": means}, "by_tool": by_tool, "scores": scores, "tasks": tasks,
    }


def shown(rate: Mapping) -> str:
    return f"{rate['passed']}/{rate['total']}"


def parse_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, required=True, help="rat_sdk_predictions.jsonl of eval_vllm.py")
    parser.add_argument("--rat-sdk-dir", type=Path, default=path_from("SVMINI_RAT_SDK_DIR"),
                        help="pinned rat-sdk checkout (default: $SVMINI_RAT_SDK_DIR)")
    parser.add_argument("--rattle-prebuilt", type=Path, help="folder with the built Rattle (default: .rattle in the checkout)")
    parser.add_argument("--out-dir", type=Path, help="default: the folder of the predictions")
    parser.add_argument("--bazel-bin", default="bazel", help="Bazel or Bazelisk; the checkout pins the version")
    parser.add_argument("--bazel-args", default="", help="more flags for `bazel build`, as one string after `=`")
    parser.add_argument("--timeout", type=float, default=1800.0, help="seconds for the build of one answer")
    parser.add_argument("--baseline-timeout", type=float, default=10800.0, help="seconds for the first build, which fills the cache")
    parser.add_argument("--dry-run", action="store_true", help="check and patch the answers and print the commands, without Bazel")
    args = parser.parse_args(argv)
    if args.rat_sdk_dir is None:
        parser.error("--rat-sdk-dir or $SVMINI_RAT_SDK_DIR is needed")
    args.rattle_prebuilt = args.rattle_prebuilt or args.rat_sdk_dir / ".rattle"
    args.out_dir = args.out_dir or args.predictions.parent
    return args


def run(args: argparse.Namespace) -> Json | None:
    frozen, records = load_frozen("rat_sdk"), read_jsonl(args.predictions)
    problems = problems_of(frozen, records) if records else ["the file is empty"]
    if problems:
        raise ValueError(f"{args.predictions.name}: " + "; ".join(problems))
    commit = frozen.rows[0]["commit"]
    require_pinned(args.rat_sdk_dir, commit)
    binary = shutil.which(args.bazel_bin)
    if not args.dry_run:
        if binary is None:
            raise ValueError(f"there is no {args.bazel_bin}: install Bazel or Bazelisk, or name it with --bazel-bin")
        if not (args.rattle_prebuilt / "rattle" / "rattle").is_dir():
            raise ValueError("there is no built Rattle: unpack one into .rattle of the checkout, or name its folder with --rattle-prebuilt")
    answers = answers_of(frozen, records)
    with workspace(args.rat_sdk_dir, args.rattle_prebuilt) as root:
        flags = shlex.split(args.bazel_args)
        bazel = Bazel(os.path.abspath(binary) if binary else args.bazel_bin, flags, root, args.out_dir / LOGS)
        if args.dry_run:
            dry_run(answers, bazel)
            return None
        version = bazel.run([bazel.binary, "--version"], "version", args.timeout)[1].strip()
        try:
            verdicts = grade(answers, bazel, args.timeout, args.baseline_timeout)
        finally:  # the copy goes away, so its server and its outputs are of no use
            bazel.run([bazel.binary, "clean", "--expunge"], "clean", args.timeout)
    summary = merge(frozen, records, verdicts) | {
        "run": run_of(records[0]),
        "build": {"rat_sdk_commit": commit, "bazel": version, "timeout_s": args.timeout, "predictions_sha256": sha256(args.predictions.read_bytes())},
    }
    write_atomically(args.out_dir / VERDICTS_FILE, "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in verdicts))
    write_atomically(args.out_dir / SUMMARY_FILE, json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    faults = Counter(item["status"] for item in verdicts if item["status"] in CHECKER_FAULTS)
    if faults:
        print(f"WARNING: verdicts that may be the machine's fault: {json.dumps(faults)}", file=sys.stderr)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_arguments(argv)
    try:
        summary = run(args)
    except (OSError, ValueError, KeyError, FreezeError, NoScore) as error:
        print(f"grade_rat_sdk_bazel: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    if summary:
        parts = {"curve": summary["curve"], "rat-sdk": summary, **{f"by {tool}": pair for tool, pair in summary["by_tool"].items()}}
        for name, pair in parts.items():
            print(f"{name}: attempt 1 {shown(pair['attempt1'])}, final {shown(pair['final'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
