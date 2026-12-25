"""ProofBench, track 2: proof search on the CPU with at most 64 runs of the checker per task.

Against a running `llama-server` with a GGUF file:

    python3 scripts/eval_track2_search.py --api-base http://127.0.0.1:8080 --model-label v2_q4 --out-dir runs/track2/v2_q4

With vLLM in this process:

    python3 scripts/eval_track2_search.py --backend vllm --model Qwen/Qwen3.5-4B --lora-adapter ADAPTER \
        --model-label v2_bf16 --out-dir runs/track2/v2_bf16

Here the checker may be asked while searching, and the prompt shows the file above a task with its earlier proofs in place.
On the strict track neither is allowed. The two scores must never stand in one table, so every record and every summary says
`"track": "proofbench_track2_cpu_search"` and `"strict_track_comparable": false`.

The folder gets one record and one trace per task, each written as soon as the task is done, and a summary. After a crash run
the same command with `--resume`. At the end all proofs are handed in once, and the score counts what that check accepts.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import threading
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from svmini.antt_checker import AnttChecker, CheckerUnavailable, HoleTask, ProofBenchSession, ProofBenchTrack
from svmini.constants import BASE_MODEL_ID, BASE_MODEL_REVISION
from svmini.eval_engine import CheckpointMismatch, VllmBackend, rate, write_atomically
from svmini.lora import ADAPTER_WEIGHTS
from svmini.proofbench import FREEZE_SHA256, ProofBench, load_proofbench, sha256
from svmini.prover import (
    HoleResult, HoleSearchProver, LlamaServerBackend, ProverBackend, SearchConfig, TextBackend, add_search_arguments,
    generation_options, search_config,
)

TRACK = "proofbench_track2_cpu_search"
TRACK_FIELDS = {"track": TRACK, "strict_track_comparable": False}
SCHEMA = "svmini.track2_search.v1"
MAX_CHECKS = 64  # the rule of the track
NOTE = "Search with the checker in the loop and the unmasked file above each task. Not comparable with any score of the strict 1+1 track."

Json = dict[str, Any]


def records_path(folder: Path) -> Path:
    return folder / f"{TRACK}.jsonl"


def traces_path(folder: Path) -> Path:
    return folder / f"{TRACK}_traces.jsonl"


def summary_path(folder: Path) -> Path:
    return folder / f"{TRACK}_summary.json"


# ---- records


class RecordLog:
    """An append-only JSONL file with one record per task. Each one names its track and the run that it belongs to."""

    def __init__(self, folder: Path, run: Json, resume: bool) -> None:
        self.folder, self.run = folder, run
        self.records: dict[str, Json] = {}
        self._lock = threading.Lock()
        path = records_path(folder)
        if path.exists() and path.stat().st_size and not resume:
            raise FileExistsError(f"{path.name} exists: continue it with --resume, or choose another folder")
        folder.mkdir(parents=True, exist_ok=True)
        for known in (path, traces_path(folder)):
            _drop_half_a_line(known)
        for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else ():
            row = json.loads(line)
            if any(row.get(key) != value for key, value in ({"run": run} | TRACK_FIELDS).items()):
                raise CheckpointMismatch(f"{path.name} belongs to another run: choose another folder")
            self.records[row["id"]] = row

    def add(self, task_id: str, module: str, law: str, result: HoleResult) -> Json:
        fields = asdict(result)
        trace = fields.pop("trace")
        del fields["task_id"]
        head = {"schema": SCHEMA, **TRACK_FIELDS, "id": task_id}
        record = {**head, "module": module, "law": law, **fields, "run": self.run}
        with self._lock:
            _append(traces_path(self.folder), {**head, "trace": trace})  # first, so that every record has its trace
            _append(records_path(self.folder), record)
            self.records[task_id] = record
        return record


def _append(path: Path, row: Json) -> None:
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _drop_half_a_line(path: Path) -> None:
    """The machine may have died within the last line."""
    if path.exists():
        data = path.read_bytes()
        whole = data[: data.rfind(b"\n") + 1]
        if whole != data:
            with open(path, "r+b") as handle:
                handle.truncate(len(whole))


# ---- the run


def summarize(records: Iterable[Mapping], run: Json, verdicts: Mapping[str, str], benchmark_tasks: int) -> Json:
    """`verdicts` holds the status of each proof that was handed in. Only an accepted one counts."""
    records = sorted(records, key=lambda record: record["id"])
    passed = {record["id"]: verdicts.get(record["id"]) == "accepted" for record in records}
    solved = [record for record in records if passed[record["id"]]]
    modules = dict.fromkeys(record["module"] for record in records)
    checks = [record["antt_checks_used"] for record in records]
    return {
        "schema": SCHEMA, **TRACK_FIELDS, "note": NOTE, "run": run,
        "complete": len(records) == benchmark_tasks, "benchmark_tasks": benchmark_tasks,
        "scores": {
            "solved": rate(passed.values()),
            "by_module": {name: rate(passed[r["id"]] for r in records if r["module"] == name) for name in modules},
            "solved_via_decomposition": sum(record["solved_via_decomposition"] for record in solved),
            "solved_directly": sum(not record["solved_via_decomposition"] for record in solved),
            "found_but_not_accepted_at_the_end": [r["id"] for r in records if r["solved"] and not passed[r["id"]]],
        },
        "cost": {
            "antt_checks_used": sum(checks), "most_checks_for_a_task": max(checks, default=0),
            "model_calls": sum(record["model_calls"] for record in records),
            "elapsed_s": round(sum(record["elapsed_s"] for record in records), 3),
            "max_depth_reached": max((record["max_depth_reached"] for record in records), default=0),
            "peak_rss_mb": max((record["peak_rss_mb"] for record in records), default=0.0),
        },
    }


def evaluate(
    bench: ProofBench, checker: AnttChecker, backend: ProverBackend, config: SearchConfig, out_dir: Path, run: Json,
    *, task_ids: Sequence[str] = (), resume: bool = False, workers: int = 1, server_pid: int | None = None,
    report: Callable[[str], None] = lambda line: None,
) -> Json:
    """Search a proof for every task that has no record yet, hand all proofs in once, and write the summary."""
    if config.max_checks > MAX_CHECKS:
        raise ValueError(f"track 2 allows {MAX_CHECKS} checks per task, got {config.max_checks}")
    unknown = set(task_ids) - set(bench.tasks)
    if unknown:
        raise ValueError(f"unknown tasks: {', '.join(sorted(unknown))}")
    run = {**run, "benchmark_sha256": FREEZE_SHA256, "search": asdict(config), "counts_the_model_server": server_pid is not None}
    log = RecordLog(out_dir, run, resume)
    prover = HoleSearchProver(backend, checker, config, server_pid=server_pid)

    def search(task_id: str) -> Json:
        task = bench.tasks[task_id]
        return log.add(task_id, task.module, task.law, prover.solve(HoleTask.from_proofbench(task)))

    missing = [task_id for task_id in task_ids or bench.tasks if task_id not in log.records]
    with ThreadPoolExecutor(workers) as pool:
        jobs = [pool.submit(search, task_id) for task_id in missing]
        try:
            for job in as_completed(jobs):
                record = job.result()
                how = " by decomposition" if record["solved_via_decomposition"] else ""
                verdict = f"solved{how}" if record["solved"] else record["reason"].split("\n")[0]
                report(f"{record['id']}: {verdict}, {record['antt_checks_used']} checks, {record['elapsed_s']:.1f} s")
        except BaseException:  # a lost server is no failed proof: nothing is recorded, and --resume asks again
            pool.shutdown(cancel_futures=True)
            raise
    # One submission through the session of the track, apart from the search and its budget.
    session = ProofBenchSession(ProofBenchTrack.CPU_SEARCH, bench, checker, config.max_checks)
    answers = {key: record["proof"] for key, record in log.records.items() if record["solved"]}
    verdicts = {key: result.status.value for key, result in session.submit(answers).items()}
    summary = summarize(log.records.values(), run, verdicts, len(bench.tasks))
    write_atomically(summary_path(out_dir), json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return summary


# ---- the command


def parse_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="continue the records in the folder")
    parser.add_argument("--tasks", default="", help="comma-separated ids, such as Nat-88,List-288 (default: all 100)")
    parser.add_argument("--model-label", required=True, help="the model's name in every record")
    parser.add_argument("--backend", choices=("llama-server", "vllm"), default="llama-server")
    parser.add_argument("--workers", type=int, default=1, help="tasks at a time, for a server that answers in parallel")
    parser.add_argument("--revision", default=None, help="for --backend vllm (default: the pinned one for the base model)")
    parser.add_argument("--lora-adapter", type=Path, default=None, help="for --backend vllm")
    parser.add_argument(
        "--dtype", choices=("auto", "float16", "bfloat16", "float32"), default="auto",
        help="for --backend vllm. The default keeps the type of the checkpoint: BF16 would round merged FP16 weights again",
    )
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85, help="for --backend vllm")
    value = os.environ.get("SVMINI_PROOFBENCH_DIR")
    parser.add_argument("--proofbench-dir", type=Path, default=Path(value) if value else None, help="default: $SVMINI_PROOFBENCH_DIR")
    add_search_arguments(parser)
    args = parser.parse_args(argv)
    for flag in ("antt_bin", "rattle_dir", "proofbench_dir"):
        path = getattr(args, flag)
        if path is None or not path.exists():
            parser.error(f"--{flag.replace('_', '-')} names nothing that exists: {path}")
    if not 1 <= args.max_checks <= MAX_CHECKS:
        parser.error(f"track 2 allows 1 to {MAX_CHECKS} checks per task")
    if args.workers < 1 or (args.workers > 1 and args.backend == "vllm"):
        parser.error("--workers must be at least 1, and 1 with --backend vllm")
    if args.lora_adapter and args.backend != "vllm":
        parser.error("--lora-adapter is for --backend vllm: give the adapter to the server instead")
    return args


def backend_of(args: argparse.Namespace) -> tuple[ProverBackend, Json]:
    """The backend, and what a record says of the model."""
    options = generation_options(args)
    # A local folder is named without its place.
    model = Path(args.model).name if Path(args.model).exists() else args.model
    run: Json = {"model_label": args.model_label, "backend": args.backend, "model": model, **options}
    if args.backend == "llama-server":
        backend = LlamaServerBackend(args.api_base, args.model, **options)
        backend.wait_until_ready()
        return backend, run
    if args.model == "default":
        raise ValueError("--backend vllm needs --model")
    revision = args.revision or (BASE_MODEL_REVISION if args.model == BASE_MODEL_ID else "")
    adapter = sha256((args.lora_adapter / ADAPTER_WEIGHTS).read_bytes()) if args.lora_adapter else ""
    generator = VllmBackend(
        args.model, revision, args.lora_adapter, max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization, dtype=args.dtype, seed=args.seed,
    )
    return TextBackend(generator, **options), run | {"revision": revision, "lora_sha256": adapter, "dtype": args.dtype}


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_arguments(argv)
    task_ids = tuple(dict.fromkeys(name.strip() for name in args.tasks.split(",") if name.strip()))
    try:
        bench = load_proofbench(args.rattle_dir, args.proofbench_dir)
        backend, run = backend_of(args)
        summary = evaluate(
            bench, AnttChecker(args.antt_bin, args.rattle_dir), backend, search_config(args), args.out_dir, run, task_ids=task_ids,
            resume=args.resume, workers=args.workers, server_pid=args.server_pid, report=lambda line: print(line, flush=True),
        )
    except (OSError, ValueError, RuntimeError, CheckerUnavailable) as error:
        print(f"eval_track2_search: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    solved = summary["scores"]["solved"]
    print(f"{TRACK}: {solved['passed']}/{solved['total']} solved, not comparable with the strict track")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
