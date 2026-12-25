"""One round of expert iteration (S3): sample, check, repair, and build what the next training step learns from.

    python3 scripts/run_s3_round.py --round 1 --pool s3_pool.jsonl --s1-file train_s1.jsonl --out-dir runs/s3_r1 \
        --lora-adapter runs/s2/adapter --repair-pass --train

1. Sample `--n` answers for each problem with vLLM, after a think block of at most `--think-budget` tokens, or with
   `--thinking-mode none` after an empty one.
2. Check every different answer with `antt check --no-cache`, in parallel and while the next problems are sampled.
3. With `--repair-pass`: show the most telling refusal to the model for each problem that is still open, and check again.
4. Write `round_k_sft.jsonl` (replay of S1, accepted proofs, mistakes with their corrections), `round_k_dpo_pairs.jsonl`,
   `round_k_unsolved.jsonl` (a pool for the next round) and `round_k_report.json`.
5. With `--train`: run `scripts/train.py` from the sampled adapter with `configs/ei_s3.json`, and with `--merge-base` the
   FP32 merge. The stages before it run in a process of their own, so that vLLM leaves the GPU.

Everything that the model said and AnTT answered goes to `round_k_samples.jsonl` at once. After a break, the same command
with `--resume` goes on from there. Exit code 0 means done, 1 refused or failed, 2 that the round could not start, and 3 that
the scores given with `--dev-summaries` end S3.
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for entry in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from build_s1_corpus import breaks_hygiene, path_argument, percentiles
from check_leakage import add_source_arguments

from train import load_tokenizer

from svmini.antt_checker import AnttChecker, CheckerUnavailable, Status
from svmini.constants import BASE_MODEL_ID, BASE_MODEL_REVISION, DEFAULT_MAX_LENGTH
from svmini.corpus import SEED
from svmini.eval_engine import (
    CHECKER_FAULTS, THINKING_MODES, Checkpoint, CheckpointMismatch, GeneratorBackend, VllmBackend, extract_proof_candidate,
    generate_with_budget, has_misused_first_of, rate, read_jsonl, render_chat, repair_messages, write_atomically,
)
from svmini.leakage import ForbiddenIndex
from svmini.lora import ADAPTER_WEIGHTS, verify_adapter_safetensors
from svmini.proofbench import FreezeError, sha256
from svmini.self_train import (
    MAX_PER_PROBLEM, MAX_THINK_CHARS, Attempt, Json, PoolError, PoolProblem, PromptTooLong, Trainable, attempt_of, balanced,
    checker_goal, failure_mode, frozen_index, harvest_dpo_pairs, harvest_error_fix_pairs, keep_trainable, most_informative,
    pair_conversations, replay_anchor, select_ei_examples, should_stop_s3, verdict_of,
)

CONFIG = REPO_ROOT / "configs" / "ei_s3.json"
PROMPT_MARGIN = 16  # tokens for the marks around the think block
RULE_SAYS_STOP = 3
WORKERS = 4  # checks at a time: they share the processor and the memory of the machine with vLLM


class RoundError(RuntimeError):
    """The round must not go on."""


@dataclass(frozen=True)
class Options:
    """What decides a round's samples. A checkpoint of other options is refused."""

    round_index: int = 1
    n: int = 16
    thinking_mode: str = "think"
    think_budget: int = 512  # not used in mode `none`
    answer_budget: int = 512
    temperature: float = 0.8
    top_p: float = 0.95
    repair_n: int = 4  # 0: no repair pass
    seed: int = SEED
    max_model_len: int = DEFAULT_MAX_LENGTH

    def __post_init__(self) -> None:
        if self.thinking_mode not in THINKING_MODES:
            raise ValueError(f"--thinking-mode must be one of {THINKING_MODES}")
        if min(self.round_index, self.n, self.think_budget, self.answer_budget) < 1 or self.repair_n < 0:
            raise ValueError("--round, --n and the budgets must be at least 1")
        if self.temperature <= 0 and self.n > 1:
            raise ValueError("at temperature 0 all samples are the same")
        if self.room < 1024:
            raise ValueError("the budgets leave no room for a prompt")

    @property
    def room(self) -> int:
        """Tokens that a prompt may have."""
        thoughts = self.think_budget if self.thinking_mode == "think" else 0
        return self.max_model_len - thoughts - self.answer_budget - PROMPT_MARGIN


class Round:
    """Stages 1 to 3. Each result is on disk before the next one is asked for."""

    def __init__(
        self, options: Options, backend: GeneratorBackend, checker: AnttChecker, checkpoint: Checkpoint,
        count_tokens: Callable[[str], int], *, workers: int = WORKERS, chunk_size: int = 32, report: Callable[[str], None] = print,
    ) -> None:
        self.options, self.backend, self.checker, self.checkpoint = options, backend, checker, checkpoint
        self.count_tokens, self.workers, self.chunk_size, self.report = count_tokens, workers, chunk_size, report
        self.stages = checkpoint.stages

    def with_goals(self, records: Sequence[Json], checkout: Path) -> list[Json]:
        """Ask AnTT for the goals that an interactive prompt shows. Without one the problem is asked in strict mode."""
        open_ = [row for row in records if row["mode"] == "interactive" and not row.get("goal") and row["id"] not in self.stages["goal"]]
        with ThreadPoolExecutor(self.workers) as threads:
            for row, goal in zip(open_, threads.map(lambda row: checker_goal(self.checker, row, checkout), open_)):
                self.checkpoint.append("goal", row["id"], goal=goal)

        def filled(row: Json) -> Json:
            if row["mode"] != "interactive" or row.get("goal"):
                return row
            goal = self.stages["goal"][row["id"]]["goal"]
            return row | ({"goal": goal} if goal else {"mode": "strict"})

        return [filled(row) for row in records]

    def _grade(self, stage: str, problem: PoolProblem) -> None:
        answers = [sample["answer"] for sample in self.stages[stage][problem.id]["samples"]]
        terms = dict.fromkeys(extract_proof_candidate(answer, problem.rule).term for answer in answers)
        verdicts = {term: verdict_of(self.checker, problem, term) for term in terms}
        self.checkpoint.append(f"{stage}_verdicts", problem.id, verdicts=verdicts)

    def _answer(self, stage: str, jobs: Sequence[tuple[PoolProblem, str, Json]], n: int) -> None:
        """Sample what has no samples yet, and check what has no verdict yet, whatever a run before this one had done."""
        begin = time.monotonic()
        waiting: list[Future[None]] = []
        threads = ThreadPoolExecutor(self.workers)
        try:
            known = [problem for problem, _, _ in jobs if problem.id in self.stages[stage]]
            waiting += [threads.submit(self._grade, stage, p) for p in known if p.id not in self.stages[f"{stage}_verdicts"]]
            todo = [job for job in jobs if job[0].id not in self.stages[stage]]
            for start in range(0, len(todo), self.chunk_size):
                chunk = todo[start : start + self.chunk_size]
                rows = generate_with_budget(
                    self.backend, [prompt for _, prompt, _ in chunk], thinking_mode=self.options.thinking_mode,
                    think_budget=self.options.think_budget, answer_budget=self.options.answer_budget, n=n,
                    temperature=self.options.temperature, top_p=self.options.top_p,
                )
                for (problem, _, facts), samples in zip(chunk, rows):
                    self.checkpoint.append(stage, problem.id, **facts, samples=[asdict(sample) for sample in samples])
                    waiting.append(threads.submit(self._grade, stage, problem))
                for done in [future for future in waiting if future.done()]:
                    done.result()  # a checker that cannot run must not cost hours of sampling
                self.report(f"{stage}: {start + len(chunk)} of {len(todo)} problems sampled, {time.monotonic() - begin:.0f} s")
            for future in waiting:
                future.result()
        finally:
            threads.shutdown(cancel_futures=True)

    def sample(self, problems: Sequence[PoolProblem]) -> None:
        self._answer("sample", [(problem, render_chat(problem.messages), {}) for problem in problems], self.options.n)

    def repair(self, problems: Sequence[PoolProblem]) -> int:
        """A second turn for what is still open. Returns how many problems had no refusal to show, or no room for it."""
        jobs, left_out = [], 0
        for problem in problems:
            first = self.attempts(problem, stages=("sample",))
            if any(attempt.usable for attempt in first):
                continue
            wrong = most_informative(first)
            if wrong is None or problem.short_messages is None:
                left_out += 1
                continue
            prompt = render_chat(repair_messages(problem.short_messages, wrong.term, wrong.output, problem.rule, "v2_strict"))
            if self.count_tokens(prompt) > self.options.room:
                left_out += 1
                continue
            jobs.append((problem, prompt, {"refused": wrong.term}))
        self._answer("repair", jobs, self.options.repair_n)
        return left_out

    def attempts(self, problem: PoolProblem, stages: Sequence[str] = ("sample", "repair")) -> list[Attempt]:
        """Every answer to a problem, with its verdict."""
        found = []
        for stage in stages:
            if (row := self.stages[stage].get(problem.id)) is None:
                continue
            verdicts = self.stages[f"{stage}_verdicts"][problem.id]["verdicts"]
            for sample in row["samples"]:
                term = extract_proof_candidate(sample["answer"], problem.rule).term
                found.append(attempt_of(term, *verdicts[term], sample, row.get("refused")))
        return found


# ---- stage 4


@dataclass(frozen=True)
class Mixture:
    replay_share: float = 0.25  # of the training file: what S1 taught
    fix_share: float = 0.15  # of the new examples: mistakes with their corrections
    max_per_problem: int = MAX_PER_PROBLEM
    max_think_chars: int = MAX_THINK_CHARS

    def __post_init__(self) -> None:
        if not (0 <= self.replay_share < 1 and 0 <= self.fix_share < 1):
            raise ValueError("the shares must be at least 0 and below 1")


def build_dataset(
    attempts: Mapping[str, tuple[PoolProblem, list[Attempt]]], replay: Iterable[Json], index: ForbiddenIndex, tokenizer: Any,
    options: Options, mixture: Mixture,
) -> tuple[list[Json], list[Json], Json]:
    """The training file and the preference pairs of a round, and the numbers about them."""

    def keep(records: Iterable[Json]) -> Trainable:
        return keep_trainable(records, index, tokenizer, breaks_hygiene, max_length=options.max_model_len)

    new: dict[str, list[Json]] = {"ei": [], "error_fix": [], "dpo": []}
    limits = {"round_index": options.round_index, "max_per_problem": mixture.max_per_problem}
    for problem, found in attempts.values():
        new["ei"] += select_ei_examples(problem, found, max_think_chars=mixture.max_think_chars, **limits)
        new["error_fix"] += harvest_error_fix_pairs(problem, found, max_think_chars=mixture.max_think_chars, **limits)
        new["dpo"] += harvest_dpo_pairs(problem, found, **limits)
    ei = keep(new["ei"])
    fixes = keep(new["error_fix"])
    chosen_fixes = balanced(fixes.records, "mistake", round(len(ei.records) * mixture.fix_share / (1 - mixture.fix_share)))
    wanted = round((len(ei.records) + len(chosen_fixes)) * mixture.replay_share / (1 - mixture.replay_share))
    # A few more than wanted, since an old S1 file may hold what was frozen after it.
    anchor = keep(replay_anchor(replay, 2 * wanted, options.seed + options.round_index)) if wanted else Trainable()
    sft = [*anchor.records[:wanted], *ei.records, *chosen_fixes]

    sides = {pair["id"]: keep(pair_conversations(pair)) for pair in new["dpo"]}
    dpo = [pair for pair in new["dpo"] if len(sides[pair["id"]].records) == 2]
    dropped = {"replay": anchor.dropped, "ei": ei.dropped, "error_fix": fixes.dropped, "dpo": Counter()}
    for side in sides.values():
        dropped["dpo"].update(set(side.dropped))

    # Leaks, hygiene, length and masks once more, over what is about to be written and not over what was kept on the way.
    final = keep(sft)
    if len(final.records) != len(sft):
        raise RoundError(f"the training file does not hold up: {dict(final.dropped)}")
    supervised = sum(m["role"] == "assistant" and m.get("supervise", True) for row in sft for m in row["messages"])
    if final.verified_turns != supervised:
        raise RoundError(f"only {final.verified_turns} of {supervised} supervised turns have a verified mask")
    facts = {
        "sft": {
            "records": len(sft), "replay": min(wanted, len(anchor.records)), "ei": len(ei.records), "error_fix": len(chosen_fixes),
            "error_fix_available": len(fixes.records), "with_thoughts": sum(
                "reasoning_content" in message for row in [*ei.records, *chosen_fixes] for message in row["messages"]
            ),
            "mistakes": dict(sorted(Counter(row["mistake"] for row in chosen_fixes).items())),
            "supervised_turns": supervised, "mask_verified_turns": final.verified_turns,
            "tokens": percentiles(final.tokens) if final.tokens else {}, "max_length": options.max_model_len,
        },
        "dpo_pairs": {"records": len(dpo), "reasons": dict(sorted(Counter(pair["reason"] for pair in dpo).items()))},
        "dropped": {name: dict(sorted(counts.items())) for name, counts in dropped.items()}, "leaks": 0,
    }
    return sft, dpo, facts


def scores(attempts: Mapping[str, tuple[PoolProblem, list[Attempt]]]) -> Json:
    """How the round went. `misused_first_of` counts answers, accepted or not."""
    pairs = list(attempts.values())
    first = [[a for a in found if a.repairs is None] for _, found in pairs]
    second = [[a for a in found if a.repairs is not None] for _, found in pairs]
    everything = [a for _, found in pairs for a in found]
    solved = [any(a.usable for a in found) for _, found in pairs]

    def by(key: str) -> Json:
        names = sorted({problem.record.get(key, "") for problem, _ in pairs})
        return {name: rate(ok for ok, (problem, _) in zip(solved, pairs) if problem.record.get(key, "") == name) for name in names}

    return {
        "solved": rate(solved), "solved_by_sampling": rate(any(a.usable for a in row) for row in first),
        "solved_by_repair": rate(any(a.usable for a in row) for row in second if row),
        "samples_accepted": rate(a.status is Status.ACCEPTED for row in first for a in row),
        "misused_first_of": rate(has_misused_first_of(a.term) for a in everything),
        "think_forced": rate(a.think_forced for a in everything),
        "statuses": dict(sorted(Counter(a.status.value for a in everything).items())),
        "failure_modes": dict(sorted(Counter(failure_mode(a) for a in everything if a.status is Status.REFUSED).items())),
        "by_topic": by("topic"), "by_difficulty": by("difficulty"), "by_mode": by("mode"),
    }


def as_jsonl(rows: Iterable[Json]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)


def run_round(
    records: Sequence[Json], replay: Sequence[Json], index: ForbiddenIndex, checkout: Path, tokenizer: Any, backend: GeneratorBackend,
    checker: AnttChecker, options: Options, out_dir: Path, *, mixture: Mixture = Mixture(), provenance: Mapping[str, Any] = {},
    resume: bool = False, workers: int = WORKERS, chunk_size: int = 32, report: Callable[[str], None] = print,
) -> Json:
    """Stages 1 to 4. Returns the report, which is also written."""
    if len({row["id"] for row in records}) != len(records) or not records:
        raise RoundError("the pool is empty or names a problem twice")
    prefix = f"round_{options.round_index}"

    def count_tokens(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    run = {"kind": "s3_round", "pool_sha256": sha256(as_jsonl(records).encode()), **asdict(options), **provenance}
    with Checkpoint(out_dir / f"{prefix}_samples.jsonl", run, resume) as checkpoint:
        work = Round(options, backend, checker, checkpoint, count_tokens, workers=workers, chunk_size=chunk_size, report=report)
        problems, too_long = [], 0
        for record in work.with_goals(records, checkout):
            try:
                problems.append(PoolProblem.prepare(record, checkout, index, count_tokens=count_tokens, room=options.room))
            except PromptTooLong:
                too_long += 1
            except PoolError as error:
                raise RoundError(f"the pool holds what may not be trained on: {error}") from error
        if not problems:
            raise RoundError("no prompt of the pool fits")
        work.sample(problems)
        no_repair = work.repair(problems) if options.repair_n else 0
        attempts = {problem.id: (problem, work.attempts(problem)) for problem in problems}
    sft, dpo, facts = build_dataset(attempts, replay, index, tokenizer, options, mixture)
    unsolved = [problem.record for problem, found in attempts.values() if not any(attempt.usable for attempt in found)]
    texts = {f"{prefix}_{name}.jsonl": as_jsonl(rows) for name, rows in (("sft", sft), ("dpo_pairs", dpo), ("unsolved", unsolved))}
    for name, text in texts.items():
        write_atomically(out_dir / name, text)
    result = {
        "schema": "svmini.s3_round_report.v1", "run": run, "mixture": asdict(mixture), "problems": len(problems),
        "prompts_too_long": too_long, "without_repair": no_repair, "scores": scores(attempts), **facts,
        "files": {name: {"records": text.count("\n"), "sha256": sha256(text.encode())} for name, text in texts.items()},
    }
    write_atomically(out_dir / f"{prefix}_report.json", json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    return result


# ---- the command


def dev_scores(paths: Sequence[Path]) -> list[Json]:
    """`final` of each summary that `eval_vllm.py` wrote for `dev_150`, in the order of the rounds."""
    found = []
    for path in paths:
        summary = json.loads(path.read_text(encoding="utf-8"))
        if summary["run"]["benchmark"] != "dev_150":
            raise ValueError(f"{path.name} is no summary of dev_150")
        final = summary["scores"]["final"]
        if not final["total"]:
            raise ValueError(f"{path.name} has no scored task")
        found.append(final)
    if len({score["total"] for score in found}) > 1:
        raise ValueError("the summaries score different numbers of tasks")
    return found


def parse_arguments(argv: Sequence[str]) -> argparse.Namespace:
    # No abbreviations: `main` hands its own arguments on to the sampling process, without `--train`.
    parser = argparse.ArgumentParser(description="Run one round of expert iteration.", allow_abbrev=False)
    parser.add_argument("--round", type=int, required=True, dest="round_index")
    parser.add_argument("--pool", type=Path, required=True, help="s3_pool.jsonl, or what a round before this one left unsolved")
    parser.add_argument("--s1-file", type=Path, help="train_s1.jsonl, from which a part of the training file is replayed")
    parser.add_argument("--out-dir", type=Path, required=True)
    add_source_arguments(parser)
    parser.add_argument("--antt-bin", **path_argument("SVMINI_ANTT_BIN"))
    parser.add_argument("--tokenizer-path", **path_argument("SVMINI_TOKENIZER_PATH"))
    parser.add_argument("--model", default=BASE_MODEL_ID, help="hub name, or the folder of a merged model")
    parser.add_argument("--revision", help="default: the pinned one for the base model, else none")
    parser.add_argument("--lora-adapter", type=Path, help="sample with this adapter, and train from it")
    parser.add_argument("--n", type=int, default=16)
    parser.add_argument("--thinking-mode", choices=THINKING_MODES, default="think", help="the winner on dev_150, or limited thoughts")
    parser.add_argument("--think-budget", type=int, default=512)
    parser.add_argument("--answer-budget", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--repair-pass", action="store_true")
    parser.add_argument("--repair-n", type=int, default=4)
    parser.add_argument("--max-model-len", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--chunk-size", type=int, default=32, help="problems that are sampled at a time")
    parser.add_argument("--workers", type=int, default=WORKERS, help="checks at a time, each on one thread")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--replay-share", type=float, default=Mixture.replay_share)
    parser.add_argument("--fix-share", type=float, default=Mixture.fix_share)
    parser.add_argument("--max-per-problem", type=int, default=MAX_PER_PROBLEM, choices=range(1, MAX_PER_PROBLEM + 1))
    parser.add_argument("--max-think-chars", type=int, default=MAX_THINK_CHARS)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dev-summaries", type=Path, nargs="+", help="dev_150 before S3 and after each round: stop if the rule says so")
    parser.add_argument("--train", action="store_true", help="then train on what the round found")
    parser.add_argument("--train-config", type=Path, default=CONFIG)
    parser.add_argument("--resume-adapter", type=Path, help="train from this adapter (default: --lora-adapter)")
    parser.add_argument("--merge-base", type=Path, help="after training, merge into this copy of the base model")
    args = parser.parse_args(argv)
    args.resume_adapter = args.resume_adapter or args.lora_adapter
    if min(args.workers, args.chunk_size) < 1:
        parser.error("--workers and --chunk-size must be at least 1")
    if args.train and args.resume_adapter is None and args.model != BASE_MODEL_ID:
        parser.error("--train on samples of a merged model needs the --resume-adapter that was merged into it")
    if args.merge_base and not args.train:
        parser.error("--merge-base needs --train")
    return args


def sample_and_build(args: argparse.Namespace) -> int:
    """Stages 1 to 4 with vLLM."""
    try:
        if args.out_dir.resolve().is_relative_to(REPO_ROOT):
            raise ValueError("--out-dir is inside the repository; a round is not committed")
        if not os.access(args.antt_bin, os.X_OK) or not args.antt_bin.is_file():
            raise ValueError("--antt-bin is not an executable file")
        options = Options(
            args.round_index, args.n, args.thinking_mode, args.think_budget, args.answer_budget, args.temperature, args.top_p,
            args.repair_n if args.repair_pass else 0, args.seed, args.max_model_len,
        )
        mixture = Mixture(args.replay_share, args.fix_share, args.max_per_problem, args.max_think_chars)
        records = read_jsonl(args.pool)
        if mixture.replay_share and args.s1_file is None:
            raise ValueError("give --s1-file, or --replay-share 0 for a round without replay")
        replay = read_jsonl(args.s1_file) if args.s1_file else []
        if args.lora_adapter:
            verify_adapter_safetensors(args.lora_adapter).raise_if_failed()
        index = frozen_index(args.rattle_dir, args.proofbench_dir, args.rat_sdk_dir)
        tokenizer = load_tokenizer(str(args.tokenizer_path))
        revision = args.revision or (BASE_MODEL_REVISION if args.model == BASE_MODEL_ID else None)
        backend = VllmBackend(
            args.model, revision, args.lora_adapter, max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization, seed=args.seed + args.round_index,
        )
        provenance = {
            # A local folder is named without its place, as in `eval_vllm.py`.
            "model": Path(args.model).name if Path(args.model).exists() else args.model, "revision": revision,
            "antt_sha256": sha256(args.antt_bin.read_bytes()),
            "lora_sha256": sha256((args.lora_adapter / ADAPTER_WEIGHTS).read_bytes()) if args.lora_adapter else None,
        }
    except (ImportError, OSError, ValueError, KeyError) as error:
        print(f"run_s3_round: cannot start: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    try:
        result = run_round(
            records, replay, index, args.rattle_dir, tokenizer, backend, AnttChecker(args.antt_bin, args.rattle_dir), options,
            args.out_dir, mixture=mixture, provenance=provenance, resume=args.resume, workers=args.workers, chunk_size=args.chunk_size,
            report=lambda line: print(line, flush=True),
        )
    except (FileExistsError, CheckpointMismatch) as error:
        print(f"run_s3_round: {error}", file=sys.stderr)
        return 2
    except (RoundError, FreezeError, CheckerUnavailable) as error:
        print(f"run_s3_round: refused: {error}", file=sys.stderr)
        return 1
    shown = ("problems", "scores", "sft", "dpo_pairs", "dropped", "files")
    print(json.dumps({key: result[key] for key in shown}, indent=2, ensure_ascii=False))
    faults = {status: count for status, count in result["scores"]["statuses"].items() if status in CHECKER_FAULTS}
    if faults:
        print(f"WARNING: verdicts that may be the machine's fault: {json.dumps(faults)}", file=sys.stderr)
    return 0


def training_commands(args: argparse.Namespace) -> list[list[str]]:
    """Stage 5: what is run after the sampling process has ended."""
    out = args.out_dir / f"round_{args.round_index}_train"
    train = [
        sys.executable, str(REPO_ROOT / "scripts/train.py"), "--config", str(args.train_config),
        "--train-file", str(args.out_dir / f"round_{args.round_index}_sft.jsonl"), "--out-dir", str(out),
        "--tokenizer-path", str(args.tokenizer_path), "--backend", "hf",
    ]
    if args.resume_adapter:
        train += ["--resume-adapter", str(args.resume_adapter)]
    if not args.merge_base:
        return [train]
    merge = [
        sys.executable, str(REPO_ROOT / "scripts/merge_lora.py"), "--base-dir", str(args.merge_base), "--adapter-dir", str(out / "adapter"),
        "--out-dir", str(args.out_dir / f"round_{args.round_index}_merged"), "--merge-dtype", "float32",
    ]
    return [train, merge]


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_arguments(argv)
    if args.dev_summaries:
        try:
            stop = should_stop_s3(dev_scores(args.dev_summaries))
        except (OSError, ValueError, KeyError) as error:
            print(f"run_s3_round: cannot start: {type(error).__name__}: {error}", file=sys.stderr)
            return 2
        if stop:
            print("S3 ends here: two rounds in a row brought less than 2 points on dev_150")
            return RULE_SAYS_STOP
    if not args.train:
        return sample_and_build(args)
    # `--merge-base` goes with `--train`, which it needs.
    inner = [word for i, word in enumerate(argv) if word not in ("--train", "--merge-base") and (i == 0 or argv[i - 1] != "--merge-base")]
    inner = [word for word in inner if not word.startswith("--merge-base=")]
    for command in ([sys.executable, str(Path(__file__).resolve()), *inner], *training_commands(args)):
        print(f"$ {Path(command[1]).name}", flush=True)
        if code := subprocess.run(command).returncode:
            return code if code > 0 else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
