"""Run a model over the frozen benchmarks and save every raw answer.

On a GPU, with vLLM:

    python3 scripts/eval_vllm.py --backend vllm --model Qwen/Qwen3.5-4B --revision REVISION --lora-adapter ADAPTER \
        --model-label v2_s2_nothink --benchmarks proofbench_strict,dev_150 --out-dir runs/eval/v2_s2_nothink

On a CPU, against a running `llama-server` with a GGUF file:

    python3 scripts/eval_vllm.py --backend openai --api-base http://127.0.0.1:8080 --model model.gguf \
        --model-label v2_q4 --benchmarks dev_150 --out-dir runs/eval/v2_q4

The checkouts, the checker and the tokenizer come from flags or from SVMINI_RATTLE_DIR, SVMINI_PROOFBENCH_DIR,
SVMINI_RAT_SDK_DIR, SVMINI_ANTT_BIN and SVMINI_TOKENIZER_PATH. Each benchmark leaves `<name>_predictions.jsonl`,
`<name>_summary.json` and `<name>_checkpoint.jsonl` in the folder. After a crash run the same command with `--resume`: answers
and verdicts that are saved are not asked for again. One folder holds one model with one set of options.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import json
import os
from pathlib import Path
import shutil
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from svmini.antt_checker import AnttChecker
from svmini.constants import BASE_MODEL_ID, BASE_MODEL_REVISION, DEFAULT_MAX_LENGTH
from svmini.eval_engine import (
    BENCHMARK_FILES, CHECKER_FAULTS, PROMPT_STYLES, THINKING_MODES, CheckpointMismatch, EvalConfig, FrozenBenchmark,
    GeneratorBackend, LeanVerifier, OpenAICompatBackend, VllmBackend, evaluate_hole_benchmark, evaluate_lean_50, evaluate_proofbench_strict,
    load_frozen,
)
from svmini.lora import ADAPTER_WEIGHTS
from svmini.proofbench import load_proofbench, sha256


DTYPES = ("auto", "bfloat16", "float16", "float32")


def path_from(variable: str) -> Path | None:
    value = os.environ.get(variable)
    return Path(value) if value else None


def add_source_arguments(parser: argparse.ArgumentParser) -> None:
    for flag, variable, what in (
        ("--rattle-dir", "SVMINI_RATTLE_DIR", "pinned Rattle checkout"),
        ("--proofbench-dir", "SVMINI_PROOFBENCH_DIR", "pinned ProofBench checkout"),
        ("--rat-sdk-dir", "SVMINI_RAT_SDK_DIR", "pinned rat-sdk checkout"),
        ("--antt-bin", "SVMINI_ANTT_BIN", "antt binary"),
        ("--lake-bin", "SVMINI_LAKE_BIN", "lake of the pinned Lean, for lean_50"),
    ):
        parser.add_argument(flag, type=Path, default=path_from(variable), help=f"{what} (default: ${variable})")


def parse_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmarks", required=True, help=f"comma-separated: {','.join(BENCHMARK_FILES)}")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="continue the checkpoints in the folder")

    parser.add_argument("--backend", choices=("vllm", "openai"), default="vllm")
    parser.add_argument("--api-base", default="http://127.0.0.1:8080", help="server for --backend openai")
    parser.add_argument("--parallel", type=int, default=4, help="requests at a time for --backend openai")
    parser.add_argument("--model", default=BASE_MODEL_ID)
    parser.add_argument("--revision", default=None, help="default: the pinned one for the base model, else none")
    parser.add_argument("--lora-adapter", type=Path, default=None, help="folder of a PEFT adapter, for --backend vllm")
    parser.add_argument("--model-label", required=True, help="the name in every record and table, such as base_qwen35_4b")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--dtype", choices=DTYPES, default="auto",
                        help="for --backend vllm (default: auto, as the checkpoint says; vLLM loads FP32 ones as BF16)")
    parser.add_argument("--max-model-len", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--tokenizer-path", type=Path, default=path_from("SVMINI_TOKENIZER_PATH"),
                        help="counts tokens (default: $SVMINI_TOKENIZER_PATH, else the backend's own)")

    parser.add_argument("--thinking-mode", choices=THINKING_MODES, default="none")
    parser.add_argument("--think-budget", type=int, default=256)
    parser.add_argument("--answer-budget", type=int, default=512)
    parser.add_argument("--lean-answer-budget", type=int, default=2048)
    parser.add_argument("--prompt-style", choices=PROMPT_STYLES, default="v2_strict")
    parser.add_argument("--n", type=int, default=1, help="answers per hole; above 1 the scores are pass@1 and pass@n")
    parser.add_argument("--repair-turns", type=int, choices=(0, 1), default=None, help="default: 1, or 0 with --n above 1")
    parser.add_argument("--temperature", type=float, default=None, help="default: 0, or 0.7 with --n above 1")
    parser.add_argument("--top-p", type=float, default=None, help="default: 1, or 0.95 with --n above 1")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--chunk-size", type=int, default=64, help="prompts per batch, which is what a crash can cost")
    parser.add_argument("--workers", type=int, default=8, help="checks at a time")
    add_source_arguments(parser)
    return parser.parse_args(argv)


def config_of(args: argparse.Namespace) -> EvalConfig:
    sampled = args.n > 1
    revision = args.revision or (BASE_MODEL_REVISION if args.model == BASE_MODEL_ID else "")
    adapter = sha256((args.lora_adapter / ADAPTER_WEIGHTS).read_bytes()) if args.lora_adapter else ""
    return EvalConfig(
        # A local folder is named without its place, which is nobody's business in a published record.
        model=Path(args.model).name if Path(args.model).exists() else args.model,
        model_label=args.model_label, revision=revision, lora_sha256=adapter, backend=args.backend,
        prompt_style=args.prompt_style, thinking_mode=args.thinking_mode, think_budget=args.think_budget,
        answer_budget=args.answer_budget, lean_answer_budget=args.lean_answer_budget, n=args.n,
        repair_turns=args.repair_turns if args.repair_turns is not None else int(not sampled),
        temperature=args.temperature if args.temperature is not None else 0.7 if sampled else 0.0,
        top_p=args.top_p if args.top_p is not None else 0.95 if sampled else 1.0,
        seed=args.seed, max_model_len=args.max_model_len, dtype=args.dtype if args.backend == "vllm" else "",
        chunk_size=args.chunk_size, workers=args.workers,
    )


def backend_of(args: argparse.Namespace, config: EvalConfig) -> GeneratorBackend:
    if args.backend == "openai":
        if args.lora_adapter:
            raise ValueError("--lora-adapter is for --backend vllm: give the adapter to the server instead")
        return OpenAICompatBackend(args.api_base, args.model, seed=args.seed, parallel=args.parallel)
    return VllmBackend(
        args.model, config.revision, args.lora_adapter, max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization, dtype=args.dtype, seed=args.seed,
    )


def token_counter(path: Path | None, backend: GeneratorBackend) -> Callable[[str], int]:
    if path is None:
        return backend.count_tokens
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    return lambda text: len(tokenizer(text, add_special_tokens=False)["input_ids"])


def benchmarks_of(args: argparse.Namespace) -> dict[str, FrozenBenchmark]:
    """The frozen tasks, and an error for whatever is missing before any weight is loaded."""
    names = [name.strip() for name in args.benchmarks.split(",") if name.strip()]
    # The strict track goes first, so that the checker has not even been started when its first answers are written.
    names = sorted(dict.fromkeys(names), key=lambda name: name != "proofbench_strict")
    found = {name: load_frozen(name) for name in names}
    needed = {"proofbench_strict": ("rattle_dir", "proofbench_dir", "antt_bin"), "lean_50": (), "rat_sdk": ("rattle_dir", "rat_sdk_dir", "antt_bin")}
    for name in names:
        for argument in needed.get(name, ("rattle_dir", "antt_bin")):
            path = getattr(args, argument)
            if path is None or not path.exists():
                raise ValueError(f"{name} needs --{argument.replace('_', '-')}, found {path}")
            if argument == "antt_bin" and not os.access(path, os.X_OK):
                raise ValueError(f"{path} is not executable")
    if not found:
        raise ValueError("--benchmarks names nothing")
    if "proofbench_strict" in found and args.n > 1:
        raise ValueError("proofbench_strict takes one answer per attempt: run it with --n 1")
    return found


def headline(name: str, summary: dict) -> str:
    scores = summary["scores"]

    def shown(rate: dict) -> str:
        return f"{rate['passed']}/{rate['total']}"

    text = f"{name}: attempt 1 {shown(scores['attempt1'])}, {scores['final_means']} {shown(scores['final'])}"
    if scores["unscored"]:
        text += f", {scores['unscored']} saved without a verdict"
    if "frontier_hard" in scores:
        text += f", frontier-hard {shown(scores['frontier_hard']['final'])}"
    if scores.get("curve"):
        text += f", curve {shown(scores['curve']['final'])}"
    return text


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_arguments(argv)
    try:
        found = benchmarks_of(args)
        config = config_of(args)
        backend = backend_of(args, config)
        bench = load_proofbench(args.rattle_dir, args.proofbench_dir) if "proofbench_strict" in found else None
        lake = args.lake_bin or shutil.which("lake")
        verifier = LeanVerifier(lake) if lake and "lean_50" in found else None
    except (OSError, ValueError, KeyError) as error:
        print(f"eval_vllm: cannot start: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    counters: list[Callable[[str], int]] = []

    def count_tokens(text: str) -> int:
        if not counters:  # not before a prompt is needed: a resumed run may only have verdicts left to do
            counters.append(token_counter(args.tokenizer_path, backend))
        return counters[0](text)

    def evaluate(name: str, frozen: FrozenBenchmark) -> dict:
        common = {"count_tokens": count_tokens, "resume": args.resume}
        if name == "proofbench_strict":
            return evaluate_proofbench_strict(frozen, bench, checker, backend, config, args.out_dir, **common)
        if name == "lean_50":
            return evaluate_lean_50(frozen, backend, config, args.out_dir, verifier=verifier, **common)
        checkout = args.rat_sdk_dir if name == "rat_sdk" else args.rattle_dir
        return evaluate_hole_benchmark(frozen, checkout, checker, backend, config, args.out_dir, **common)

    checker = AnttChecker(args.antt_bin, args.rattle_dir)
    for name, frozen in found.items():
        print(f"{name}: {len(frozen.rows)} tasks", flush=True)
        try:
            summary = evaluate(name, frozen)
        except (FileExistsError, CheckpointMismatch) as error:
            print(f"eval_vllm: {error}", file=sys.stderr)
            return 2
        print(headline(name, summary), flush=True)
        statuses = summary["scores"]["statuses"]
        faults = {key: count for part in statuses.values() for key, count in part.items() if key in CHECKER_FAULTS}
        if faults:
            print(f"WARNING {name}: verdicts that may be the machine's fault: {json.dumps(faults)}", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
