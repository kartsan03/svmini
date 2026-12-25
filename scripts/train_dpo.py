"""One short offline preference round (DPO or ORPO) at the end of S3, for one 24 GB GPU.

    python3 scripts/train_dpo.py --pairs-file round_3_dpo_pairs.jsonl --resume-adapter runs/s3_r3/adapter --out-dir runs/dpo

Each pair is one prompt with an accepted proof and a refused one. DPO compares the policy with a reference, and no second
model is loaded for that: one pass over the pairs before the first update takes down what the reference gives them, and only two
numbers per pair are kept. The reference is the policy at the start, which is the S3 adapter that wrote the answers. With
`--reference base` it is the bare base model, through `model.disable_adapter()`. After S3 that pulls the weights back to where
they were before any training. ORPO needs no reference.

The learning rate is DPO_LR, a tenth of what the config has for SFT, unless `--lr` says otherwise.

Memory: the vision tower goes to the CPU, layers are checkpointed, the LM head runs only where the answer stands and in small
parts, and the two sides of a long pair go through the model one after the other. Pairs over the length limit are dropped and
counted, never cut. If memory runs out before the first update, batches shrink down to one pair, one side at a time. Only then
does the limit fall to 4096 and to 3072, which drops the longest pairs. After the first update it is an error.

`--smoke-local` runs the same data path with nothing but the tokenizer: both sides, the border between prompt and answer, the
batches. Both modes write `dpo-report.json`. The result is kept only if `svmini.self_train.keep_dpo` says so: strictly better
on `dev_150` than the adapter it started from.
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
import datetime as dt
import gc
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for entry in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from train import (
    LM_HEAD_CHUNK_SIZE, BatchLimits, TrainError, apply_overrides, attach_lora, choose_backend, fla_kernel_report, learning_rate,
    load_base_model, load_config, load_tokenizer, memory_ladder, offload_visual, save_adapter, sha256_file, windows, write_json,
)

from svmini import __version__
from svmini.masking import IGNORE_INDEX, MaskingError, TokenizedConversation, tokenize_conversation
from svmini.self_train import pair_conversations

CONFIG = REPO_ROOT / "configs" / "ei_s3.json"
REPORT = "dpo-report.json"
OBJECTIVES = ("dpo", "orpo")
REFERENCES = ("start", "base")
DPO_LR = 5e-6


# --- data ------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Pair:
    id: str
    chosen: TokenizedConversation
    rejected: TokenizedConversation

    @property
    def width(self) -> int:
        return max(len(self.chosen.input_ids), len(self.rejected.input_ids))


def answer_length(side: TokenizedConversation) -> int:
    return sum(end - start for start, end in side.assistant_spans)


@dataclass
class PreparedPairs:
    pairs: list[Pair] = field(default_factory=list)
    dropped_overlong_ids: list[str] = field(default_factory=list)
    reasons: Counter[str] = field(default_factory=Counter)

    def report(self) -> dict[str, Any]:
        sides = [side for pair in self.pairs for side in (pair.chosen, pair.rejected)]
        return {
            "pairs_total": len(self.pairs) + len(self.dropped_overlong_ids), "pairs_kept": len(self.pairs),
            "pairs_dropped_overlong": len(self.dropped_overlong_ids), "dropped_overlong_ids": self.dropped_overlong_ids,
            "drop_overlong_never_truncate_proofs": True, "answers_mask_verified": len(sides),
            "tokens": sum(len(side.input_ids) for side in sides), "answer_tokens": sum(map(answer_length, sides)),
            "longest_side": max(pair.width for pair in self.pairs), "reasons": dict(sorted(self.reasons.items())),
        }


def load_pairs(path: Path) -> list[dict[str, Any]]:
    rows, seen = [], set()
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not all(isinstance(row.get(key), str) and row[key].strip() for key in ("id", "chosen_text", "rejected_text")):
                raise TrainError(f"line {number}: a pair needs an id, a chosen_text and a rejected_text")
            messages = row.get("prompt_messages")
            if not isinstance(messages, list) or not messages or messages[-1].get("role") != "user":
                raise TrainError(f"line {number}: prompt_messages must end in the user's turn")
            if row["id"] in seen:  # the reference is kept by id
                raise TrainError(f"line {number}: the id {row['id']} is there twice")
            seen.add(row["id"])
            if row.get("split", "train") != "train":
                raise TrainError(f"line {number}: split is {row['split']!r}, refusing to train on held-out data")
            rows.append(row)
    if not rows:
        raise TrainError(f"{path.name} has no pairs")
    return rows


def prepare_pairs(tokenizer: Any, rows: Sequence[dict[str, Any]], max_length: int) -> PreparedPairs:
    """Tokenize both sides of each pair and verify their masks, and that they part exactly where the answer begins."""
    data = PreparedPairs()
    for row in rows:
        try:
            sides = [tokenize_conversation(tokenizer, side["messages"], max_length=max_length) for side in pair_conversations(row)]
        except MaskingError as error:
            raise TrainError(f"label mask failed on {row['id']}: {error}") from error
        if None in sides:
            data.dropped_overlong_ids.append(row["id"])
            continue
        chosen, rejected = sides
        if len(chosen.assistant_spans) != 1 or len(rejected.assistant_spans) != 1:
            raise TrainError(f"{row['id']}: each side must have exactly one supervised answer")
        start = chosen.assistant_spans[0][0]
        if start != rejected.assistant_spans[0][0] or chosen.input_ids[:start] != rejected.input_ids[:start]:
            raise TrainError(f"{row['id']}: the two sides do not share their prompt")
        if chosen.input_ids == rejected.input_ids:
            raise TrainError(f"{row['id']}: the two answers are the same")
        data.pairs.append(Pair(row["id"], chosen, rejected))
        data.reasons[row.get("reason", "")] += 1
    if not data.pairs:
        raise TrainError(f"every pair is longer than max_length={max_length}")
    return data


def pair_batches(pairs: Sequence[Pair], limits: BatchLimits) -> list[list[Pair]]:
    """Pairs of similar length together, longest first. A pair that is too long for one forward pass still gets a batch."""
    ordered = sorted(pairs, key=lambda pair: (-pair.width, pair.id))
    most = max(1, limits.max_batch_size // 2)
    batches, position = [], 0
    while position < len(ordered):
        count = max(1, min(most, limits.max_tokens_per_batch // (2 * ordered[position].width)))
        batches.append(ordered[position : position + count])
        position += count
    return batches


def worst_batches(batches: Sequence[list[Pair]]) -> list[list[Pair]]:
    """The batches with the most tokens including padding, the longest pair, and the most answer tokens."""
    measures: tuple[Callable[[list[Pair]], int], ...] = (
        lambda batch: len(batch) * batch[0].width,
        lambda batch: batch[0].width,
        lambda batch: sum(answer_length(pair.chosen) + answer_length(pair.rejected) for pair in batch),
    )
    return list({id(batch): batch for batch in (max(batches, key=measure) for measure in measures)}.values())


def forward_passes(sides: Sequence[TokenizedConversation], limits: BatchLimits) -> list[Sequence[TokenizedConversation]]:
    """The rows of a batch in parts that fit one forward pass each, padding included."""
    longest = max(len(side.input_ids) for side in sides)
    count = max(1, min(limits.max_batch_size, limits.max_tokens_per_batch // longest))
    return [sides[i : i + count] for i in range(0, len(sides), count)]


# --- objectives ------------------------------------------------------------------------------------


def dpo_loss(policy_chosen: Any, policy_rejected: Any, reference_chosen: Any, reference_rejected: Any, beta: float) -> Any:
    """-log sigmoid(beta * ((pc - pr) - (rc - rr))) for each pair, from the summed log-probabilities of the answers."""
    from torch.nn.functional import logsigmoid

    return -logsigmoid(beta * ((policy_chosen - policy_rejected) - (reference_chosen - reference_rejected)))


def log1mexp(x: Any) -> Any:
    """log(1 - exp(x)) for x < 0, without losing all digits near 0 or far from it."""
    import torch

    x = x.clamp(max=-1e-6)
    near = x > -math.log(2)
    # Each branch only sees what it can take, since a NaN in the branch not taken would still reach the gradient.
    return torch.where(near, torch.log(-torch.expm1(x.clamp(min=-1.0))), torch.log1p(-torch.exp(x.clamp(max=-0.5))))


def orpo_loss(mean_chosen: Any, mean_rejected: Any, weight: float) -> Any:
    """NLL(chosen) - weight * log sigmoid(log odds ratio) for each pair, from the mean log-probabilities per answer token."""
    from torch.nn.functional import logsigmoid

    log_odds = (mean_chosen - mean_rejected) - (log1mexp(mean_chosen) - log1mexp(mean_rejected))
    return -mean_chosen - weight * logsigmoid(log_odds)


def answer_logps(
    model: Any, sides: Sequence[TokenizedConversation], *, pad_token_id: int, device: Any, chunk_size: int = LM_HEAD_CHUNK_SIZE
) -> Any:
    """The summed log-probability of each row's answer. The LM head runs at answer positions only, `chunk_size` at a time."""
    import torch
    from torch.utils.checkpoint import checkpoint

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    width = max(len(side.input_ids) for side in sides)

    def padded(values: list[int], filler: int) -> list[int]:
        return values + [filler] * (width - len(values))

    input_ids = torch.tensor([padded(side.input_ids, pad_token_id) for side in sides], device=device)
    attention_mask = torch.tensor([padded([1] * len(side.input_ids), 0) for side in sides], device=device)
    targets = torch.tensor([padded(side.labels, IGNORE_INDEX) for side in sides], device=device)[:, 1:]
    rows, positions = (targets != IGNORE_INDEX).nonzero(as_tuple=True)
    hidden = base.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
    hidden, wanted = hidden[rows, positions], targets[rows, positions]

    def part(states: Any, tokens: Any) -> Any:
        return -torch.nn.functional.cross_entropy(base.lm_head(states).float(), tokens, reduction="none")

    # Checkpointed as in `train.py`: autograd would otherwise keep the log-probabilities of every part.
    parts = [
        checkpoint(part, *chunk, use_reentrant=False, preserve_rng_state=False)
        for chunk in zip(hidden.split(chunk_size), wanted.split(chunk_size), strict=True)
    ]
    return torch.zeros(len(sides), device=device).index_add(0, rows, torch.cat(parts))


# --- training --------------------------------------------------------------------------------------


@dataclass
class DpoState:
    limits: BatchLimits
    gradient_accumulation_steps: int = 1
    step: int = 0
    tokens: int = 0
    dropped_by_oom_fallback: int = 0
    oom_fallbacks: list[dict[str, int]] = field(default_factory=list)
    history: list[dict[str, float]] = field(default_factory=list)
    reference: dict[str, tuple[float, float]] = field(default_factory=dict)


def train_pairs(
    model: Any, pairs: Sequence[Pair], cfg: dict[str, Any], *, device: Any, pad_token_id: int, objective: str = "dpo", beta: float = 0.1,
    orpo_weight: float = 0.1, reference: str = "start", max_steps: int | None = None, amp_dtype: Any = None,
    chunk_size: int = LM_HEAD_CHUNK_SIZE, report: Callable[[str], None] = print,
) -> DpoState:
    """Update the trainable parameters of `model`. The reference is taken down once, before the first update.

    If memory runs out before that update, the next limits of `memory_ladder` are tried. After it, it is an error: a restart
    would learn from some pairs twice, and take its reference from a policy that has already moved.
    """
    import torch

    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0  # noise of its own on each side would drown the small difference between two answers
    parameters = [p for p in model.parameters() if p.requires_grad]

    def logps(batch: Sequence[Pair], limits: BatchLimits) -> tuple[Any, Any]:
        sides = [pair.chosen for pair in batch] + [pair.rejected for pair in batch]
        with torch.autocast("cuda", dtype=amp_dtype) if amp_dtype else nullcontext():
            found = torch.cat([
                answer_logps(model, part, pad_token_id=pad_token_id, device=device, chunk_size=chunk_size)
                for part in forward_passes(sides, limits)
            ])
        return found[: len(batch)], found[len(batch) :]

    def losses(batch: Sequence[Pair], state: DpoState) -> tuple[Any, Any]:
        """The loss of each pair, and by how much the policy prefers the accepted proof beyond the reference."""
        chosen, rejected = logps(batch, state.limits)
        if objective == "orpo":
            chosen = chosen / torch.tensor([answer_length(pair.chosen) for pair in batch], device=device)
            rejected = rejected / torch.tensor([answer_length(pair.rejected) for pair in batch], device=device)
            return orpo_loss(chosen, rejected, orpo_weight), (chosen - rejected).detach()
        known = torch.tensor([state.reference.get(pair.id, (0.0, 0.0)) for pair in batch], device=device)
        margin = (chosen - rejected - known[:, 0] + known[:, 1]).detach()
        return dpo_loss(chosen, rejected, known[:, 0], known[:, 1], beta), margin

    def probe(batches: Sequence[list[Pair]], state: DpoState) -> None:
        """Run the worst batches with as much memory taken as in the middle of training. Nothing is updated."""
        moments = [torch.zeros_like(p) for p in parameters for _ in range(2)]  # AdamW allocates its own at the first update
        for p in parameters:
            p.grad = torch.zeros_like(p)
        for batch in worst_batches(batches):
            losses(batch, state)[0].sum().backward()
        del moments

    def take_reference(batches: Sequence[list[Pair]], state: DpoState) -> None:
        model.eval()
        try:
            with torch.no_grad(), model.disable_adapter() if reference == "base" else nullcontext():
                for batch in batches:
                    chosen, rejected = logps(batch, state.limits)
                    state.reference |= {pair.id: values for pair, values in zip(batch, zip(chosen.tolist(), rejected.tolist()))}
        finally:
            model.train()
            for p in parameters:  # switching the adapter off also freezes it, and not every PEFT version undoes that
                p.requires_grad_(True)

    def run(kept: Sequence[Pair], state: DpoState) -> None:
        optimizer = torch.optim.AdamW(parameters, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        batches = pair_batches(kept, state.limits)
        probe(batches, state)
        optimizer.zero_grad(set_to_none=True)
        if objective == "dpo":
            take_reference(batches, state)

        accumulate = state.gradient_accumulation_steps
        total = cfg["epochs"] * math.ceil(len(batches) / accumulate)
        total = total if max_steps is None else min(total, max_steps)
        for epoch in range(cfg["epochs"]):
            random.Random(f"{cfg['seed']}-{epoch}").shuffle(batches)
            for window in windows(batches, accumulate):
                if state.step >= total:
                    return
                count = sum(map(len, window))
                loss_sum, margins = 0.0, []
                for batch in window:
                    loss, margin = losses(batch, state)
                    loss = loss.sum() / count
                    if not math.isfinite(value := float(loss.detach())):
                        raise TrainError(f"non-finite loss at step {state.step}")
                    loss.backward()
                    loss_sum += value
                    margins += margin.tolist()
                    state.tokens += sum(len(side.input_ids) for pair in batch for side in (pair.chosen, pair.rejected))
                lr = learning_rate(state.step, total, cfg["lr"], cfg["warmup_ratio"])
                for group in optimizer.param_groups:
                    group["lr"] = lr
                torch.nn.utils.clip_grad_norm_(parameters, cfg["max_grad_norm"])
                state.step += 1  # counted first, because an update that runs out of memory may have changed some weights
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                state.history.append({
                    "step": state.step, "loss": round(loss_sum, 6), "lr": lr, "margin": round(sum(margins) / count, 4),
                    "chosen_preferred": round(sum(margin > 0 for margin in margins) / count, 4),
                })
                report(f"step {state.step}/{total} loss {loss_sum:.4f} margin {state.history[-1]['margin']:.3f} lr {lr:.2e}")

    model.train()  # layers are checkpointed in this mode only
    # Smaller batches make more of them, not smaller updates: an update keeps the number of pairs that the config means.
    pairs_per_step = cfg["gradient_accumulation_steps"] * len(pairs) / len(pair_batches(pairs, next(memory_ladder(cfg))))
    failed: list[dict[str, int]] = []
    for limits in memory_ladder(cfg):
        kept = [pair for pair in pairs if pair.width <= limits.max_length]
        if not kept:
            break
        state = DpoState(
            limits, max(1, round(pairs_per_step * len(pair_batches(kept, limits)) / len(kept))),
            dropped_by_oom_fallback=len(pairs) - len(kept), oom_fallbacks=failed,
        )
        try:
            run(kept, state)
            return state
        except torch.OutOfMemoryError as error:
            if state.step > 0:
                raise TrainError(
                    f"out of memory after update {state.step} had started, although the memory probe passed. The run is not "
                    "restarted. Lower max_batch_size and max_tokens_per_batch in the config and start again"
                ) from error
            failed.append(asdict(limits))
            report(f"out of memory before the first update with {asdict(limits)}")
        # Outside the except block, so that the traceback no longer keeps tensors of the failed step alive.
        for p in parameters:
            p.grad = None
        gc.collect()
        torch.cuda.empty_cache()
    raise TrainError(f"out of memory at every setting: {failed}")


def prepare_model(model: Any, cfg: dict[str, Any], backend: str, resume_adapter: Path | None) -> tuple[Any, dict[str, bool]]:
    """LoRA on `model`, and what keeps it small whatever the backend: no vision tower on the GPU, and checkpointed layers.

    `train.py` does the first only for its `hf` backend, and with `unsloth` it does not checkpoint under a loaded adapter.
    """
    offloaded = offload_visual(model, "hf")
    model = attach_lora(model, cfg, backend=backend, resume_adapter=resume_adapter)
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    checkpointed = any(getattr(module, "gradient_checkpointing", False) for module in base.modules())
    return model, {"visual_offloaded_to_cpu": offloaded, "gradient_checkpointing": checkpointed}


def run_training(cfg: dict[str, Any], args: argparse.Namespace, rows: list[dict[str, Any]]) -> dict[str, Any]:
    backend = choose_backend(args.backend)
    if backend == "unsloth":
        import unsloth  # noqa: F401  (patches transformers, so it has to be imported first)
    import torch

    if not torch.cuda.is_available():
        raise TrainError("training needs a CUDA GPU; use --smoke-local to check the data path without one")
    if torch.cuda.get_device_capability(0)[0] < 8:
        raise TrainError("this trainer needs a GPU with BF16, such as an L4")
    tokenizer = load_tokenizer(args.tokenizer_path)
    data = prepare_pairs(tokenizer, rows, cfg["max_length"])
    torch.manual_seed(cfg["seed"])
    model = load_base_model(backend, torch.bfloat16, cfg)
    fla_kernel = fla_kernel_report(model)
    if not fla_kernel["fast_path_active"]:
        print("warning: DeltaNet runs without the fla kernel, which is correct but much slower", file=sys.stderr)
    model, memory = prepare_model(model, cfg, backend, args.resume_adapter)
    started = time.monotonic()
    state = train_pairs(
        model, data.pairs, cfg, device=torch.device("cuda", 0), pad_token_id=tokenizer.pad_token_id, objective=args.objective,
        beta=args.beta, orpo_weight=args.orpo_weight, reference=args.reference, max_steps=args.max_steps, amp_dtype=torch.bfloat16,
        report=lambda line: print(line, flush=True),
    )
    return {
        "mode": f"gpu_lora_{args.objective}", "backend": backend, "gpu": torch.cuda.get_device_name(0), "data": data.report(),
        "resumed_from": str(args.resume_adapter) if args.resume_adapter else None, "fla_kernel": fla_kernel, **memory,
        "optimizer_steps": state.step, "max_length_used": state.limits.max_length,
        "max_batch_size_used": state.limits.max_batch_size, "max_tokens_per_batch_used": state.limits.max_tokens_per_batch,
        "gradient_accumulation_steps_used": state.gradient_accumulation_steps, "oom_fallbacks": state.oom_fallbacks,
        "pairs_dropped_by_oom_fallback": state.dropped_by_oom_fallback, "tokens_processed": state.tokens,
        "wall_seconds": round(time.monotonic() - started, 1), "peak_vram_mib": torch.cuda.max_memory_allocated() // 2**20,
        "history": state.history, "adapter": save_adapter(model, args.out_dir / "adapter"),
    }


def run_smoke(cfg: dict[str, Any], args: argparse.Namespace, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Everything up to loading weights: both sides, their masks and shared prompt, the batches, and the schedule."""
    if not args.tokenizer_path:
        raise TrainError("--smoke-local needs --tokenizer-path or SVMINI_TOKENIZER_PATH")
    data = prepare_pairs(load_tokenizer(args.tokenizer_path), rows, cfg["max_length"])
    limits = next(memory_ladder(cfg))
    batches = pair_batches(data.pairs, limits)
    passes = [part for batch in batches for part in forward_passes([side for p in batch for side in (p.chosen, p.rejected)], limits)]
    steps = cfg["epochs"] * math.ceil(len(batches) / cfg["gradient_accumulation_steps"])
    steps = steps if args.max_steps is None else min(steps, args.max_steps)
    return {
        "mode": "local_smoke_no_weights", "data": data.report(), "batches": len(batches), "forward_passes": len(passes),
        "largest_forward_pass_tokens": max(len(part) * max(len(side.input_ids) for side in part) for part in passes),
        "planned_optimizer_steps": steps,
        "planned_lr": [learning_rate(step, steps, cfg["lr"], cfg["warmup_ratio"]) for step in range(min(steps, 20))],
    }


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs-file", type=Path, required=True, help="round_k_dpo_pairs.jsonl")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--objective", choices=OBJECTIVES, default="dpo")
    parser.add_argument("--beta", type=float, default=0.1, help="DPO: how closely the policy keeps to the reference")
    parser.add_argument("--orpo-weight", type=float, default=0.1, help="ORPO: weight of the odds ratio beside the NLL")
    parser.add_argument("--reference", choices=REFERENCES, default="start", help="DPO: the adapter at the start, or no adapter at all")
    parser.add_argument("--resume-adapter", type=Path, help="start from these LoRA weights, as a rule those of the last round")
    parser.add_argument("--backend", choices=("hf", "unsloth", "auto"), default="hf", help="auto uses unsloth if installed")
    parser.add_argument("--max-steps", type=int, help="stop after this many optimizer steps")
    parser.add_argument("--epochs", type=int, help="override the config")
    parser.add_argument("--lr", type=float, default=DPO_LR, help="default: %(default)s. That of the config is for SFT and not used")
    parser.add_argument("--max-length", type=int, help="override the config; longer pairs are dropped")
    parser.add_argument("--tokenizer-path", default=os.environ.get("SVMINI_TOKENIZER_PATH"), help="local tokenizer directory")
    parser.add_argument("--smoke-local", action="store_true", help="check the data path without loading weights")
    parser.set_defaults(thinking_mode=None)  # the answers of a pair are bare terms
    args = parser.parse_args(argv)
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be at least 1")
    if args.beta <= 0 or args.orpo_weight <= 0:
        parser.error("--beta and --orpo-weight must be positive")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        cfg = apply_overrides(load_config(args.config), args)
        rows = load_pairs(args.pairs_file)
        result = run_smoke(cfg, args, rows) if args.smoke_local else run_training(cfg, args, rows)
    except (TrainError, ValueError, OSError) as error:
        print(f"passed: false\nerror: {error}", file=sys.stderr)
        return 1
    result |= {
        "schema_version": "svmini.dpo_run.v1", "svmini_version": __version__,
        "completed_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "objective": args.objective, "beta": args.beta if args.objective == "dpo" else None,
        "orpo_weight": args.orpo_weight if args.objective == "orpo" else None,
        "reference": args.reference if args.objective == "dpo" else None, "config": cfg,
        "pairs_file_sha256": sha256_file(args.pairs_file), "passed": True,
    }
    write_json(args.out_dir / REPORT, result)
    data = result["data"]
    print(
        f"passed: true\nmode: {result['mode']}\npairs: {data['pairs_kept']} kept, {data['pairs_dropped_overlong']} dropped as overlong\n"
        f"report: {args.out_dir / REPORT}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
