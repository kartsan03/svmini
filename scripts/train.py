"""LoRA SFT for SVMini-4B on Qwen/Qwen3.5-4B.

    python3 scripts/train.py --config configs/sft_s2.json --train-file train.jsonl --out-dir runs/s2

Training data is JSONL with one `{"messages": [...]}` conversation per line. Before any weights are
loaded, the label mask of every example is decoded and compared with the expected answers. One bad
turn stops the run. Examples over the length limit are dropped and counted, never truncated.

`--smoke-local` runs the same data path (tokenize, verify, batch, plan) and stops before loading
weights, so it needs only the tokenizer files.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator, Sequence
from contextlib import nullcontext, suppress
from dataclasses import asdict, dataclass, field
import datetime as dt
import gc
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from svmini import __version__  # noqa: E402
from svmini.constants import (  # noqa: E402
    BASE_MODEL_ID,
    BASE_MODEL_REVISION,
    DEFAULT_MAX_LENGTH,
    OOM_FALLBACK_LENGTHS,
)
from svmini.lora import (  # noqa: E402
    V2_FULL,
    build_lora_config,
    verify_adapter_keys,
    verify_adapter_safetensors,
)
from svmini.masking import (  # noqa: E402
    IGNORE_INDEX,
    THINKING_MODES,
    MaskingError,
    TokenizedConversation,
    build_length_bucketed_batches,
    resolve_thinking_mode,
    tokenize_conversation,
    verify_conversation_mask,
)

CONFIG_KEYS = {
    "config_id", "base_model_id", "base_model_revision", "trust_remote_code", "seed", "thinking_mode",
    "r", "alpha", "lora_dropout", "target_modules", "exclude_modules",
    "max_length", "oom_fallback_lengths", "drop_overlong_never_truncate_proofs",
    "lr", "lr_schedule", "warmup_ratio", "weight_decay", "epochs", "max_grad_norm",
    "max_tokens_per_batch", "max_batch_size", "gradient_accumulation_steps", "gradient_checkpointing",
    "checkpoint_minutes", "merge_dtype",
}  # fmt: skip

# The only config that may name a LoRA profile. Every other run has the full layout.
ABLATION_CONFIG_ID = "s1b_v1_mask_fix"

LM_HEAD_CHUNK_SIZE = 256  # predictions per call of the LM head; their FP32 logits take 243 MiB

Batch = dict[str, list[list[int]]]


class TrainError(RuntimeError):
    """Training must not start or continue."""


def sha256_file(path: Path) -> str:
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


# --- configuration ---------------------------------------------------------------------------------


def load_config(path: Path) -> dict[str, Any]:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    allowed = CONFIG_KEYS | ({"lora_profile"} if cfg.get("config_id") == ABLATION_CONFIG_ID else set())
    if not CONFIG_KEYS <= cfg.keys() <= allowed:
        raise TrainError(
            f"{path.name}: missing keys {sorted(CONFIG_KEYS - cfg.keys())}, unknown keys {sorted(cfg.keys() - allowed)}"
        )
    cfg.setdefault("lora_profile", V2_FULL)
    pinned = {
        "base_model_id": BASE_MODEL_ID,
        "base_model_revision": BASE_MODEL_REVISION,
        "trust_remote_code": False,
        "drop_overlong_never_truncate_proofs": True,
        "lr_schedule": "cosine",
        "gradient_checkpointing": True,
        "oom_fallback_lengths": list(OOM_FALLBACK_LENGTHS),
        "merge_dtype": "float32",
    }
    for key, expected in pinned.items():
        if cfg[key] != expected:
            raise TrainError(f"{path.name}: {key} must be {expected!r}, got {cfg[key]!r}")
    lora_config(cfg)
    return cfg


def lora_config(cfg: dict[str, Any]) -> Any:
    return build_lora_config(
        profile=cfg.get("lora_profile", V2_FULL),
        r=cfg["r"],
        lora_alpha=cfg["alpha"],
        lora_dropout=cfg["lora_dropout"],
        target_modules=cfg["target_modules"],
        exclude_modules=cfg["exclude_modules"],
    )


def apply_overrides(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    overrides = {
        "lr": args.lr,
        "epochs": args.epochs,
        "max_length": args.max_length,
        "thinking_mode": args.thinking_mode,
    }
    cfg = cfg | {key: value for key, value in overrides.items() if value is not None}
    if cfg["thinking_mode"] not in THINKING_MODES:
        raise TrainError(f"thinking_mode must be one of {THINKING_MODES}")
    if not 0 < cfg["max_length"] <= DEFAULT_MAX_LENGTH:
        raise TrainError(f"max_length must be in 1..{DEFAULT_MAX_LENGTH}")
    if not cfg["lr"] > 0 or cfg["epochs"] < 1:
        raise TrainError("lr must be positive and epochs at least 1")
    if cfg["max_tokens_per_batch"] < cfg["max_length"]:
        raise TrainError("max_tokens_per_batch must be at least max_length")
    return cfg


# --- data ------------------------------------------------------------------------------------------


def load_conversations(path: Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            row.setdefault("id", f"line-{number}")
            if not isinstance(row.get("messages"), list):
                raise TrainError(f"line {number}: no messages list")
            # Optional provenance fields. If a row carries them, they must allow training.
            if row.get("split", "train") != "train":
                raise TrainError(f"line {number}: split is {row['split']!r}, refusing to train on held-out data")
            if row.get("verified", True) is not True:
                raise TrainError(f"line {number}: row is marked as not verified")
            if row.get("rights", {}).get("training_allowed", True) is not True:
                raise TrainError(f"line {number}: training is not allowed for this row")
            rows.append(row)
    if not rows:
        raise TrainError(f"{path.name} has no conversations")
    return rows


@dataclass
class PreparedData:
    examples: list[TokenizedConversation] = field(default_factory=list)
    dropped_overlong_ids: list[str] = field(default_factory=list)
    assistant_turns: int = 0
    mask_verified_turns: int = 0
    reasoning_examples_in_none_mode: int = 0

    def report(self) -> dict[str, Any]:
        return {
            "examples_total": len(self.examples) + len(self.dropped_overlong_ids),
            "examples_kept": len(self.examples),
            "examples_mask_verified": len(self.examples),
            "examples_dropped_overlong": len(self.dropped_overlong_ids),
            "dropped_overlong_ids": self.dropped_overlong_ids,
            "drop_overlong_never_truncate_proofs": True,
            "assistant_turns": self.assistant_turns,
            "mask_verified_turns": self.mask_verified_turns,
            "reasoning_examples_in_none_mode": self.reasoning_examples_in_none_mode,
            "tokens": sum(len(example.input_ids) for example in self.examples),
            "supervised_tokens": sum(count_supervised(example.labels) for example in self.examples),
        }


def count_supervised(labels: Sequence[int]) -> int:
    return sum(label != IGNORE_INDEX for label in labels)


def prepare_examples(
    tokenizer: Any, rows: Sequence[dict[str, Any]], *, max_length: int, thinking_mode: str
) -> PreparedData:
    """Tokenize all rows and verify every mask. Raises if a single turn fails."""
    data = PreparedData()
    failures = []
    for row in rows:
        messages = row["messages"]
        try:
            example = tokenize_conversation(
                tokenizer, messages, max_length=max_length, thinking_mode=thinking_mode, verify=False
            )
            if example is None:
                data.dropped_overlong_ids.append(row["id"])
                continue
            result = verify_conversation_mask(
                tokenizer, messages, example.input_ids, example.labels, thinking_mode=thinking_mode
            )
        except MaskingError as error:
            failures.append(f"{row['id']}: {error}")
            continue
        if not result.passed:
            failures.append(f"{row['id']}: {'; '.join(result.errors)}")
            continue
        data.examples.append(example)
        data.assistant_turns += result.assistant_turns
        data.mask_verified_turns += result.verified_turns
        data.reasoning_examples_in_none_mode += (
            thinking_mode == "none" and resolve_thinking_mode(messages, "auto") == "think"
        )
    if failures:
        shown = "\n  ".join(failures[:5])
        raise TrainError(f"label mask failed on {len(failures)} of {len(rows)} conversations:\n  {shown}")
    if not data.examples:
        raise TrainError(f"every conversation is longer than max_length={max_length}")
    if data.reasoning_examples_in_none_mode:
        print(
            f"warning: {data.reasoning_examples_in_none_mode} examples contain reasoning but thinking_mode is 'none'; "
            "the no-think prompt never leads into a non-empty think block",
            file=sys.stderr,
        )
    return data


def load_tokenizer(path: str | None) -> Any:
    from transformers import AutoTokenizer

    if path:
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    else:
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, revision=BASE_MODEL_REVISION, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        raise TrainError("tokenizer has no pad token")
    return tokenizer


# --- schedule --------------------------------------------------------------------------------------


def learning_rate(step: int, total_steps: int, base_lr: float, warmup_ratio: float) -> float:
    """Linear warmup over the first `warmup_ratio` of steps, then cosine decay towards zero."""
    warmup = max(1, math.ceil(total_steps * warmup_ratio))
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return base_lr * 0.5 * (1 + math.cos(math.pi * progress))


def windows(batches: Sequence[Batch], size: int) -> Iterator[Sequence[Batch]]:
    for start in range(0, len(batches), size):
        yield batches[start : start + size]


# --- training loop ---------------------------------------------------------------------------------


def supervised_loss_sum(model: Any, batch: Batch, device: Any, *, chunk_size: int = LM_HEAD_CHUNK_SIZE) -> Any:
    """Summed cross entropy over supervised tokens.

    The LM head runs only where a supervised token is predicted, `chunk_size` predictions at a time over the whole
    batch. With a vocabulary of 248k, logits for a full 6144-token prompt would take several gigabytes on their own.

    Slicing alone saves nothing in training, because autograd keeps the log-probabilities of every slice until the
    backward pass. So each slice is checkpointed: its logits are freed at once and computed again when needed.
    """
    import torch
    from torch.utils.checkpoint import checkpoint

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    input_ids = torch.tensor(batch["input_ids"], device=device)
    attention_mask = torch.tensor(batch["attention_mask"], device=device)
    targets = torch.tensor(batch["labels"], device=device)[:, 1:]
    positions = (targets != IGNORE_INDEX).nonzero(as_tuple=True)  # rows and columns, so padding never reaches the head
    hidden = base.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state

    def chunk_loss(states: Any, wanted: Any) -> Any:
        return torch.nn.functional.cross_entropy(base.lm_head(states).float(), wanted, reduction="sum")

    chunks = zip(hidden[positions].split(chunk_size), targets[positions].split(chunk_size), strict=True)
    # The head has no dropout, so there is no random state to restore.
    return sum(checkpoint(chunk_loss, *chunk, use_reentrant=False, preserve_rng_state=False) for chunk in chunks)


@dataclass(frozen=True)
class BatchLimits:
    max_length: int
    max_tokens_per_batch: int
    max_batch_size: int


def memory_ladder(cfg: dict[str, Any]) -> Iterator[BatchLimits]:
    """The configured limits, then smaller ones to try when memory runs out.

    Batches shrink first, down to one conversation, which costs time and no data. Only then does the length limit fall,
    which drops the longest proofs.
    """
    length, tokens, size = cfg["max_length"], cfg["max_tokens_per_batch"], cfg["max_batch_size"]
    yield BatchLimits(length, tokens, size)
    while size > 1:
        size //= 2
        tokens = max(length, tokens // 2) if size > 1 else length  # one conversation of full length always fits the budget
        yield BatchLimits(length, tokens, size)
    for shorter in cfg["oom_fallback_lengths"]:
        if shorter < length:
            yield BatchLimits(shorter, shorter, 1)


def worst_batches(batches: Sequence[Batch]) -> list[Batch]:
    """The batches with the most tokens including padding, the longest row, and the most supervised tokens."""
    measures: tuple[Callable[[Batch], int], ...] = (
        lambda batch: len(batch["input_ids"]) * len(batch["input_ids"][0]),
        lambda batch: len(batch["input_ids"][0]),
        lambda batch: sum(map(count_supervised, batch["labels"])),
    )
    return list({id(batch): batch for batch in (max(batches, key=measure) for measure in measures)}.values())


@dataclass
class TrainState:
    step: int = 0
    epoch: int = 0
    tokens: int = 0
    max_length: int = 0
    max_tokens_per_batch: int = 0
    max_batch_size: int = 0
    gradient_accumulation_steps: int = 0
    dropped_by_oom_fallback: int = 0
    oom_fallbacks: list[dict[str, int]] = field(default_factory=list)
    loss_history: list[dict[str, float]] = field(default_factory=list)


def train_loop(
    model: Any,
    examples: Sequence[TokenizedConversation],
    cfg: dict[str, Any],
    *,
    device: Any,
    pad_token_id: int,
    max_steps: int | None = None,
    amp_dtype: Any = None,
    lm_head_chunk_size: int = LM_HEAD_CHUNK_SIZE,
    on_step: Callable[[TrainState], None] = lambda state: None,
    on_epoch: Callable[[TrainState], None] = lambda state: None,
) -> TrainState:
    """Optimize the trainable parameters of `model`.

    If memory runs out before the first update, the next limits of `memory_ladder` are tried. After that it is an error:
    a restart would train some examples twice, on a learning rate schedule that no longer fits.
    """
    import torch

    parameters = [p for p in model.parameters() if p.requires_grad]

    def loss_sum(batch: Batch) -> Any:
        with torch.autocast("cuda", dtype=amp_dtype) if amp_dtype else nullcontext():
            return supervised_loss_sum(model, batch, device, chunk_size=lm_head_chunk_size)

    def make_batches(kept: Sequence[TokenizedConversation], limits: BatchLimits) -> list[Batch]:
        return build_length_bucketed_batches(kept, limits.max_tokens_per_batch, limits.max_batch_size, pad_token_id)

    def probe(batches: Sequence[Batch]) -> None:
        """Run the worst batches with as much memory taken as in the middle of training. Nothing is updated."""
        moments = [torch.zeros_like(p) for p in parameters for _ in range(2)]  # AdamW allocates its own at the first update
        for p in parameters:
            p.grad = torch.zeros_like(p)
        for batch in worst_batches(batches):
            loss_sum(batch).backward()
        del moments

    def run(kept: list[TokenizedConversation], limits: BatchLimits, state: TrainState) -> None:
        optimizer = torch.optim.AdamW(parameters, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
        batches = make_batches(kept, limits)
        probe(batches)
        optimizer.zero_grad(set_to_none=True)

        accumulate = state.gradient_accumulation_steps
        total_steps = cfg["epochs"] * math.ceil(len(batches) / accumulate)
        if max_steps is not None:
            total_steps = min(total_steps, max_steps)
        print(
            f"memory probe passed: max_length {limits.max_length}, max_batch_size {limits.max_batch_size}, "
            f"max_tokens_per_batch {limits.max_tokens_per_batch}, gradient_accumulation_steps {accumulate}, "
            f"{len(kept) * accumulate / len(batches):.1f} examples per step",
            flush=True,
        )
        while state.epoch < cfg["epochs"]:
            rng = random.Random(f"{cfg['seed']}-{state.epoch}")
            batches = make_batches(rng.sample(kept, len(kept)), limits)
            rng.shuffle(batches)
            for window in windows(batches, accumulate):
                if state.step >= total_steps:
                    return
                supervised = sum(count_supervised(row) for batch in window for row in batch["labels"])
                window_loss = 0.0
                for batch in window:
                    loss = loss_sum(batch) / supervised
                    value = float(loss.detach())
                    if not math.isfinite(value):
                        raise TrainError(f"non-finite loss at step {state.step}")
                    scaler.scale(loss).backward()
                    window_loss += value
                    state.tokens += sum(map(sum, batch["attention_mask"]))
                lr = learning_rate(state.step, total_steps, cfg["lr"], cfg["warmup_ratio"])
                for group in optimizer.param_groups:
                    group["lr"] = lr
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(parameters, cfg["max_grad_norm"])
                state.step += 1  # counted first, because an update that runs out of memory may have changed some weights
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                state.loss_history.append({"step": state.step, "loss": round(window_loss, 6), "lr": lr})
                if state.step == 1 or state.step % 10 == 0 or state.step == total_steps:
                    print(
                        f"step {state.step}/{total_steps} epoch {state.epoch + 1} loss {window_loss:.4f} "
                        f"lr {lr:.2e} tokens {state.tokens}",
                        flush=True,
                    )
                on_step(state)
            state.epoch += 1
            on_epoch(state)

    model.train()
    # Token budgets leave most batches with fewer rows than allowed, so the examples per update follow from the number of
    # batches and not from `max_batch_size`.
    planned = make_batches(examples, next(memory_ladder(cfg)))
    examples_per_step = cfg["gradient_accumulation_steps"] * len(examples) / len(planned)
    failed: list[dict[str, int]] = []
    for limits in memory_ladder(cfg):
        kept = [example for example in examples if len(example.input_ids) <= limits.max_length]
        if not kept:
            break
        state = TrainState(
            **asdict(limits),
            gradient_accumulation_steps=max(1, round(examples_per_step * len(make_batches(kept, limits)) / len(kept))),
            dropped_by_oom_fallback=len(examples) - len(kept),
            oom_fallbacks=failed,
        )
        try:
            run(kept, limits, state)
            return state
        except torch.OutOfMemoryError as error:
            if state.step > 0:
                raise TrainError(
                    f"out of memory in epoch {state.epoch + 1}, after update {state.step} had started, although the memory probe passed. "
                    "The run is not restarted. Lower max_batch_size and max_tokens_per_batch in the config and start again"
                ) from error
            failed.append(asdict(limits))
            print(f"out of memory before the first update with {asdict(limits)}", file=sys.stderr, flush=True)
        # Outside the except block, so that the traceback no longer keeps tensors of the failed step alive.
        for p in parameters:
            p.grad = None
        gc.collect()
        torch.cuda.empty_cache()
    raise TrainError(f"out of memory at every setting: {failed}")


# --- model -----------------------------------------------------------------------------------------


def choose_backend(requested: str) -> str:
    if requested != "auto":
        return requested
    return "unsloth" if importlib.util.find_spec("unsloth") else "hf"


def load_base_model(backend: str, dtype: Any, cfg: dict[str, Any]) -> Any:
    if backend == "unsloth":
        from unsloth import FastModel

        model, _ = FastModel.from_pretrained(
            BASE_MODEL_ID,
            revision=BASE_MODEL_REVISION,
            use_exact_model_name=True,  # do not switch to a mirror, the revision is pinned
            max_seq_length=cfg["max_length"],
            dtype=dtype,
            load_in_4bit=False,
            trust_remote_code=False,
        )
        return model
    from transformers import AutoModelForImageTextToText

    return AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL_ID,
        revision=BASE_MODEL_REVISION,
        dtype=dtype,
        attn_implementation="sdpa",
        device_map={"": 0},
        trust_remote_code=False,
    )


def offload_visual(model: Any, backend: str) -> bool:
    """Move the frozen vision tower to the CPU. Text-only batches never run it, and it holds 636 MiB of GPU memory."""
    import torch

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if backend != "hf" or not hasattr(base, "model") or not hasattr(base.model, "visual"):
        return False
    base.model.visual.to("cpu")
    gc.collect()
    torch.cuda.empty_cache()
    return True


def implementation_module(function: Any, package: str) -> str | None:
    """Name of the module in `package` that `function` hands its work to, or None if it never leaves for `package`.

    transformers picks a kernel when it is imported and keeps the choice in the closure of a wrapper. The name of the
    wrapper is the same either way, so an installed package or an existing attribute proves nothing.
    """
    pending, seen = [function], set()
    while pending:
        item = pending.pop()
        if not callable(item) or id(item) in seen:
            continue
        seen.add(id(item))
        module = getattr(item, "__module__", None) or ""
        if module.partition(".")[0] == package:
            return module
        pending.append(getattr(item, "forward", None))  # the `kernels` library turns functions into modules
        for cell in getattr(item, "__closure__", None) or ():
            with suppress(ValueError):  # an empty cell
                pending.append(cell.cell_contents)
    return None


def fla_kernel_report(model: Any) -> dict[str, Any]:
    """Whether the DeltaNet layers of `model` really run the kernel of flash-linear-attention."""
    try:
        version = importlib.metadata.version("flash-linear-attention")
    except importlib.metadata.PackageNotFoundError:
        version = None
    layer = next((module for module in model.modules() if hasattr(module, "in_proj_qkv")), None)
    # Older transformers versions keep the function on the layer, newer ones wrap it in the module of the model.
    found = [
        implementation_module(getattr(owner, name, None), "fla")
        for owner in (layer, sys.modules.get(type(layer).__module__))
        for name in ("chunk_gated_delta_rule", "torch_chunk_gated_delta_rule")
    ]
    implementation = next(filter(None, found), None)
    return {
        "fla_installed": importlib.util.find_spec("fla") is not None,
        "fla_version": version,
        "chunk_gated_delta_rule": implementation or "torch reference implementation",
        "fast_path_active": implementation is not None,
    }


def attach_lora(model: Any, cfg: dict[str, Any], *, backend: str = "hf", resume_adapter: Path | None = None) -> Any:
    """Add trainable LoRA weights and check that they cover exactly the modules of the profile, 248 in the full layout."""
    from peft import PeftModel, get_peft_model

    profile = cfg.get("lora_profile", V2_FULL)
    for name, param in model.named_parameters():
        if "visual" in name or "mtp" in name:
            param.requires_grad = False
    if backend == "hf":
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    if resume_adapter:
        verify_adapter_safetensors(resume_adapter, profile).raise_if_failed()
        model = PeftModel.from_pretrained(model, str(resume_adapter), is_trainable=True)
    elif backend == "unsloth":
        from unsloth import FastModel

        model = FastModel.get_peft_model(
            model,
            r=cfg["r"],
            lora_alpha=cfg["alpha"],
            lora_dropout=cfg["lora_dropout"],
            target_modules=cfg["target_modules"],
            exclude_modules=cfg["exclude_modules"],
            finetune_vision_layers=False,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=cfg["seed"],
        )
    else:
        model = get_peft_model(model, lora_config(cfg))
    verify_adapter_keys((name for name, p in model.named_parameters() if p.requires_grad), profile).raise_if_failed()
    return model


def save_adapter(model: Any, destination: Path, profile: str = V2_FULL) -> dict[str, Any]:
    """Save the adapter and verify the file that was written."""
    untrained = [name for name, p in model.named_parameters() if ".lora_B." in name and not p.detach().any()]
    if untrained:
        raise TrainError(f"{len(untrained)} LoRA modules never received an update, e.g. {untrained[0]}")
    model.save_pretrained(str(destination), safe_serialization=True)
    result = verify_adapter_safetensors(destination, profile).raise_if_failed()
    return {
        "path": str(destination),
        "sha256": sha256_file(destination / "adapter_model.safetensors"),
        "lora_pairs": result.pair_count,
        "lora_tensors": result.tensor_count,
    }


def run_training(cfg: dict[str, Any], args: argparse.Namespace, rows: list[dict[str, Any]]) -> dict[str, Any]:
    backend = choose_backend(args.backend)
    if backend == "unsloth":
        import unsloth  # noqa: F401  (patches transformers, so it has to be imported first)
    import torch
    import transformers

    if not torch.cuda.is_available():
        raise TrainError("training needs a CUDA GPU; use --smoke-local to check the data path without one")
    data = prepare_examples(
        tokenizer := load_tokenizer(args.tokenizer_path),
        rows,
        max_length=cfg["max_length"],
        thinking_mode=cfg["thinking_mode"],
    )
    print(json.dumps({key: value for key, value in data.report().items() if key != "dropped_overlong_ids"}), flush=True)

    torch.manual_seed(cfg["seed"])
    # T4 (compute capability 7.5) only emulates BF16, so it trains in FP16 with loss scaling.
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    model = load_base_model(backend, dtype, cfg)
    vram_before_offload = torch.cuda.memory_allocated() // 2**20
    visual_offloaded = offload_visual(model, backend)
    vram_after_offload = torch.cuda.memory_allocated() // 2**20
    fla_kernel = fla_kernel_report(model)
    print(json.dumps({"fla_kernel": fla_kernel, "vram_after_offload_mib": vram_after_offload}), flush=True)
    if not fla_kernel["fast_path_active"]:
        print("warning: DeltaNet runs without the fla kernel, which is correct but much slower", file=sys.stderr)
    model = attach_lora(model, cfg, backend=backend, resume_adapter=args.resume_adapter)

    started = last_checkpoint = time.monotonic()
    checkpoints = []

    def checkpoint(state: TrainState, name: str) -> None:
        nonlocal last_checkpoint
        saved = save_adapter(model, args.out_dir / name, cfg["lora_profile"])
        checkpoints.append({"step": state.step, "finished_epochs": state.epoch} | saved)
        last_checkpoint = time.monotonic()

    def checkpoint_if_due(state: TrainState) -> None:
        if time.monotonic() - last_checkpoint >= cfg["checkpoint_minutes"] * 60:
            # In FP16 on T4, GradScaler may skip step 1 while backing off its initial scale; defer the periodic save until an update lands.
            if any(".lora_B." in name and not p.detach().any() for name, p in model.named_parameters()):
                return
            checkpoint(state, f"checkpoint-{state.step}")

    state = train_loop(
        model,
        data.examples,
        cfg,
        device=torch.device("cuda", 0),
        pad_token_id=tokenizer.pad_token_id,
        max_steps=args.max_steps,
        amp_dtype=dtype,
        lm_head_chunk_size=args.lm_head_chunk_size,
        on_step=checkpoint_if_due,
        on_epoch=lambda state: checkpoint(state, f"checkpoint-epoch-{state.epoch}"),
    )
    seconds = time.monotonic() - started
    return {
        "mode": "gpu_lora_sft",
        "backend": backend,
        "fast_kernels": {name: importlib.util.find_spec(name) is not None for name in ("fla", "causal_conv1d")},
        "fla_kernel": fla_kernel,
        "visual_offloaded_to_cpu": visual_offloaded,
        "vram_before_offload_mib": vram_before_offload,
        "vram_after_offload_mib": vram_after_offload,
        "lm_head_chunk_size": args.lm_head_chunk_size,
        "gpu": torch.cuda.get_device_name(0),
        "precision": str(dtype).removeprefix("torch."),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
        "data": data.report(),
        "resumed_from": str(args.resume_adapter) if args.resume_adapter else None,
        "optimizer_steps": state.step,
        "max_length_used": state.max_length,
        "max_tokens_per_batch_used": state.max_tokens_per_batch,
        "max_batch_size_used": state.max_batch_size,
        "gradient_accumulation_steps_used": state.gradient_accumulation_steps,
        "oom_fallbacks": state.oom_fallbacks,
        "examples_dropped_by_oom_fallback": state.dropped_by_oom_fallback,
        "tokens_processed": state.tokens,
        "tokens_per_second": round(state.tokens / seconds, 1),
        "wall_seconds": round(seconds, 1),
        "peak_vram_mib": torch.cuda.max_memory_allocated() // 2**20,
        "loss_history": state.loss_history,
        "checkpoints": checkpoints,
        "adapter": save_adapter(model, args.out_dir / "adapter", cfg["lora_profile"]),
    }


def run_smoke(cfg: dict[str, Any], args: argparse.Namespace, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Everything up to loading weights: tokenize, verify every mask, build batches, plan the schedule."""
    if not args.tokenizer_path:
        raise TrainError("--smoke-local needs --tokenizer-path or SVMINI_TOKENIZER_PATH")
    tokenizer = load_tokenizer(args.tokenizer_path)
    data = prepare_examples(tokenizer, rows, max_length=cfg["max_length"], thinking_mode=cfg["thinking_mode"])
    batches = build_length_bucketed_batches(
        data.examples, cfg["max_tokens_per_batch"], cfg["max_batch_size"], tokenizer.pad_token_id
    )
    steps = cfg["epochs"] * math.ceil(len(batches) / cfg["gradient_accumulation_steps"])
    steps = steps if args.max_steps is None else min(steps, args.max_steps)
    return {
        "mode": "local_smoke_no_weights",
        "data": data.report(),
        "batches": len(batches),
        "padded_tokens": sum(len(b["input_ids"]) * len(b["input_ids"][0]) for b in batches),
        "planned_optimizer_steps": steps,
        "planned_lr": [learning_rate(step, steps, cfg["lr"], cfg["warmup_ratio"]) for step in range(min(steps, 20))],
    }


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--train-file", type=Path, required=True, help="JSONL with one conversation per line")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--thinking-mode", choices=THINKING_MODES, help="override the config")
    parser.add_argument("--backend", choices=("hf", "unsloth", "auto"), default="hf", help="auto uses unsloth if installed")
    parser.add_argument("--resume-adapter", type=Path, help="start from these LoRA weights with a fresh optimizer and schedule")
    parser.add_argument("--max-steps", type=int, help="stop after this many optimizer steps")
    parser.add_argument("--epochs", type=int, help="override the config")
    parser.add_argument("--lr", type=float, help="override the config")
    parser.add_argument("--max-length", type=int, help="override the config; longer examples are dropped")
    parser.add_argument(
        "--lm-head-chunk-size", type=int, default=LM_HEAD_CHUNK_SIZE, help="predictions per LM head call (default: %(default)s)"
    )
    parser.add_argument("--tokenizer-path", default=os.environ.get("SVMINI_TOKENIZER_PATH"), help="local tokenizer directory")
    parser.add_argument("--smoke-local", action="store_true", help="check the data path without loading weights")
    args = parser.parse_args(argv)
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be at least 1")
    if args.lm_head_chunk_size < 1:
        parser.error("--lm-head-chunk-size must be at least 1")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        cfg = apply_overrides(load_config(args.config), args)
        rows = load_conversations(args.train_file)
        report = run_smoke(cfg, args, rows) if args.smoke_local else run_training(cfg, args, rows)
    except (TrainError, ValueError, OSError) as error:
        print(f"passed: false\nerror: {error}", file=sys.stderr)
        return 1
    report |= {
        "schema_version": "svmini.train_run.v2",
        "svmini_version": __version__,
        "completed_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config": cfg,
        "train_file_sha256": sha256_file(args.train_file),
        "passed": True,
    }
    path = args.out_dir / ("train-smoke-report.json" if args.smoke_local else "train-report.json")
    write_json(path, report)
    data = report["data"]
    print(
        f"passed: true\nmode: {report['mode']}\n"
        f"mask verified: {data['mask_verified_turns']}/{data['assistant_turns']} turns "
        f"in {data['examples_kept']} examples, {data['examples_dropped_overlong']} dropped as overlong\n"
        f"report: {path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
