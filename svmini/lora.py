"""LoRA layout for Qwen3.5-4B and checks that an adapter really covers it.

The base model has 24 gated DeltaNet layers and 8 full-attention layers. Targeting only the usual
attention and MLP names leaves the DeltaNet mixers, three quarters of all mixers, without LoRA.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import json
from pathlib import Path
import re
import struct
from typing import Any

from svmini.constants import (
    DELTANET_LAYERS,
    DELTANET_PROJECTIONS,
    EXPECTED_LORA_PAIR_COUNT,
    FULL_ATTENTION_LAYERS,
    FULL_ATTENTION_PROJECTIONS,
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_EXCLUDE_MODULES,
    LORA_R,
    LORA_TARGET_MODULES,
    MLP_PROJECTIONS,
    NUM_LAYERS,
)

ADAPTER_WEIGHTS = "adapter_model.safetensors"
ADAPTER_CONFIG = "adapter_config.json"
FORBIDDEN_PARTS = ("visual", "mtp")

_LORA_KEY = re.compile(r"(?:base_model\.model\.)?(?P<module>.+)\.lora_(?P<side>[AB])(?:\.default)?\.weight")


@dataclass(frozen=True)
class AdapterVerificationResult:
    passed: bool
    pair_count: int
    tensor_count: int
    errors: tuple[str, ...]

    def raise_if_failed(self) -> "AdapterVerificationResult":
        if not self.passed:
            raise ValueError("adapter verification failed: " + "; ".join(self.errors))
        return self


def build_lora_config(
    *,
    r: int = LORA_R,
    lora_alpha: int = LORA_ALPHA,
    lora_dropout: float = LORA_DROPOUT,
    target_modules: Iterable[str] = LORA_TARGET_MODULES,
    exclude_modules: str = LORA_EXCLUDE_MODULES,
) -> Any:
    """Return a `peft.LoraConfig`, or the same settings as a dict if peft is not installed.

    Arguments exist so that values read from a config file are checked here. Any deviation from
    the pinned layout raises ValueError.
    """
    target_modules = list(target_modules)
    if len(target_modules) != len(LORA_TARGET_MODULES) or set(target_modules) != set(LORA_TARGET_MODULES):
        raise ValueError(f"target_modules must be exactly {sorted(LORA_TARGET_MODULES)}, got {sorted(target_modules)}")
    pinned = {
        "r": (r, LORA_R),
        "lora_alpha": (lora_alpha, LORA_ALPHA),
        "lora_dropout": (lora_dropout, LORA_DROPOUT),
        "exclude_modules": (exclude_modules, LORA_EXCLUDE_MODULES),
    }
    for name, (value, expected) in pinned.items():
        if value != expected:
            raise ValueError(f"{name} must be {expected!r}, got {value!r}")
    settings = {
        "r": r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "target_modules": target_modules,
        "exclude_modules": exclude_modules,
        "bias": "none",
        "task_type": "CAUSAL_LM",
    }
    try:
        from peft import LoraConfig
    except ImportError:
        return settings
    return LoraConfig(**settings)


def select_lora_modules(module_names: Iterable[str]) -> list[str]:
    """Modules that the pinned target and exclude settings select, with PEFT's matching rules."""
    return [
        name
        for name in module_names
        if name.rsplit(".", 1)[-1] in LORA_TARGET_MODULES and not re.fullmatch(LORA_EXCLUDE_MODULES, name)
    ]


def expected_qwen35_lora_keys() -> tuple[str, ...]:
    """The 248 base weights that must have a LoRA pair, named as in the base checkpoint."""
    keys = []
    for layer in range(NUM_LAYERS):
        prefix = f"model.language_model.layers.{layer}"
        if layer in FULL_ATTENTION_LAYERS:
            keys += [f"{prefix}.self_attn.{name}.weight" for name in FULL_ATTENTION_PROJECTIONS]
        else:
            keys += [f"{prefix}.linear_attn.{name}.weight" for name in DELTANET_PROJECTIONS]
        keys += [f"{prefix}.mlp.{name}.weight" for name in MLP_PROJECTIONS]
    return tuple(keys)


def adapter_key_to_base_key(key: str) -> tuple[str, str] | None:
    """Map an adapter tensor name to (base weight name, "A" or "B"), or None if it is not a LoRA weight."""
    match = _LORA_KEY.fullmatch(key)
    if match is None:
        return None
    module = match["module"]
    if module.startswith("model.layers."):  # text-only model classes omit the language_model level
        module = "model.language_model." + module.removeprefix("model.")
    return f"{module}.weight", match["side"]


def _summary(label: str, names: Iterable[str]) -> str:
    names = sorted(names)
    return f"{len(names)} {label}, e.g. {names[0]}"


def verify_adapter_keys(keys: Iterable[str]) -> AdapterVerificationResult:
    """Check for exactly one A and one B tensor on all 248 modules, and nothing else."""
    keys = list(keys)
    sides: dict[str, list[str]] = {}
    unknown = []
    for key in keys:
        parsed = adapter_key_to_base_key(key)
        if parsed is None:
            unknown.append(key)
        else:
            sides.setdefault(parsed[0], []).append(parsed[1])
    expected = set(expected_qwen35_lora_keys())
    paired = {name for name, found in sides.items() if sorted(found) == ["A", "B"]}

    errors = []
    if forbidden := [key for key in keys if any(part in key for part in FORBIDDEN_PARTS)]:
        errors.append(_summary("visual or mtp tensors", forbidden))
    if unknown:
        errors.append(_summary("tensors that are not LoRA weights", unknown))
    if unpaired := sides.keys() - paired:
        errors.append(_summary("modules without exactly one A and one B", unpaired))
    if missing := expected - sides.keys():
        layers = {int(name.split(".")[3]) for name in missing}
        errors.append(
            f"{_summary('modules without LoRA', missing)} "
            f"({len(layers & set(DELTANET_LAYERS))} DeltaNet and {len(layers & set(FULL_ATTENTION_LAYERS))} "
            "full-attention layers affected)"
        )
    if unexpected := sides.keys() - expected:
        errors.append(_summary("unexpected modules", unexpected))
    if not errors and len(paired) != EXPECTED_LORA_PAIR_COUNT:
        errors.append(f"{len(paired)} pairs, expected {EXPECTED_LORA_PAIR_COUNT}")
    return AdapterVerificationResult(not errors, len(paired), len(keys), tuple(errors))


def read_safetensors_header(path: str | Path) -> dict[str, dict[str, Any]]:
    """Tensor names, dtypes and shapes of a safetensors file, without loading any weights."""
    with open(path, "rb") as handle:
        (size,) = struct.unpack("<Q", handle.read(8))
        header = json.loads(handle.read(size))
    header.pop("__metadata__", None)
    return header


def verify_adapter_safetensors(adapter_dir: str | Path) -> AdapterVerificationResult:
    """Check a saved adapter: tensor names, rank of every A and B, and the saved LoRA settings."""
    adapter_dir = Path(adapter_dir)
    header = read_safetensors_header(adapter_dir / ADAPTER_WEIGHTS)
    result = verify_adapter_keys(header)
    errors = list(result.errors)

    wrong_rank = []
    for key, info in header.items():
        parsed = adapter_key_to_base_key(key)
        if parsed is not None:
            shape = info["shape"]
            if len(shape) != 2 or shape[0 if parsed[1] == "A" else 1] != LORA_R:
                wrong_rank.append(key)
    if wrong_rank:
        errors.append(_summary(f"tensors without rank {LORA_R}", wrong_rank))

    config = json.loads((adapter_dir / ADAPTER_CONFIG).read_text(encoding="utf-8"))
    if (config.get("r"), config.get("lora_alpha")) != (LORA_R, LORA_ALPHA):
        errors.append(f"adapter config has r={config.get('r')}, lora_alpha={config.get('lora_alpha')}")
    # Each of these changes how the delta is computed, so a plain (B @ A) * alpha / r merge would be wrong.
    for option in ("use_rslora", "use_dora", "fan_in_fan_out", "lora_bias", "rank_pattern", "alpha_pattern", "modules_to_save"):
        if config.get(option):
            errors.append(f"unsupported adapter option {option}")
    return AdapterVerificationResult(not errors, result.pair_count, result.tensor_count, tuple(errors))
