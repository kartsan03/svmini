"""Merge a verified LoRA adapter into the base checkpoint, one shard at a time.

    python3 scripts/merge_lora.py --base-dir BASE --adapter-dir ADAPTER --out-dir OUT

The sum is computed in FP32 (or FP16). Adding the delta in BF16 is refused: BF16 keeps 8 significant
bits, so an update smaller than about 1/512 of a weight disappears. The same rounding applies to
the saved file, which is why FP16 is the default output. BF16 output is meant for serving only, and
the report counts how many weights still differ from the base after rounding.
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
import hashlib
import json
from pathlib import Path
import shutil
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from svmini.constants import LORA_ALPHA, LORA_R  # noqa: E402
from svmini.lora import ADAPTER_WEIGHTS, adapter_key_to_base_key, verify_adapter_safetensors  # noqa: E402

DTYPE_ALIASES = {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16"}
MERGE_DTYPES = ("float32", "float16")
SAVE_DTYPES = ("float16", "bfloat16", "float32")
INDEX_NAME = "model.safetensors.index.json"


def resolve_dtype(name: str, allowed: Sequence[str], purpose: str) -> str:
    resolved = DTYPE_ALIASES.get(name, name)
    if resolved not in allowed:
        raise ValueError(f"{purpose} dtype must be one of {tuple(allowed)}, got {name!r}")
    return resolved


def merge_lora_weight(
    weight: Any, lora_a: Any, lora_b: Any, scaling: float, *, merge_dtype: str = "float32", save_dtype: str = "float16"
) -> Any:
    """Return `weight + (lora_b @ lora_a) * scaling`, computed in `merge_dtype` and stored in `save_dtype`."""
    import torch

    compute = getattr(torch, resolve_dtype(merge_dtype, MERGE_DTYPES, "merge"))
    save = getattr(torch, resolve_dtype(save_dtype, SAVE_DTYPES, "save"))
    return (weight.to(compute) + (lora_b.to(compute) @ lora_a.to(compute)) * scaling).to(save)


def sha256_file(path: Path) -> str:
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_adapter(adapter_dir: Path) -> dict[str, dict[str, Any]]:
    """Verified adapter tensors as {base weight name: {"A": tensor, "B": tensor}}."""
    from safetensors.torch import load_file

    verify_adapter_safetensors(adapter_dir).raise_if_failed()
    pairs: dict[str, dict[str, Any]] = {}
    for key, tensor in load_file(adapter_dir / ADAPTER_WEIGHTS).items():
        base_key, side = adapter_key_to_base_key(key)
        pairs.setdefault(base_key, {})[side] = tensor
    return pairs


def set_config_dtype(config: dict[str, Any], dtype: str) -> dict[str, Any]:
    """Record the stored dtype, so that loaders with dtype="auto" do not round the weights again."""
    updated = {}
    for key, value in config.items():
        if isinstance(value, dict):
            value = set_config_dtype(value, dtype)
        elif key in ("dtype", "torch_dtype"):
            value = dtype
        updated[key] = value
    return updated


def merge_checkpoint(
    base_dir: Path, adapter_dir: Path, out_dir: Path, *, merge_dtype: str = "float32", save_dtype: str = "float16"
) -> dict[str, Any]:
    merge_dtype = resolve_dtype(merge_dtype, MERGE_DTYPES, "merge")
    save_dtype = resolve_dtype(save_dtype, SAVE_DTYPES, "save")
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError(f"output directory is not empty: {out_dir}")
    pairs = load_adapter(adapter_dir)
    index = json.loads((base_dir / INDEX_NAME).read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index["weight_map"]
    if missing := pairs.keys() - weight_map.keys():
        raise ValueError(f"{len(missing)} adapter pairs have no base weight, e.g. {min(missing)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    save = getattr(torch, save_dtype)
    scaling = LORA_ALPHA / LORA_R
    merged: set[str] = set()
    written: set[str] = set()
    shards = []
    total_size = changed = elements = 0
    for shard in sorted(set(weight_map.values())):
        tensors = {}
        merged_before = len(merged)
        with safe_open(base_dir / shard, framework="pt") as handle:
            for key in handle.keys():
                weight = handle.get_tensor(key)
                if key in pairs:
                    pair = pairs[key]
                    result = merge_lora_weight(
                        weight, pair["A"], pair["B"], scaling, merge_dtype=merge_dtype, save_dtype=save_dtype
                    )
                    changed += int((result != weight.to(save)).sum())
                    elements += weight.numel()
                    merged.add(key)
                else:
                    # Keep native FP32 tensors (e.g. DeltaNet A_log / dt_bias) in FP32 for SSM stability.
                    if weight.dtype == torch.float32 or not weight.is_floating_point():
                        result = weight
                    else:
                        result = weight.to(save)
                if result.is_floating_point() and not torch.isfinite(result).all():
                    raise ValueError(f"{key} has non-finite values as {save_dtype}")
                tensors[key] = result.contiguous()
                total_size += result.numel() * result.element_size()
        save_file(tensors, out_dir / shard, metadata={"format": "pt"})
        written |= tensors.keys()
        shards.append(
            {
                "name": shard,
                "sha256": sha256_file(out_dir / shard),
                "bytes": (out_dir / shard).stat().st_size,
                "merged_pairs": len(merged) - merged_before,
            }
        )
        del tensors
    if merged != pairs.keys():
        raise ValueError(f"only {len(merged)} of {len(pairs)} adapter pairs were found in the base shards")
    if written != weight_map.keys():
        raise ValueError("base shards do not contain the tensors listed in the index")

    for path in sorted(base_dir.iterdir()):
        if path.is_file() and path.suffix != ".safetensors" and path.name not in (INDEX_NAME, "config.json"):
            shutil.copy2(path, out_dir / path.name)
    config = json.loads((base_dir / "config.json").read_text(encoding="utf-8"))
    (out_dir / "config.json").write_text(json.dumps(set_config_dtype(config, save_dtype), indent=2) + "\n", encoding="utf-8")
    index["metadata"] = index.get("metadata", {}) | {"total_size": total_size}
    (out_dir / INDEX_NAME).write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")

    report = {
        "schema_version": "svmini.merge_run.v2",
        "merge_dtype": merge_dtype,
        "save_dtype": save_dtype,
        "scaling": scaling,
        "adapter_sha256": sha256_file(adapter_dir / ADAPTER_WEIGHTS),
        "adapter_pairs": len(pairs),
        "merged_pairs": len(merged),
        "target_weight_elements": elements,
        "target_weight_elements_changed": changed,
        "shards": shards,
        "passed": True,
    }
    (out_dir / "merge-report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-dir", type=Path, required=True, help="local copy of the base checkpoint")
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--merge-dtype", default="float32", help="float32 (default) or float16; BF16 is refused")
    parser.add_argument("--save-dtype", default="float16", help="float16 (default), bfloat16 or float32")
    args = parser.parse_args(argv)
    try:
        report = merge_checkpoint(
            args.base_dir, args.adapter_dir, args.out_dir, merge_dtype=args.merge_dtype, save_dtype=args.save_dtype
        )
    except (ValueError, OSError) as error:
        print(f"passed: false\nerror: {error}", file=sys.stderr)
        return 1
    print(
        f"passed: true\nmerged pairs: {report['merged_pairs']}/{report['adapter_pairs']}\n"
        f"changed weights: {report['target_weight_elements_changed']}/{report['target_weight_elements']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
