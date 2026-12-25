"""Freeze the final weights: check them, hash them, and write the text that announces the hashes.

    python3 scripts/freeze_weights.py --gguf SVMini-4B-v2-Q4_K_M.gguf --adapter-dir ADAPTER --merged-dir MERGED --out-dir OUT

`--gguf` may be repeated; the two directories are optional. Writes `FROZEN_WEIGHTS.sha256`, `freeze_manifest.json` and
`announcement.txt`, the last one ready to be posted before anybody sends a proof.

Nothing is written unless every check passes: each GGUF file is complete and carries the right model name, no name, path or
secret that must not ship stands in its metadata, its tensor names or any file name, the adapter covers exactly the pinned
modules, and the merge was computed in FP32. A freeze is final: other hashes are never written over existing ones.
Exit code 0 means frozen, 1 means refused, 2 means that a file could not be read.
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
from typing import Any, NamedTuple

REPO_ROOT = Path(__file__).resolve().parents[1]
for entry in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from hygiene_check import LEGACY_NAME, OTHER_TUNES, PRIVATE_PATHS, scan_text

from svmini.constants import BASE_MODEL_ID, BASE_MODEL_REVISION, DELTANET_LAYERS, EXPECTED_LORA_PAIR_COUNT
from svmini.lora import ADAPTER_WEIGHTS, adapter_key_to_base_key, verify_adapter_safetensors

MODEL_NAME = "SVMini-4B-v2"
FROZEN_NAME = "FROZEN_WEIGHTS.sha256"

# GGUF value type -> struct code. 8 is a string and 9 an array.
GGUF_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
# GGML tensor type -> name, values per block, bytes per block.
GGML_TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34), 10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4),
    27: ("I64", 1, 8), 28: ("F64", 1, 8), 30: ("BF16", 1, 2),
}
# The base weights that carry LoRA, as the merged checkpoint names them.
LORA_WEIGHT = r"model\.language_model\.layers\.\d+\.(?:linear_attn|self_attn|mlp)\.\w*_proj\w*\.weight"

# Copied unchanged from the base tokenizer, whose vocabulary holds the name of every well-known product.
VOCABULARY = ("tokenizer.ggml.model", "tokenizer.ggml.tokens", "tokenizer.ggml.merges")
# Files that `merge_lora.py` copies from the base checkpoint, with the base model's own card.
BASE_FILES = ("README.md", "tokenizer.json", "vocab.json", "merges.txt")


def _hex(*values: str) -> str:
    return "|".join(bytes.fromhex(value).decode() for value in values)


# Stored as hex, as in `hygiene_check.py`, so that a plain search of the repository stays clean.
_TOOLS = _hex("636c61756465", "616e7468726f706963", "6f70656e6169", "63686174677074", "636f646578", "636f70696c6f74", "67656d696e69")
NAME_RULES = (
    ("legacy project name", re.compile(LEGACY_NAME, re.I)),
    ("other fine-tune name", re.compile(OTHER_TUNES, re.I)),
    ("private path", re.compile(PRIVATE_PATHS)),
)
EXTRA_RULES = (
    ("name of a tool", re.compile(rf"(?<![a-z])(?:{_TOOLS}|{_hex('677074')}-?\d)(?![a-z])", re.I)),
    ("build path", re.compile(r"(?<![\w.:/-])/(?:root|workspace|content|tmp|mnt|kaggle|srv)/\w")),
)


class FreezeRefused(ValueError):
    """The weights must not be published as they are."""


# ---- shared with the build on the rented machine, see `vast_gguf.py`: standard library only


class GGUFError(ValueError):
    """The file is not a complete little-endian GGUF v3 file."""


class Tensor(NamedTuple):
    name: str
    shape: tuple[int, ...]  # the row length comes first
    type: str
    bytes: int


class GGUF(NamedTuple):
    metadata: dict[str, Any]
    tensors: tuple[Tensor, ...]


def read_gguf(path: str | Path) -> GGUF:
    """Metadata and tensor table of a GGUF v3 file.

    No weights are read, but the file must end where its last tensor ends: a download that broke off and data that
    was appended are both refused.
    """
    size = os.path.getsize(path)
    with open(path, "rb") as handle:

        def take(count: int) -> bytes:
            if count > size - handle.tell():
                raise GGUFError("the header runs past the end of the file")
            return handle.read(count)

        def numbers(code: str, count: int = 1) -> tuple:
            return struct.unpack(f"<{count}{code}", take(count * struct.calcsize(f"<{code}")))

        def string() -> str:
            return take(numbers("Q")[0]).decode("utf-8", errors="replace")

        def value(kind: int) -> Any:
            if kind == 8:
                return string()
            if kind == 9:
                (item,), (count,) = numbers("I"), numbers("Q")
                if item == 8:
                    return [string() for _ in range(count)]
                if item in GGUF_SCALARS:
                    return list(numbers(GGUF_SCALARS[item], count))
                raise GGUFError(f"unknown array type {item}")
            if kind not in GGUF_SCALARS:
                raise GGUFError(f"unknown value type {kind}")
            return numbers(GGUF_SCALARS[kind])[0]

        if take(4) != b"GGUF":
            raise GGUFError("not a GGUF file")
        if (version := numbers("I")[0]) != 3:
            raise GGUFError(f"GGUF version {version}, expected 3")
        tensor_count, key_count = numbers("Q", 2)
        metadata: dict[str, Any] = {}
        for _ in range(key_count):
            key = string()
            if key in metadata:
                raise GGUFError(f"the key {key} stands twice")
            metadata[key] = value(numbers("I")[0])

        alignment = metadata.get("general.alignment", 32)
        if not isinstance(alignment, int) or alignment < 1:
            raise GGUFError(f"bad alignment {alignment!r}")
        tensors, end = [], 0
        for _ in range(tensor_count):
            name = string()
            shape = numbers("Q", numbers("I")[0])
            while len(shape) > 1 and shape[-1] == 1:  # the quantizer pads every shape to four dimensions, the converter does not
                shape = shape[:-1]
            (kind,), (offset,) = numbers("I"), numbers("Q")
            if kind not in GGML_TYPES:
                raise GGUFError(f"{name}: unknown tensor type {kind}")
            type_name, block, block_bytes = GGML_TYPES[kind]
            if not shape or shape[0] % block:
                raise GGUFError(f"{name}: shape {shape} does not fit {type_name}")
            tensors.append(Tensor(name, shape, type_name, math.prod(shape) // block * block_bytes))
            end = max(end, offset + tensors[-1].bytes)
        if len({tensor.name for tensor in tensors}) != tensor_count:
            raise GGUFError("a tensor name stands twice")
        if any(take(-handle.tell() % alignment)):
            raise GGUFError("data between the header and the tensors")
        end += handle.tell()
    if size < end:
        raise GGUFError(f"the file is cut off: {size} bytes, expected {end}")
    if size > end + -end % alignment:
        raise GGUFError(f"{size - end} bytes stand behind the last tensor")
    return GGUF(metadata, tuple(tensors))


def gguf_strings(header: GGUF, file_name: str) -> Iterator[tuple[str, str]]:
    """Every string that a reader of the file can see, with its place."""
    yield "file name", file_name
    yield "metadata keys", "\n".join(header.metadata)
    for key, value in header.metadata.items():
        if isinstance(value, str):
            yield key, value
        elif isinstance(value, list) and value and isinstance(value[0], str):
            yield key, "\n".join(value)
    yield "tensor names", "\n".join(tensor.name for tensor in header.tensors)


def banned_strings(strings: Iterable[tuple[str, str]], name_rules: Iterable, extra_rules: Iterable) -> list[str]:
    """What must not ship, as `place: rule`. The vocabulary is only searched for the names of `name_rules`."""
    found = []
    for where, text in strings:
        rules = name_rules if where in VOCABULARY else (*name_rules, *extra_rules)
        found += [f"{where}: {rule}" for rule, pattern in rules if pattern.search(text)]
    return found


def tensor_types(tensors: Iterable[Tensor]) -> dict[str, dict[str, int]]:
    """Number and size of the tensors of each type."""
    totals: dict[str, dict[str, int]] = {}
    for tensor in tensors:
        entry = totals.setdefault(tensor.type, {"tensors": 0, "bytes": 0})
        entry["tensors"] += 1
        entry["bytes"] += tensor.bytes
    return dict(sorted(totals.items()))


def sha256_file(path: str | Path) -> str:
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_tensor_file(path: str | Path) -> dict[str, dict[str, Any]]:
    """Header of a safetensors file, whose size must be the one that the header promises."""
    with open(path, "rb") as handle:
        (length,) = struct.unpack("<Q", handle.read(8))
        header = json.loads(handle.read(length))
    header.pop("__metadata__", None)
    expected = 8 + length + max((info["data_offsets"][1] for info in header.values()), default=0)
    if os.path.getsize(path) != expected:
        raise ValueError(f"{Path(path).name} has {os.path.getsize(path)} bytes, expected {expected}")
    return header


def verify_merged_dir(folder: str | Path) -> dict[str, Any]:
    """Check that a merged checkpoint is complete and that its merge did not round small updates away.

    The merge report is compared if there is one, together with the hash of every shard. Raises ValueError.
    """
    folder = Path(folder)
    weight_map = json.loads((folder / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    dtypes: dict[str, str] = {}
    for shard in sorted(set(weight_map.values())):
        dtypes |= {name: info["dtype"] for name, info in read_tensor_file(folder / shard).items()}

    problems = []
    if dtypes.keys() != weight_map.keys():
        problems.append("the shards do not hold the tensors of the index")
    updated = [name for name in dtypes if re.fullmatch(LORA_WEIGHT, name)]
    if len(updated) != EXPECTED_LORA_PAIR_COUNT:
        problems.append(f"{len(updated)} LoRA weights, expected {EXPECTED_LORA_PAIR_COUNT}")
    if rounded := [name for name in updated if dtypes[name] not in ("F16", "F32")]:
        problems.append(f"{len(rounded)} LoRA weights are stored as {dtypes[rounded[0]]}, which rounds small updates away")
    states = [dtype for name, dtype in dtypes.items() if name.endswith(".linear_attn.A_log")]
    if states != ["F32"] * len(DELTANET_LAYERS):
        problems.append(f"{states.count('F32')} DeltaNet state tensors are in FP32, expected {len(DELTANET_LAYERS)}")

    summary = {"lora_weights": len(updated), "fp32_state_tensors": states.count("F32"), "merge_report": None}
    if (folder / "merge-report.json").is_file():
        report = json.loads((folder / "merge-report.json").read_text(encoding="utf-8"))
        if report.get("merge_dtype") != "float32":
            problems.append(f"the merge was computed in {report.get('merge_dtype')}, not in float32")
        if report.get("passed") is not True:
            problems.append("the merge report does not say that the merge passed")
        if report.get("merged_pairs") != EXPECTED_LORA_PAIR_COUNT:
            problems.append(f"{report.get('merged_pairs')} merged pairs, expected {EXPECTED_LORA_PAIR_COUNT}")
        if not report.get("ssm_tensors_fp32", True):
            problems.append("the merge report says that the DeltaNet states are not in FP32")
        problems += [f"the merge report has {key} = {value}" for key, value in report.items() if value and re.search("visual|mtp", key)]
        for shard in report.get("shards", ()):
            if sha256_file(folder / Path(shard["name"]).name) != shard["sha256"]:
                problems.append(f"{shard['name']} is not the file that the merge wrote")
        kept = ("merge_dtype", "save_dtype", "merged_pairs", "adapter_sha256", "target_weight_elements_changed")
        summary["merge_report"] = {key: report.get(key) for key in kept}
    if problems:
        raise ValueError("merged checkpoint: " + "; ".join(problems))
    return summary


# ---- the freeze


def audit_gguf(path: Path, name: str) -> tuple[dict[str, Any], list[str]]:
    """Facts about a GGUF file, and the reasons why it must not be frozen."""
    header = read_gguf(path)
    problems = banned_strings(gguf_strings(header, path.name), NAME_RULES, EXTRA_RULES)
    for where, text in gguf_strings(header, path.name):
        if where not in VOCABULARY:
            problems += [f"{where}: {violation.rule}" for violation in scan_text(where, text)]
    if header.metadata.get("general.name") != name:
        problems.append(f"general.name is {header.metadata.get('general.name')!r}, expected {name!r}")
    if not header.tensors:
        problems.append("the file has no tensors")
    facts = {
        "architecture": header.metadata.get("general.architecture"),
        "general.name": header.metadata.get("general.name"),
        "file_type": header.metadata.get("general.file_type"),
        "metadata_keys": len(header.metadata),
        "tensors": len(header.tensors),
        "tensor_types": tensor_types(header.tensors),
    }
    return facts, [f"{path.name}: {problem}" for problem in dict.fromkeys(problems)]


def audit_folder(folder: Path, prefix: str) -> tuple[dict[str, Path], list[str]]:
    """Files of a directory by the name that they are frozen under, and what must not ship in them."""
    files = {f"{prefix}/{path.relative_to(folder).as_posix()}": path for path in sorted(folder.rglob("*")) if path.is_file()}
    problems = []
    for name, path in files.items():
        problems += [f"{name}: {violation.rule} in the file name" for violation in scan_text(name, name)]
        if path.suffix == ".safetensors":
            with open(path, "rb") as handle:
                text = handle.read(struct.unpack("<Q", handle.read(8))[0]).decode("utf-8", errors="replace")
        else:
            text = path.read_bytes().decode("utf-8", errors="replace")
        problems += [f"{name}: {rule}" for rule, pattern in NAME_RULES if pattern.search(text)]
        if path.name not in BASE_FILES or (prefix == "adapter" and path.name == "README.md"):
            problems += [f"{name}:{violation.line}: {violation.rule}" for violation in scan_text(name, text)]
            problems += [f"{name}: {rule}" for rule, pattern in EXTRA_RULES if pattern.search(text)]
    return files, list(dict.fromkeys(problems))


def verify_adapter(folder: Path) -> dict[str, Any]:
    result = verify_adapter_safetensors(folder).raise_if_failed()
    modules = {adapter_key_to_base_key(key)[0] for key in read_tensor_file(folder / ADAPTER_WEIGHTS)}
    parts = Counter("deltanet" if ".linear_attn." in module else "other" for module in modules)
    return {
        "pairs": result.pair_count,
        "deltanet_pairs": parts["deltanet"],
        "visual_or_mtp_tensors": 0,  # `verify_adapter_safetensors` refuses any
        "sha256": sha256_file(folder / ADAPTER_WEIGHTS),
    }


def announcement(name: str, files: Sequence[dict[str, Any]], frozen_at: str) -> str:
    """Plain text to be posted before anybody sends a proof. No markup, so that it can be pasted anywhere."""
    hashes = "".join(f"{item['sha256']}\n{item['name']} ({item['bytes']:,} bytes)\n\n" for item in files)
    return (
        f"{name}: the weights are frozen.\n\nSHA-256\n{hashes}"
        f"Hashed {frozen_at}. The weights do not change after this post, so any proof sent from now on is new to the model.\n"
    )


def freeze(
    ggufs: Sequence[Path], *, adapter_dir: Path | None, merged_dir: Path | None, name: str, now: datetime
) -> tuple[str, dict[str, Any], str]:
    """The hash list, the manifest and the announcement. Raises FreezeRefused with every reason at once."""
    problems: list[str] = []
    manifest: dict[str, Any] = {
        "schema": "svmini.freeze_manifest.v1", "name": name, "frozen_at": now.strftime("%Y-%m-%d %H:%M UTC"),
        "base_model": {"id": BASE_MODEL_ID, "revision": BASE_MODEL_REVISION}, "gguf": {},
    }
    files: dict[str, Path] = {}
    for path in ggufs:
        if path.name in files:
            problems.append(f"two files are named {path.name}")
        files[path.name] = path
        try:
            manifest["gguf"][path.name], found = audit_gguf(path, name)
            problems += found
        except GGUFError as error:
            problems.append(f"{path.name}: {error}")
    for prefix, folder, verify in (("adapter", adapter_dir, verify_adapter), ("merged", merged_dir, verify_merged_dir)):
        if folder is None:
            continue
        found_files, found = audit_folder(folder, prefix)
        files |= found_files
        problems += found
        try:
            manifest[prefix] = verify(folder)
        except ValueError as error:
            problems.append(str(error))
    if "merged" in manifest:
        report = manifest["merged"]["merge_report"]
        if report is None:
            problems.append("merged/merge-report.json is missing, so nothing shows that the merge ran in FP32")
        elif "adapter" in manifest and report["adapter_sha256"] != manifest["adapter"]["sha256"]:
            problems.append("the merged checkpoint was made from another adapter")
    if problems:
        raise FreezeRefused("\n".join(problems))

    entries = [{"name": key, "bytes": path.stat().st_size, "sha256": sha256_file(path)} for key, path in sorted(files.items())]
    manifest["files"] = entries
    hashes = "".join(f"{item['sha256']}  {item['name']}\n" for item in entries)
    announced = [item for item in entries if item["name"] in manifest["gguf"]]
    return hashes, manifest, announcement(name, announced, manifest["frozen_at"])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check and hash the final weights.")
    parser.add_argument("--gguf", type=Path, action="append", required=True, help="a frozen GGUF file; may be repeated")
    parser.add_argument("--adapter-dir", type=Path)
    parser.add_argument("--merged-dir", type=Path)
    parser.add_argument("--name", default=MODEL_NAME, help=f"general.name of every GGUF file (default: {MODEL_NAME})")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        hashes, manifest, post = freeze(
            args.gguf, adapter_dir=args.adapter_dir, merged_dir=args.merged_dir, name=args.name, now=datetime.now(timezone.utc)
        )
        target = args.out_dir / FROZEN_NAME
        if target.is_file() and target.read_text(encoding="utf-8") != hashes:
            raise FreezeRefused(f"{FROZEN_NAME} already holds other hashes; a freeze is final, so use a new directory")
    except FreezeRefused as error:
        print(f"REFUSED\n{error}", file=sys.stderr)
        return 1
    except (OSError, KeyError, ValueError, struct.error) as error:
        print(f"freeze_weights: cannot read the weights: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    if target.is_file():
        print(f"already frozen: {len(manifest['files'])} files, the same hashes")
        return 0
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "freeze_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.out_dir / "announcement.txt").write_text(post, encoding="utf-8")
    target.write_text(hashes, encoding="utf-8")
    print(f"FROZEN: {len(manifest['files'])} files, 0 violations. Post this before any proof comes in:\n\n{post}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
