"""Shared helpers for the test suite."""
from __future__ import annotations

from functools import lru_cache
import importlib.util
import json
import os
from pathlib import Path
import struct
import sys
import unittest

# The tests use tiny inputs, for which extra threads only add contention. Set before any library import.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

REPO_ROOT = Path(__file__).resolve().parents[1]
for entry in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

HAVE_TRANSFORMERS = importlib.util.find_spec("transformers") is not None
HAVE_TORCH = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("safetensors") is not None
HAVE_PEFT = importlib.util.find_spec("peft") is not None

SOURCE_VARIABLES = ("SVMINI_RATTLE_DIR", "SVMINI_PROOFBENCH_DIR", "SVMINI_RAT_SDK_DIR")
needs_sources = unittest.skipUnless(
    all(os.environ.get(name) for name in SOURCE_VARIABLES), f"set {', '.join(SOURCE_VARIABLES)} to the pinned checkouts"
)


def sources() -> tuple[Path, Path, Path]:
    """The pinned Rattle, ProofBench and rat-sdk checkouts."""
    return tuple(Path(os.environ[name]).resolve() for name in SOURCE_VARIABLES)


@lru_cache(maxsize=1)
def load_bench():
    from svmini.proofbench import load_proofbench

    rattle, proofbench, _ = sources()
    return load_proofbench(rattle, proofbench)


needs_torch = unittest.skipUnless(HAVE_TORCH, "torch and safetensors are not installed")


def tokenizer_path() -> Path:
    """Directory with the real tokenizer. Skips without transformers, fails if only the path is missing."""
    if not HAVE_TRANSFORMERS:
        raise unittest.SkipTest("transformers is not installed")
    path = os.environ.get("SVMINI_TOKENIZER_PATH")
    if not path or not (Path(path) / "tokenizer.json").is_file():
        raise AssertionError("set SVMINI_TOKENIZER_PATH to a local copy of the Qwen3.5-4B tokenizer")
    return Path(path)


@lru_cache(maxsize=1)
def load_tokenizer():
    path = tokenizer_path()  # before the import, so that a missing library skips the test
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path, local_files_only=True)


def write_adapter(folder: Path, keys: list[str], *, rank: int = 32, **config: object) -> Path:
    """Write an adapter file of zeros with 3x4 modules, using only the standard library."""
    header, offset = {}, 0
    for key in keys:
        shape = [rank, 4] if ".lora_A." in key else [3, rank]
        size = shape[0] * shape[1] * 4
        header[key] = {"dtype": "F32", "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size
    encoded = json.dumps(header).encode()
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "adapter_model.safetensors", "wb") as handle:
        handle.write(struct.pack("<Q", len(encoded)) + encoded + bytes(offset))
    (folder / "adapter_config.json").write_text(json.dumps({"r": rank, "lora_alpha": 64} | config))
    return folder
