"""Pinned versions and model facts shared by training, merging and tests."""
from __future__ import annotations

BASE_MODEL_ID = "Qwen/Qwen3.5-4B"
BASE_MODEL_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
RATTLE_COMMIT = "3237c1496bb7566637d2bacf51c67d8c984d4e56"
LEAN_VERSION = "4.36.0"

NUM_LAYERS = 32
FULL_ATTENTION_LAYERS = (3, 7, 11, 15, 19, 23, 27, 31)
DELTANET_LAYERS = tuple(i for i in range(NUM_LAYERS) if i not in FULL_ATTENTION_LAYERS)

FULL_ATTENTION_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
DELTANET_PROJECTIONS = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj")

LORA_TARGET_MODULES = FULL_ATTENTION_PROJECTIONS + MLP_PROJECTIONS + DELTANET_PROJECTIONS
LORA_EXCLUDE_MODULES = r".*(visual|mtp).*"
LORA_R = 32
LORA_ALPHA = 64
LORA_DROPOUT = 0.05

DEFAULT_MAX_LENGTH = 6144
OOM_FALLBACK_LENGTHS = (4096, 3072)

# 24 DeltaNet layers * (5 + 3) + 8 full-attention layers * (4 + 3); each pair is one A and one B tensor.
EXPECTED_LORA_PAIR_COUNT = 248
