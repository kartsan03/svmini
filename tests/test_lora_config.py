from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))  # for `python -m unittest tests/test_lora_config.py`

import support
from support import REPO_ROOT, needs_torch, write_adapter

import merge_lora
from svmini import constants
from svmini.lora import (
    V1_ABLATION,
    V2_FULL,
    build_lora_config,
    expected_qwen35_lora_keys,
    select_lora_modules,
    verify_adapter_keys,
    verify_adapter_safetensors,
)
import train

CONFIGS = {"sft_s2": 1e-4, "ei_s3": 5e-5, "s1b_v1_mask_fix": 1e-4}
TARGETS = {
    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
    "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj",
}  # fmt: skip
V1_TARGETS = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}


def adapter_keys(modules):
    return [f"base_model.model.{name}.lora_{side}.weight" for name in modules for side in "AB"]


def expected_modules(profile=V2_FULL):
    return [key.removesuffix(".weight") for key in expected_qwen35_lora_keys(profile)]


def synthetic_modules():
    """Module names of a Qwen3.5-4B checkpoint, written out independently of the constants."""
    names = ["model.language_model.embed_tokens", "model.language_model.norm", "mtp.fc"]
    for layer in range(32):
        prefix = f"model.language_model.layers.{layer}"
        if layer % 4 == 3:
            names += [f"{prefix}.self_attn.{x}" for x in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm")]
        else:
            names += [f"{prefix}.linear_attn.{x}" for x in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")]
            names += [f"{prefix}.linear_attn.{x}" for x in ("out_proj", "conv1d", "norm")]
        names += [f"{prefix}.mlp.{x}" for x in ("gate_proj", "up_proj", "down_proj")]
    names += [f"mtp.layers.0.self_attn.{x}" for x in ("q_proj", "k_proj", "v_proj", "o_proj")]
    names += [f"mtp.layers.0.mlp.{x}" for x in ("gate_proj", "up_proj", "down_proj")]
    names += [f"model.visual.blocks.{i}.{x}" for i in range(24) for x in ("attn.qkv", "attn.proj", "mlp.linear_fc1")]
    return names


class ConfigTest(unittest.TestCase):
    def test_all_configs_match_the_plan(self):
        self.assertEqual({path.stem for path in (REPO_ROOT / "configs").glob("*.json")}, set(CONFIGS))
        for name, lr in CONFIGS.items():
            with self.subTest(name):
                cfg = train.load_config(REPO_ROOT / "configs" / f"{name}.json")
                self.assertEqual(cfg["config_id"], name)
                self.assertEqual(cfg["base_model_id"], "Qwen/Qwen3.5-4B")
                self.assertEqual(cfg["base_model_revision"], "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a")
                self.assertIs(cfg["trust_remote_code"], False)
                self.assertEqual((cfg["lora_dropout"], cfg["exclude_modules"]), (0.05, ".*(visual|mtp).*"))
                self.assertEqual(cfg["oom_fallback_lengths"], [4096, 3072])
                self.assertIs(cfg["drop_overlong_never_truncate_proofs"], True)
                self.assertEqual((cfg["lr"], cfg["warmup_ratio"], cfg["weight_decay"]), (lr, 0.1, 0.01))
                self.assertEqual((cfg["lr_schedule"], cfg["merge_dtype"]), ("cosine", "float32"))

    def test_full_layout_configs(self):
        """No config key can weaken these two: all 12 projections, 248 pairs."""
        for name in ("sft_s2", "ei_s3"):
            with self.subTest(name):
                path = REPO_ROOT / "configs" / f"{name}.json"
                self.assertNotIn("lora_profile", json.loads(path.read_text()))
                cfg = train.load_config(path)
                self.assertEqual(cfg["lora_profile"], V2_FULL)
                self.assertEqual((cfg["r"], cfg["alpha"], len(cfg["target_modules"])), (32, 64, 12))
                self.assertEqual(set(cfg["target_modules"]), TARGETS)
                self.assertEqual(len(select_lora_modules(synthetic_modules(), cfg["lora_profile"])), 248)
                self.assertEqual((cfg["max_length"], cfg["max_tokens_per_batch"]), (6144, 8192))
                self.assertEqual((cfg["max_batch_size"], cfg["gradient_accumulation_steps"]), (4, 4))

    def test_ablation_config_has_the_settings_of_v1(self):
        cfg = train.load_config(REPO_ROOT / "configs/s1b_v1_mask_fix.json")
        expected = {
            "lora_profile": V1_ABLATION, "r": 16, "alpha": 32, "seed": 20261220, "max_length": 3072,
            "max_tokens_per_batch": 3072, "max_batch_size": 1, "gradient_accumulation_steps": 8, "epochs": 1,
            "lr": 1e-4, "warmup_ratio": 0.1, "weight_decay": 0.01, "max_grad_norm": 1.0,
        }  # fmt: skip
        self.assertEqual({key: cfg[key] for key in expected}, expected)
        self.assertEqual((len(cfg["target_modules"]), set(cfg["target_modules"])), (7, V1_TARGETS))
        selected = select_lora_modules(synthetic_modules(), cfg["lora_profile"])
        self.assertEqual(len(selected), 128)
        self.assertFalse([name for name in selected if "visual" in name or "mtp" in name or "linear_attn" in name])

    def assert_rejected(self, cfg, changes):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "config.json")
            for change in changes:
                path.write_text(json.dumps(cfg | change))
                with self.subTest(change), self.assertRaises((ValueError, train.TrainError)):
                    train.load_config(path)

    def test_config_that_leaves_the_plan_is_rejected(self):
        v1_layout = {"r": 16, "alpha": 32, "target_modules": sorted(V1_TARGETS)}
        changes = [
            {"r": 16},
            {"alpha": 32},
            {"target_modules": sorted(V1_TARGETS)},
            v1_layout,
            v1_layout | {"lora_profile": V1_ABLATION},
            {"lora_profile": V1_ABLATION},
            {"lora_profile": V2_FULL},
            {"exclude_modules": None},
            {"merge_dtype": "bfloat16"},
            {"trust_remote_code": True},
            {"learning_rate": 1e-4},
        ]
        for name in ("sft_s2", "ei_s3"):
            self.assert_rejected(json.loads((REPO_ROOT / f"configs/{name}.json").read_text()), changes)

    def test_ablation_profile_is_exact_and_must_be_named(self):
        cfg = json.loads((REPO_ROOT / "configs/s1b_v1_mask_fix.json").read_text())
        changes = [
            {"lora_profile": V2_FULL},
            {"lora_profile": "v1"},
            {"r": 32},
            {"alpha": 64},
            {"target_modules": sorted(TARGETS)},
            {"target_modules": sorted(V1_TARGETS - {"q_proj"})},
            {"exclude_modules": None},
            {"config_id": "sft_s2"},
        ]
        self.assert_rejected(cfg, changes)
        del cfg["lora_profile"]
        self.assert_rejected(cfg, [{}])

    def test_lora_config_values(self):
        config = build_lora_config()
        values = config if isinstance(config, dict) else vars(config)
        self.assertEqual((values["r"], values["lora_alpha"], values["lora_dropout"]), (32, 64, 0.05))
        self.assertEqual(set(values["target_modules"]), TARGETS)
        self.assertEqual(values["exclude_modules"], r".*(visual|mtp).*")
        self.assertEqual((values["bias"], values["task_type"]), ("none", "CAUSAL_LM"))
        with self.assertRaises(ValueError):
            build_lora_config(target_modules=["q_proj"])


class ModuleSelectionTest(unittest.TestCase):
    def assert_exact_coverage(self, module_names):
        selected = select_lora_modules(module_names)
        self.assertEqual(sorted(selected), sorted(expected_modules()))
        self.assertEqual(len(selected), constants.EXPECTED_LORA_PAIR_COUNT)
        layers = [int(name.split(".")[3]) for name in selected]
        self.assertEqual(set(layers), set(range(32)))
        self.assertEqual(sum(layer % 4 != 3 for layer in layers), 192)
        self.assertEqual(sum(layer % 4 == 3 for layer in layers), 56)
        self.assertFalse([name for name in selected if "visual" in name or "mtp" in name])
        self.assertTrue(verify_adapter_keys(adapter_keys(selected)).passed)

    def test_layer_constants(self):
        self.assertEqual(constants.FULL_ATTENTION_LAYERS, tuple(range(3, 32, 4)))
        self.assertEqual(len(constants.DELTANET_LAYERS), 24)
        self.assertEqual(set(constants.LORA_TARGET_MODULES), TARGETS)

    def test_synthetic_checkpoint(self):
        names = synthetic_modules()
        self.assert_exact_coverage(names)
        without_exclude = [name for name in names if name.rsplit(".", 1)[-1] in TARGETS]
        self.assertEqual(len(without_exclude), 255)  # the seven mtp projections are why the exclude rule exists

    def test_real_checkpoint_index(self):
        folder = os.environ.get("SVMINI_TOKENIZER_PATH")
        if not folder:
            self.skipTest("SVMINI_TOKENIZER_PATH is not set")
        index = json.loads(Path(folder, "model.safetensors.index.json").read_text())
        self.assert_exact_coverage([key.removesuffix(".weight") for key in index["weight_map"]])

    def test_real_model_class(self):
        folder = support.tokenizer_path()
        import torch
        from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

        with torch.device("meta"):  # module structure only, no weights
            model = Qwen3_5ForConditionalGeneration(Qwen3_5Config(**json.loads((folder / "config.json").read_text())))
        self.assert_exact_coverage([name for name, _ in model.named_modules()])


class AdapterVerificationTest(unittest.TestCase):
    def test_complete_adapter(self):
        result = verify_adapter_keys(adapter_keys(expected_modules()))
        self.assertTrue(result.passed, result.errors)
        self.assertEqual((result.pair_count, result.tensor_count), (248, 496))

    def test_v1_adapter_without_deltanet_is_rejected(self):
        v1 = [name for name in expected_modules() if ".linear_attn." not in name]
        result = verify_adapter_keys(adapter_keys(v1))
        self.assertFalse(result.passed)
        self.assertEqual((result.pair_count, result.tensor_count), (128, 256))
        self.assertIn("120 modules without LoRA", result.errors[0])
        self.assertIn("24 DeltaNet and 0 full-attention", result.errors[0])

    def test_broken_adapters_are_rejected(self):
        keys = adapter_keys(expected_modules())
        cases = {
            "visual": keys + adapter_keys(["model.visual.blocks.0.attn.qkv"]),
            "mtp": keys + adapter_keys(["mtp.layers.0.mlp.up_proj"]),
            "missing B": keys[:-1],
            "duplicate A": keys + [keys[0]],
            "wrong layer type": keys + adapter_keys(["model.language_model.layers.3.linear_attn.out_proj"]),
            "extra layer": keys + adapter_keys(["model.language_model.layers.32.mlp.up_proj"]),
            "not LoRA": keys + ["base_model.model.lm_head.weight"],
            "empty": [],
        }
        for name, broken in cases.items():
            with self.subTest(name):
                self.assertFalse(verify_adapter_keys(broken).passed)

    def test_saved_adapter(self):
        keys = adapter_keys(expected_modules())
        with tempfile.TemporaryDirectory() as folder:
            good = verify_adapter_safetensors(write_adapter(Path(folder, "good"), keys))
            self.assertTrue(good.passed, good.errors)
            self.assertEqual((good.pair_count, good.tensor_count), (248, 496))
            self.assertFalse(verify_adapter_safetensors(write_adapter(Path(folder, "rank"), keys, rank=16)).passed)
            self.assertFalse(verify_adapter_safetensors(write_adapter(Path(folder, "dora"), keys, use_dora=True)).passed)

    def test_each_profile_accepts_only_its_own_adapter(self):
        full, v1 = (adapter_keys(expected_modules(profile)) for profile in (V2_FULL, V1_ABLATION))
        result = verify_adapter_keys(v1, V1_ABLATION)
        self.assertEqual((result.passed, result.pair_count, result.tensor_count), (True, 128, 256))
        self.assertFalse(verify_adapter_keys(full, V1_ABLATION).passed)
        self.assertFalse(verify_adapter_keys(v1).passed)
        for extra in ("model.visual.blocks.0.attn.qkv", "mtp.layers.0.mlp.up_proj"):
            self.assertFalse(verify_adapter_keys(v1 + adapter_keys([extra]), V1_ABLATION).passed)
        with tempfile.TemporaryDirectory() as folder:
            good = write_adapter(Path(folder, "good"), v1, rank=16, lora_alpha=32)
            self.assertTrue(verify_adapter_safetensors(good, V1_ABLATION).passed)
            self.assertFalse(verify_adapter_safetensors(good).passed)
            for name, settings in {"rank": {"rank": 32, "lora_alpha": 32}, "alpha": {"rank": 16, "lora_alpha": 64}}.items():
                wrong = write_adapter(Path(folder, name), v1, **settings)
                self.assertFalse(verify_adapter_safetensors(wrong, V1_ABLATION).passed)
        with self.assertRaises(ValueError):
            verify_adapter_keys(v1, "v1")


class MergeDtypeTest(unittest.TestCase):
    def test_bf16_merge_is_refused(self):
        for name in ("bfloat16", "bf16", "int8"):
            with self.subTest(name), self.assertRaises(ValueError):
                merge_lora.merge_checkpoint(Path("base"), Path("adapter"), Path("out"), merge_dtype=name)
        arguments = ["--base-dir", "base", "--adapter-dir", "adapter", "--out-dir", "out", "--merge-dtype", "bf16"]
        with contextlib.redirect_stderr(io.StringIO()) as stderr:
            self.assertNotEqual(merge_lora.main(arguments), 0)
        self.assertIn("merge dtype must be one of", stderr.getvalue())


@needs_torch
class MergeMathTest(unittest.TestCase):
    def merge(self, update, **dtypes):
        """Add `update` to a BF16 weight of 1.0 through a rank-1 LoRA pair with scaling 2."""
        import torch

        weight = torch.ones(1, 1, dtype=torch.bfloat16)
        lora_a, lora_b = torch.full((1, 1), 0.5), torch.full((1, 1), update)
        return float(merge_lora.merge_lora_weight(weight, lora_a, lora_b, 2.0, **dtypes))

    def test_small_update_is_lost_in_bf16_and_kept_in_fp32(self):
        import torch

        direct = torch.ones(1, dtype=torch.bfloat16) + torch.full((1,), 1e-4, dtype=torch.bfloat16)
        self.assertEqual(float(direct), 1.0)
        self.assertAlmostEqual(self.merge(1e-4, save_dtype="float32"), 1.0001, places=6)
        with self.assertRaises(ValueError):
            self.merge(1e-4, merge_dtype="bfloat16")

    def test_saved_dtype_rounds_too(self):
        # FP32 arithmetic does not help if the result is then stored on a coarser grid.
        self.assertGreater(self.merge(1e-3, save_dtype="float16"), 1.0)
        self.assertEqual(self.merge(1e-3, save_dtype="bfloat16"), 1.0)
        self.assertEqual(self.merge(1e-4, save_dtype="float16"), 1.0)


@needs_torch
class MergeCheckpointTest(unittest.TestCase):
    def setUp(self):
        import torch
        from safetensors.torch import save_file

        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        generator = torch.Generator().manual_seed(0)
        self.base = {key: torch.randn(3, 4, generator=generator).to(torch.bfloat16) for key in expected_qwen35_lora_keys()}
        for key in ("model.visual.merger.norm.weight", "mtp.fc.weight", "model.language_model.norm.weight"):
            self.base[key] = torch.randn(4, generator=generator).to(torch.bfloat16)
        self.base["model.language_model.layers.0.linear_attn.A_log"] = torch.randn(4, generator=generator).to(torch.float32)
        names = sorted(self.base)
        shards = {"model-00001-of-00002.safetensors": names[:130], "model-00002-of-00002.safetensors": names[130:]}
        base_dir = self.root / "base"
        base_dir.mkdir()
        for shard, keys in shards.items():
            save_file({key: self.base[key] for key in keys}, base_dir / shard)
        weight_map = {key: shard for shard, keys in shards.items() for key in keys}
        (base_dir / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
        (base_dir / "config.json").write_text(json.dumps({"text_config": {"dtype": "bfloat16"}}))
        (base_dir / "tokenizer.json").write_text("{}")

        self.adapter = {
            key: torch.randn((32, 4) if ".lora_A." in key else (3, 32), generator=generator) * 0.1
            for key in adapter_keys(expected_modules())
        }
        write_adapter(self.root / "adapter", list(self.adapter))
        save_file(self.adapter, self.root / "adapter/adapter_model.safetensors")

    def run_merge(self, **options):
        return merge_lora.merge_checkpoint(self.root / "base", self.root / "adapter", self.root / "out", **options)

    def test_every_pair_is_merged(self):
        import torch
        from safetensors.torch import load_file

        report = self.run_merge()
        self.assertEqual((report["merged_pairs"], report["adapter_pairs"]), (248, 248))
        self.assertEqual(sum(shard["merged_pairs"] for shard in report["shards"]), 248)
        self.assertEqual(json.loads((self.root / "out/merge-report.json").read_text()), report)
        self.assertEqual(report["adapter_sha256"], merge_lora.sha256_file(self.root / "adapter/adapter_model.safetensors"))
        merged = {}
        for shard in report["shards"]:
            path = self.root / "out" / shard["name"]
            self.assertEqual(shard["sha256"], merge_lora.sha256_file(path))
            merged |= load_file(path)
        self.assertEqual(merged.keys(), self.base.keys())
        for key, weight in self.base.items():
            expected = weight.double()
            if key in expected_qwen35_lora_keys():
                name = "base_model.model." + key.removesuffix(".weight")
                expected += 2 * self.adapter[f"{name}.lora_B.weight"].double() @ self.adapter[f"{name}.lora_A.weight"].double()
            expected_dtype = torch.float32 if (key not in expected_qwen35_lora_keys() and weight.dtype == torch.float32) else torch.float16
            self.assertEqual(merged[key].dtype, expected_dtype)
            torch.testing.assert_close(merged[key].double(), expected, rtol=2e-3, atol=1e-5)
        config = json.loads((self.root / "out/config.json").read_text())
        self.assertEqual(config["text_config"]["dtype"], "float16")
        self.assertTrue((self.root / "out/tokenizer.json").is_file())

    def test_adapter_without_base_weight_is_refused(self):
        path = self.root / "base/model.safetensors.index.json"
        index = json.loads(path.read_text())
        del index["weight_map"]["model.language_model.layers.0.mlp.up_proj.weight"]
        path.write_text(json.dumps(index))
        with self.assertRaisesRegex(ValueError, "no base weight"):
            self.run_merge()
        self.assertFalse((self.root / "out").exists())

    def test_incomplete_adapter_and_used_output_are_refused(self):
        (self.root / "out").mkdir()
        (self.root / "out/keep.txt").write_text("x")
        with self.assertRaisesRegex(ValueError, "not empty"):
            self.run_merge()
        write_adapter(self.root / "adapter", list(self.adapter)[2:])
        (self.root / "out/keep.txt").unlink()
        with self.assertRaisesRegex(ValueError, "adapter verification failed"):
            self.run_merge()


if __name__ == "__main__":
    unittest.main()
