from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import support
from support import REPO_ROOT, needs_torch

from svmini.lora import verify_adapter_safetensors
from svmini.masking import IGNORE_INDEX, TokenizedConversation, build_length_bucketed_batches
import train

CONFIG = REPO_ROOT / "configs/sft_s2.json"
FIXTURE = REPO_ROOT / "tests/fixtures/smoke_train.jsonl"


def tiny_model(layers=4):
    """Randomly initialized Qwen3.5 with the real layer pattern and very small matrices."""
    import torch
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    torch.manual_seed(0)
    text = {
        "vocab_size": 128, "hidden_size": 32, "intermediate_size": 48, "num_hidden_layers": layers,
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16,
        "linear_key_head_dim": 8, "linear_value_head_dim": 8, "linear_num_key_heads": 2, "linear_num_value_heads": 4,
        "layer_types": ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(layers)],
        "eos_token_id": 1, "tie_word_embeddings": True,
        "rope_parameters": {
            "rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
            "mrope_section": [1, 1, 0], "mrope_interleaved": True,
        },
    }  # fmt: skip
    vision = {"depth": 1, "hidden_size": 16, "intermediate_size": 16, "num_heads": 2, "out_hidden_size": 32}
    config = Qwen3_5Config(text_config=text, vision_config=vision, tie_word_embeddings=True)
    return Qwen3_5ForConditionalGeneration(config).float()


def example(length, seed):
    ids = [3 + (seed * 31 + 7 * i * i) % 120 for i in range(length)]
    prompt = length // 2
    return TokenizedConversation(ids, [IGNORE_INDEX] * prompt + ids[prompt:], [(prompt, length)])


class ScheduleTest(unittest.TestCase):
    def test_warmup_then_cosine(self):
        rates = [train.learning_rate(step, 100, 1e-4, 0.1) for step in range(100)]
        self.assertAlmostEqual(rates[0], 1e-5)
        self.assertAlmostEqual(rates[9], 1e-4)
        self.assertEqual(max(rates), rates[9])
        self.assertEqual(rates[10:], sorted(rates[10:], reverse=True))
        self.assertAlmostEqual(rates[55], 5e-5)
        self.assertLess(rates[99], 1e-7)


class SmokeTest(unittest.TestCase):
    def run_main(self, rows=None, *extra):
        with tempfile.TemporaryDirectory() as folder:
            train_file = FIXTURE
            if rows is not None:
                train_file = Path(folder, "train.jsonl")
                train_file.write_text("".join(json.dumps(row) + "\n" for row in rows))
            arguments = ["--smoke-local", "--config", CONFIG, "--train-file", train_file, "--out-dir", folder]
            arguments += ["--tokenizer-path", support.tokenizer_path(), *extra]
            output = io.StringIO()
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
                code = train.main([str(argument) for argument in arguments])
            report = Path(folder, "train-smoke-report.json")
            return code, output.getvalue(), json.loads(report.read_text()) if report.exists() else None

    def test_smoke_report(self):
        code, output, report = self.run_main()
        self.assertEqual(code, 0, output)
        self.assertIn("passed: true", output)
        self.assertIs(report["passed"], True)
        data = report["data"]
        self.assertEqual((data["examples_kept"], data["examples_mask_verified"]), (3, 3))
        self.assertEqual((data["assistant_turns"], data["mask_verified_turns"]), (5, 5))

    def test_overlong_examples_are_counted(self):
        code, output, report = self.run_main(None, "--max-length", "80")
        self.assertEqual(code, 0, output)
        data = report["data"]
        self.assertGreater(data["examples_dropped_overlong"], 0)
        self.assertEqual(data["examples_kept"] + data["examples_dropped_overlong"], 3)

    def test_one_bad_row_stops_the_run(self):
        good = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "refl"}]}
        bad_rows = {
            "mask cannot be exact": {"messages": [good["messages"][0], {"role": "assistant", "content": "e\u0301"}]},
            "held-out split": good | {"split": "dev"},
            "not verified": good | {"verified": False},
            "not licensed": good | {"rights": {"training_allowed": False}},
        }
        for name, bad in bad_rows.items():
            with self.subTest(name):
                code, output, report = self.run_main([good, bad, good])
                self.assertEqual(code, 1)
                self.assertIn("passed: false", output)
                self.assertIsNone(report)


@needs_torch
class TrainLoopTest(unittest.TestCase):
    def setUp(self):
        support.tokenizer_path()  # skips without transformers
        self.cfg = json.loads(CONFIG.read_text()) | {"max_length": 48, "max_tokens_per_batch": 96, "lr": 1e-2}
        self.cfg |= {"oom_fallback_lengths": [32, 16], "epochs": 3}
        self.examples = [example(length, seed) for seed, length in enumerate([40, 9, 25, 31, 12, 18, 44, 22])]

    def loop(self, model, **options):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return train.train_loop(model, self.examples, self.cfg, device="cpu", pad_token_id=0, **options)

    def test_padded_batch_equals_separate_examples(self):
        """No recurrent or attention state leaks between rows or in from padding."""
        import torch

        model = tiny_model().eval()
        [batch] = build_length_bucketed_batches(self.examples[:4], 1000, 8, pad_token_id=0)
        with torch.no_grad():
            together = train.supervised_loss_sum(model, batch, "cpu")
            alone = sum(
                train.supervised_loss_sum(model, build_length_bucketed_batches([one], 1000, 1, 0)[0], "cpu")
                for one in self.examples[:4]
            )
            ids = torch.tensor([self.examples[0].input_ids])
            labels = torch.tensor([self.examples[0].labels])
            reference = model(input_ids=ids, labels=labels).loss * train.count_supervised(self.examples[0].labels)
            single = train.supervised_loss_sum(model, build_length_bucketed_batches(self.examples[:1], 1000, 1, 0)[0], "cpu")
        torch.testing.assert_close(together, alone, rtol=1e-5, atol=1e-4)
        torch.testing.assert_close(single, reference, rtol=1e-5, atol=1e-4)

    def test_loss_falls_and_steps_match_the_plan(self):
        state = self.loop(tiny_model())
        batches = build_length_bucketed_batches(self.examples, 96, 8, 0)
        self.assertEqual(state.step, 3 * -(-len(batches) // 2))
        self.assertEqual(state.tokens, 3 * sum(len(e.input_ids) for e in self.examples))
        self.assertLess(state.loss_history[-1]["loss"], state.loss_history[0]["loss"])
        self.assertEqual(self.loop(tiny_model(), max_steps=2).step, 2)

    def with_memory_limit(self, limit):
        import torch

        original = train.supervised_loss_sum

        def limited(model, batch, device):
            if len(batch["input_ids"][0]) > limit:
                raise torch.OutOfMemoryError("simulated")
            return original(model, batch, device)

        return mock.patch.object(train, "supervised_loss_sum", limited)

    def test_out_of_memory_drops_long_examples(self):
        with self.with_memory_limit(35):
            state = self.loop(tiny_model())
        self.assertEqual((state.max_length, state.dropped_by_oom_fallback), (32, 2))
        self.assertEqual(state.oom_fallbacks, [{"step": 0, "max_length": 48}])
        with self.with_memory_limit(5), self.assertRaisesRegex(train.TrainError, "out of memory"):
            self.loop(tiny_model())

    @unittest.skipUnless(support.HAVE_PEFT, "peft is not installed")
    def test_train_save_resume_and_merge(self):
        """The full path with real PEFT on a tiny 32-layer model."""
        import torch
        from transformers import Qwen3_5ForConditionalGeneration

        import merge_lora

        with tempfile.TemporaryDirectory() as folder:
            base_dir, out_dir = Path(folder, "base"), Path(folder, "merged")
            tiny_model(32).save_pretrained(base_dir, max_shard_size="500KB")
            model = train.attach_lora(tiny_model(32), self.cfg)
            with self.assertRaisesRegex(train.TrainError, "never received an update"):
                train.save_adapter(model, Path(folder, "untrained"))
            self.loop(model, max_steps=2)
            saved = train.save_adapter(model, Path(folder, "adapter"))
            self.assertEqual((saved["lora_pairs"], saved["lora_tensors"]), (248, 496))
            self.assertTrue(verify_adapter_safetensors(folder + "/adapter").passed)

            resumed = train.attach_lora(tiny_model(32), self.cfg, resume_adapter=Path(folder, "adapter"))
            merge_lora.merge_checkpoint(base_dir, Path(folder, "adapter"), out_dir, save_dtype="float32")
            merged = Qwen3_5ForConditionalGeneration.from_pretrained(out_dir, dtype=torch.float32)
            ids = torch.tensor([self.examples[0].input_ids])
            with torch.no_grad():
                expected = model.eval()(input_ids=ids).logits
                base = tiny_model(32).eval()(input_ids=ids).logits
                torch.testing.assert_close(resumed.eval()(input_ids=ids).logits, expected, rtol=1e-4, atol=1e-4)
                torch.testing.assert_close(merged.eval()(input_ids=ids).logits, expected, rtol=1e-3, atol=1e-3)
            self.assertGreater(float((base - expected).abs().max()), 0.01)


if __name__ == "__main__":
    unittest.main()
