from __future__ import annotations

import contextlib
import importlib.machinery
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))  # for `python -m unittest tests/test_train.py`

import support
from support import REPO_ROOT, needs_torch

from svmini import __version__, cli
from svmini.lora import V1_ABLATION, verify_adapter_safetensors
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


class CommandLineTest(unittest.TestCase):
    def run_cli(self, *arguments):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            try:
                code = cli.main(list(arguments))
            except SystemExit as stopped:
                code = stopped.code
        return code, output.getvalue()

    def test_prove_help(self):
        code, output = self.run_cli("prove", "--help")
        self.assertEqual(code, 0)
        self.assertTrue(output.startswith("usage: svmini prove"), output)
        self.assertIn("--max-checks", output)

    def test_prove_gets_its_arguments_untouched(self):
        arguments = ["--out", "b.antt", "--max-checks", "3", "--", "-a.antt"]
        with mock.patch("svmini.prover.main_prove", return_value=1) as prove:
            self.assertEqual(self.run_cli("prove", *arguments)[0], 1)
            with mock.patch.object(sys, "argv", ["svmini", "prove", *arguments]):
                self.assertEqual(cli.main(), 1)
        self.assertEqual(prove.call_args_list, [mock.call(arguments)] * 2)

    def test_the_other_commands_still_work(self):
        self.assertEqual(self.run_cli("--version"), (0, f"svmini {__version__}\n"))
        code, output = self.run_cli("--help")
        self.assertEqual(code, 0)
        for command in ("prove", "signatures", "eval"):
            self.assertIn(command, output)
        for command in ("signatures", "eval"):
            self.assertEqual(self.run_cli(command), (2, f"svmini {command}: not implemented in {__version__}\n"))
        self.assertEqual(self.run_cli()[0], 2)


@needs_torch
class ChunkedHeadTest(unittest.TestCase):
    """The loss of `supervised_loss_sum` against one cross entropy over all logits."""

    VOCAB = 61

    def setUp(self):
        import torch

        class Backbone(torch.nn.Module):
            def __init__(self, vocab):
                super().__init__()
                self.embed = torch.nn.Embedding(vocab, 16)
                self.mix = torch.nn.Linear(16, 16)

            def forward(self, input_ids, attention_mask, use_cache):
                states = torch.tanh(self.mix(self.embed(input_ids))) * attention_mask.unsqueeze(-1)
                return types.SimpleNamespace(last_hidden_state=states.cumsum(dim=1) / 8)

        class Toy(torch.nn.Module):
            def __init__(self, vocab):
                super().__init__()
                self.model = Backbone(vocab)
                self.lm_head = torch.nn.Linear(16, vocab, bias=False)

        torch.manual_seed(0)
        self.model = Toy(self.VOCAB)
        examples = [example(length, seed) for seed, length in enumerate([70, 41, 12])]
        for one in examples:  # the shared helper makes ids up to 122
            one.input_ids[:] = [i % self.VOCAB for i in one.input_ids]
            one.labels[:] = [i if i == IGNORE_INDEX else i % self.VOCAB for i in one.labels]
        [self.batch] = build_length_bucketed_batches(examples, 1000, 8, pad_token_id=0)
        self.supervised = sum(train.count_supervised(one.labels) for one in examples)

    def gradients(self, loss):
        self.model.zero_grad(set_to_none=True)
        loss.backward()
        return {name: p.grad.clone() for name, p in self.model.named_parameters()}

    def unchunked(self):
        import torch

        ids, mask, labels = (torch.tensor(self.batch[key]) for key in ("input_ids", "attention_mask", "labels"))
        logits = self.model.lm_head(self.model.model(ids, mask, False).last_hidden_state[:, :-1])
        return torch.nn.functional.cross_entropy(
            logits.float().flatten(0, 1), labels[:, 1:].flatten(), ignore_index=IGNORE_INDEX, reduction="sum"
        )

    def test_loss_and_gradients_match_the_unchunked_sum(self):
        import torch

        expected = self.unchunked()
        expected_gradients = self.gradients(expected)
        self.assertGreater(min(float(g.abs().max()) for g in expected_gradients.values()), 0)
        for chunk_size in (1, 7, self.supervised - 1, self.supervised, train.LM_HEAD_CHUNK_SIZE):
            with self.subTest(chunk_size=chunk_size):
                loss = train.supervised_loss_sum(self.model, self.batch, "cpu", chunk_size=chunk_size)
                torch.testing.assert_close(loss, expected, rtol=1e-5, atol=1e-5)
                torch.testing.assert_close(self.gradients(loss), expected_gradients, rtol=1e-5, atol=1e-5)

    def test_no_logits_outlive_their_chunk(self):
        import torch

        calls, kept = [], []
        self.model.lm_head.register_forward_hook(lambda module, inputs, output: calls.append(tuple(output.shape)))

        def keep(tensor):
            kept.append(tuple(tensor.shape))
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(keep, lambda tensor: tensor):
            loss = train.supervised_loss_sum(self.model, self.batch, "cpu", chunk_size=8)
        # Rows are counted over the whole batch, so a larger batch does not make a larger chunk.
        self.assertEqual(sum(rows for rows, _ in calls), self.supervised)
        self.assertLessEqual(max(rows for rows, _ in calls), 8)
        self.assertTrue(kept)
        self.assertFalse([shape for shape in kept if shape[-1:] == (self.VOCAB,)], "logits are kept for the backward pass")
        forward_calls = len(calls)
        loss.backward()
        self.assertEqual(len(calls), 2 * forward_calls)

        kept.clear()
        with torch.autograd.graph.saved_tensors_hooks(keep, lambda tensor: tensor):
            self.unchunked()
        self.assertTrue([shape for shape in kept if shape[-1:] == (self.VOCAB,)], "the check above cannot see logits")


@needs_torch
class OffloadTest(unittest.TestCase):
    def setUp(self):
        support.tokenizer_path()  # skips without transformers

    def test_only_the_vision_tower_moves(self):
        import torch

        model = tiny_model()
        before = {name: (id(p), p.device) for name, p in model.named_parameters()}
        with mock.patch.object(torch.nn.Module, "to", autospec=True) as moved, mock.patch("torch.cuda.empty_cache") as emptied:
            self.assertTrue(train.offload_visual(model, "hf"))
        moved.assert_called_once_with(model.model.visual, "cpu")  # neither model.language_model nor lm_head
        emptied.assert_called_once_with()
        self.assertEqual({name: (id(p), p.device) for name, p in model.named_parameters()}, before)

    def test_nothing_moves_for_other_models(self):
        import torch

        with mock.patch.object(torch.nn.Module, "to", autospec=True) as moved:
            self.assertFalse(train.offload_visual(tiny_model(), "unsloth"))
            self.assertFalse(train.offload_visual(torch.nn.Linear(2, 2), "hf"))
        moved.assert_not_called()

    def test_text_training_never_touches_the_vision_tower(self):
        """Tensors on the meta device have no data, so any use of the tower would fail or change the result."""
        import torch

        [batch] = build_length_bucketed_batches([example(40, 0), example(25, 1)], 1000, 8, 0)
        results = []
        for device in ("cpu", "meta"):
            model = tiny_model().train()
            model.model.visual.to(device)
            loss = train.supervised_loss_sum(model, batch, "cpu")
            loss.backward()
            results.append([loss.detach(), *(p.grad for p in model.model.language_model.parameters())])
        self.assertEqual({p.device.type for p in model.model.visual.parameters()}, {"meta"})
        torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)


@needs_torch
class KernelReportTest(unittest.TestCase):
    def setUp(self):
        support.tokenizer_path()  # skips without transformers
        self.model = tiny_model()  # here, so that transformers is never first imported next to the fake package

    def install_fake_fla(self):
        """The import layout of flash-linear-attention, with a function that refuses to run."""
        names = ("fla", "fla.ops", "fla.ops.gated_delta_rule")
        modules = {name: types.ModuleType(name) for name in names}
        modules["fla"].__spec__ = importlib.machinery.ModuleSpec("fla", None)

        def chunk_gated_delta_rule(q, k, v, g, beta):
            raise AssertionError("the report must not run the kernel")

        chunk_gated_delta_rule.__module__ = "fla.ops.gated_delta_rule.chunk"
        modules[names[-1]].chunk_gated_delta_rule = chunk_gated_delta_rule
        self.enterContext(mock.patch.dict(sys.modules, modules))
        return chunk_gated_delta_rule

    def model_with(self, *, on_layer=None, **functions):
        import torch

        modeling = types.ModuleType("fake_modeling")
        vars(modeling).update(functions)
        layer_class = type("DeltaNet", (torch.nn.Module,), {"__module__": "fake_modeling"})
        layer = layer_class()
        layer.in_proj_qkv = torch.nn.Linear(2, 2)
        layer.chunk_gated_delta_rule = on_layer
        self.enterContext(mock.patch.dict(sys.modules, {"fake_modeling": modeling}))
        return torch.nn.Sequential(layer)

    @unittest.skipIf(importlib.util.find_spec("fla"), "fla is installed")
    def test_reference_implementation(self):
        report = train.fla_kernel_report(self.model)
        self.assertEqual((report["fla_installed"], report["fast_path_active"]), (False, False))
        self.assertEqual(report["chunk_gated_delta_rule"], "torch reference implementation")

    @unittest.skipIf(importlib.util.find_spec("fla"), "fla is installed")
    def test_installed_is_not_the_same_as_active(self):
        kernel = self.install_fake_fla()
        report = train.fla_kernel_report(self.model)  # transformers was imported without this package
        self.assertEqual((report["fla_installed"], report["fast_path_active"]), (True, False))
        for model in (self.model_with(on_layer=kernel), self.model_with(chunk_gated_delta_rule=kernel)):
            self.assertIs(train.fla_kernel_report(model)["fast_path_active"], True)

    def test_kernel_behind_the_wrapper_of_transformers(self):
        try:
            from transformers.integrations.hub_kernels import use_kernel_func_from_hub_with_fallback as wrap
        except ImportError:
            self.skipTest("this version of transformers has no wrapper")

        def torch_chunk_gated_delta_rule(query, key, value, g, beta):
            return query

        self.install_fake_fla()
        wrapped = wrap("chunk_gated_delta_rule", "fla")(torch_chunk_gated_delta_rule)
        report = train.fla_kernel_report(self.model_with(torch_chunk_gated_delta_rule=wrapped))
        self.assertEqual(report["chunk_gated_delta_rule"], "fla.ops.gated_delta_rule.chunk")
        self.assertIs(report["fast_path_active"], True)


@needs_torch
class TrainReportTest(unittest.TestCase):
    def test_gpu_report(self):
        """`run_training` with the GPU, the weights and the optimizer replaced."""
        import torch

        support.tokenizer_path()

        def two_epochs(*args, on_step, on_epoch, **options):
            state = train.TrainState(tokens=50, max_length=6144, max_batch_size=2, gradient_accumulation_steps=8)
            for _ in range(2):
                state.step += 3
                on_step(state)
                state.epoch += 1
                on_epoch(state)
            return state

        loop = mock.Mock(side_effect=two_epochs)
        memory = mock.Mock(side_effect=[8657 * 2**20, 8021 * 2**20])
        cuda = {
            "is_available": lambda: True, "get_device_capability": lambda index: (8, 9), "get_device_name": lambda index: "stub",
            "memory_allocated": memory, "max_memory_allocated": lambda: 12000 * 2**20,
        }  # fmt: skip
        with tempfile.TemporaryDirectory() as folder, contextlib.ExitStack() as stack:
            output = io.StringIO()
            for name, value in cuda.items():
                stack.enter_context(mock.patch.object(torch.cuda, name, value))
            stack.enter_context(mock.patch.object(train, "load_base_model", lambda *a: tiny_model()))
            stack.enter_context(mock.patch.object(train, "attach_lora", lambda model, cfg, **options: model))
            stack.enter_context(mock.patch.object(train, "save_adapter", lambda model, path, profile: {"path": path.name}))
            stack.enter_context(mock.patch.object(train, "train_loop", loop))
            stack.enter_context(contextlib.redirect_stdout(output))
            stack.enter_context(contextlib.redirect_stderr(output))
            arguments = ["--config", CONFIG, "--train-file", FIXTURE, "--out-dir", folder]
            arguments += ["--tokenizer-path", support.tokenizer_path(), "--lm-head-chunk-size", 64]
            code = train.main([str(argument) for argument in arguments])
            self.assertEqual(code, 0, output.getvalue())
            report = json.loads(Path(folder, "train-report.json").read_text())
        self.assertEqual((report["vram_before_offload_mib"], report["vram_after_offload_mib"]), (8657, 8021))
        self.assertIs(report["visual_offloaded_to_cpu"], True)
        self.assertEqual(report["backend"], "hf")  # the default, also where unsloth is installed
        self.assertEqual(
            [(saved["path"], saved["step"], saved["finished_epochs"]) for saved in report["checkpoints"]],
            [("checkpoint-epoch-1", 3, 1), ("checkpoint-epoch-2", 6, 2)],
        )
        self.assertEqual(report["adapter"], {"path": "adapter"})
        self.assertEqual((report["max_batch_size_used"], report["gradient_accumulation_steps_used"]), (2, 8))
        self.assertEqual(loop.call_args.kwargs["lm_head_chunk_size"], report["lm_head_chunk_size"])
        self.assertEqual(report["lm_head_chunk_size"], 64)
        self.assertEqual(
            report["fla_kernel"].keys(), {"fla_installed", "fla_version", "chunk_gated_delta_rule", "fast_path_active"}
        )
        self.assertEqual(report["data"]["mask_verified_turns"], report["data"]["assistant_turns"])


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
        batches = build_length_bucketed_batches(self.examples, 96, 4, 0)
        self.assertEqual(state.step, 3 * -(-len(batches) // 4))
        self.assertEqual((state.max_batch_size, state.gradient_accumulation_steps, state.oom_fallbacks), (4, 4, []))
        self.assertEqual(state.tokens, 3 * sum(len(e.input_ids) for e in self.examples))
        self.assertLess(state.loss_history[-1]["loss"], state.loss_history[0]["loss"])
        self.assertEqual(self.loop(tiny_model(), max_steps=2).step, 2)

    def out_of_memory_if(self, condition):
        """Make every batch fail for which `condition(rows, width)` is true."""
        import torch

        original = train.supervised_loss_sum

        def limited(model, batch, device, **options):
            if condition(len(batch["input_ids"]), len(batch["input_ids"][0])):
                raise torch.OutOfMemoryError("simulated")
            return original(model, batch, device, **options)

        return mock.patch.object(train, "supervised_loss_sum", limited)

    def test_ladder_of_the_real_config(self):
        """Every setting for 6144 tokens comes before the first one that drops a proof."""
        ladder = [tuple(vars(limits).values()) for limits in train.memory_ladder(train.load_config(CONFIG))]
        self.assertEqual(
            ladder, [(6144, 8192, 4), (6144, 6144, 2), (6144, 6144, 1), (4096, 4096, 1), (3072, 3072, 1)]
        )

    def test_out_of_memory_shrinks_batches_before_it_drops_examples(self):
        self.examples *= 6
        self.cfg["epochs"] = 1
        planned = self.loop(tiny_model())
        tokens = sum(len(example.input_ids) for example in self.examples)
        for size, condition in {2: lambda rows, width: rows * width > 50, 1: lambda rows, width: rows > 1}.items():
            with self.subTest(size), self.out_of_memory_if(condition):
                state = self.loop(tiny_model())
                self.assertEqual((state.max_length, state.max_tokens_per_batch, state.max_batch_size), (48, 48, size))
                self.assertEqual((state.dropped_by_oom_fallback, state.tokens), (0, tokens))
                # Smaller batches, more of them per update: the number of examples per update stays the same.
                self.assertGreater(state.gradient_accumulation_steps, planned.gradient_accumulation_steps)
                self.assertAlmostEqual(state.step, planned.step, delta=1)
                self.assertEqual([limits["max_batch_size"] for limits in state.oom_fallbacks], [4, 2][: 3 - size])

    def test_long_examples_are_dropped_last(self):
        with self.out_of_memory_if(lambda rows, width: width > 35):
            state = self.loop(tiny_model())
        self.assertEqual((state.max_length, state.max_batch_size, state.dropped_by_oom_fallback), (32, 1, 2))
        self.assertEqual(
            [(limits["max_length"], limits["max_batch_size"]) for limits in state.oom_fallbacks], [(48, 4), (48, 2), (48, 1)]
        )
        with self.out_of_memory_if(lambda rows, width: width > 5), self.assertRaisesRegex(train.TrainError, "at every setting"):
            self.loop(tiny_model())

    def test_out_of_memory_after_the_first_update_stops_the_run(self):
        steps = []
        with self.out_of_memory_if(lambda rows, width: bool(steps)):
            with self.assertRaisesRegex(train.TrainError, "after update 1 had started"):
                self.loop(tiny_model(), on_step=lambda state: steps.append(state.step))
        self.assertEqual(steps, [1])

    def test_out_of_memory_inside_the_first_update_stops_the_run(self):
        """Some weights may have changed by then, so smaller batches cannot start from them."""
        import torch

        update = mock.Mock(side_effect=torch.OutOfMemoryError("simulated"))
        with mock.patch.object(torch.optim.AdamW, "step", update):
            with self.assertRaisesRegex(train.TrainError, "after update 1 had started"):
                self.loop(tiny_model())
        update.assert_called_once()

    def test_probe_runs_the_worst_batches_before_any_update(self):
        def batch(rows, width, supervised):
            return {"input_ids": [[5] * width] * rows, "labels": [[5] * supervised + [IGNORE_INDEX] * (width - supervised)] * rows}

        most_tokens, widest, most_supervised, small = batch(4, 20, 1), batch(1, 60, 1), batch(3, 20, 19), batch(1, 9, 5)
        worst = train.worst_batches([small, most_supervised, widest, most_tokens])
        self.assertEqual(worst, [most_tokens, widest, most_supervised])
        self.assertEqual(train.worst_batches([small]), [small])

        model = tiny_model()
        before = model.lm_head.weight.detach().clone()
        original, seen = train.supervised_loss_sum, []

        def recorded(model, batch, device, **options):
            seen.append((batch["input_ids"], bool((model.lm_head.weight == before).all())))
            return original(model, batch, device, **options)

        with mock.patch.object(train, "supervised_loss_sum", recorded):
            self.loop(model, max_steps=1)
        worst = train.worst_batches(build_length_bucketed_batches(self.examples, 96, 4, 0))
        self.assertEqual(seen[: len(worst)], [(batch["input_ids"], True) for batch in worst])
        self.assertFalse(bool((model.lm_head.weight == before).all()))

    def test_probe_does_not_change_the_result(self):
        """Its gradients are thrown away. The tiny model has no dropout, so nothing else could differ."""
        import torch

        with_probe, without = tiny_model(), tiny_model()
        self.loop(with_probe, max_steps=2)
        with mock.patch.object(train, "worst_batches", lambda batches: []):
            self.loop(without, max_steps=2)
        torch.testing.assert_close(with_probe.lm_head.weight, without.lm_head.weight, rtol=0, atol=0)

    def test_every_finished_epoch_is_reported(self):
        epochs = []
        self.loop(tiny_model(), on_epoch=lambda state: epochs.append((state.epoch, state.step)))
        self.assertEqual(epochs, [(1, 1), (2, 2), (3, 3)])
        self.examples *= 6
        epochs.clear()
        self.loop(tiny_model(), max_steps=1, on_epoch=lambda state: epochs.append(state.epoch))
        self.assertEqual(epochs, [])  # cut off in the first epoch

    @unittest.skipUnless(support.HAVE_PEFT, "peft is not installed")
    def test_ablation_adapter_with_real_peft(self):
        cfg = train.load_config(REPO_ROOT / "configs/s1b_v1_mask_fix.json")
        with tempfile.TemporaryDirectory() as folder:
            model = train.attach_lora(tiny_model(32), cfg)
            self.loop(model, max_steps=2)
            saved = train.save_adapter(model, Path(folder, "adapter"), cfg["lora_profile"])
            self.assertEqual((saved["lora_pairs"], saved["lora_tensors"]), (128, 256))
            self.assertTrue(verify_adapter_safetensors(folder + "/adapter", V1_ABLATION).passed)
            self.assertFalse(verify_adapter_safetensors(folder + "/adapter").passed)
            train.attach_lora(tiny_model(32), cfg, resume_adapter=Path(folder, "adapter"))
            with self.assertRaisesRegex(ValueError, "adapter verification failed"):
                train.attach_lora(tiny_model(32), self.cfg, resume_adapter=Path(folder, "adapter"))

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
