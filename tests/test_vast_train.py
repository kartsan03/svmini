"""The rented training run without a network, a rental or a GPU: limits, search, remote job, download and destruction."""
from __future__ import annotations

import contextlib
import gzip
import io
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))  # for a run by file name, without discovery
from support import REPO_ROOT, needs_torch, write_adapter

import eval_s1b_tools
import freeze_benchmarks
import hygiene_check
import vast_gguf as vast
import vast_train as train

from svmini.constants import BASE_MODEL_REVISION, LORA_ALPHA, LORA_R, RATTLE_COMMIT
from svmini.lora import LORA_PROFILES, V1_ABLATION, V2_FULL, expected_qwen35_lora_keys
from svmini.self_train import keep_dpo

HF_V1 = f"{train.V1_HF_REPO}@{train.V1_HF_REVISION}"
GOOD = {"compute_cap": 860, "gpu_ram": 24576, "cuda_max_good": 13.0, "geolocation": "SE", "gpu_name": "RTX 3090"}


def adapter_at(folder: Path, profile: str = V2_FULL) -> Path:
    keys = [f"base_model.model.{key.removesuffix('.weight')}.lora_{side}.weight" for key in expected_qwen35_lora_keys(profile) for side in "AB"]
    layout = LORA_PROFILES[profile]
    return write_adapter(folder, keys, rank=layout.r, lora_alpha=layout.lora_alpha)


class TemporaryFolder(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def quiet(self):
        """Captured output, as `.getvalue()` of the returned pair."""
        out, err = io.StringIO(), io.StringIO()
        stack = contextlib.ExitStack()
        stack.enter_context(contextlib.redirect_stdout(out))
        stack.enter_context(contextlib.redirect_stderr(err))
        self.addCleanup(stack.close)
        return out, err

    def inputs(self) -> dict[str, str]:
        """Flags with a small file behind each of them."""
        files = {"antt-gz": gzip.compress(b"#!/bin/sh\necho antt 1\n"), "train-s1": b"{}\n", "train-s1b": b"{}\n", "s3-pool": b"{}\n"}
        for name, data in files.items():
            (self.root / name).write_bytes(data)
        return {name: str(self.root / name) for name in files}


def arguments(stage, **given) -> mock.Mock:
    """What the command line leaves for a stage, with nothing but the defaults beside `given`."""
    names = (
        "s3_rounds", "resume_adapter", "v1_adapter", "s1b_adapter", "merged_dir", "model_label", "thinking_mode", "think_budget", "antt_gz",
        "train_s1", "train_s1b", "s3_pool", "pairs_file", "v1_test_split",
    )
    return mock.Mock(**dict.fromkeys(names) | {"stage": stage, "skip_v1": False, "v1_hf_repo": train.V1_HF_REPO, "max_hours": 4.0} | given)


def value(words, flag) -> str:
    return words[words.index(flag) + 1]


def flags(options) -> list[str]:
    return [part for name, value in options.items() for part in ([f"--{name}"] if value is True else [f"--{name}", str(value)])]


# ---- before anything is rented


class LimitTest(TemporaryFolder):
    REFUSED = (
        ["--max-dph", "0.351"], ["--max-dph", "0.36"], ["--max-dph", "1"], ["--max-dph", "0"], ["--max-dph", "-1"], ["--max-dph", "nan"],
        ["--max-cost", "2.01"], ["--max-cost", "50"], ["--max-cost", "0"], ["--max-cost", "-1"], ["--max-cost", "nan"], ["--max-cost", "inf"],
        ["--max-cost", "1.00"],  # four hours could cost more than that
        ["--max-hours", "4.6"], ["--max-hours", "0"], ["--max-hours", "0.25"], ["--max-hours", "nan"], ["--max-hours", "inf"],
        ["--min-vram", "16"], ["--min-vram", "nan"], ["--cuda-min", "12.4"], ["--cuda-min", "nan"],
    )

    def test_every_mode_refuses_what_is_over_the_limits(self):
        _, err = self.quiet()
        script = self.root / "script.py"
        rental = flags(self.inputs() | {"out-dir": self.root / "out", "skip-v1": True, "vastai-bin": sys.executable})
        with mock.patch.object(subprocess, "run") as run, mock.patch.object(subprocess, "Popen") as popen:
            for refused in self.REFUSED:
                for mode in (["--dry-run"], ["--emit-remote-script", str(script)], rental):
                    with self.subTest(refused=refused, mode=mode[0]), self.assertRaises(SystemExit) as stopped:
                        train.main(["--stage", "all", *refused, *mode])
                    self.assertEqual(stopped.exception.code, 2)
        run.assert_not_called()
        popen.assert_not_called()
        self.assertFalse(script.exists())
        self.assertIn("--max-dph 0.36 is refused: the limit is $0.35 per hour", err.getvalue())
        self.assertIn("--max-cost 2.01 is refused: the limit is $2.00", err.getvalue())

    def test_limits_themselves_are_allowed(self):
        self.quiet()
        for allowed in (["--max-dph", "0.35", "--max-hours", "4.5"], ["--max-cost", "1", "--max-hours", "1.7"], ["--min-vram", "23"]):
            with self.subTest(allowed=allowed):
                self.assertEqual(train.main(["--stage", "s1b", "--dry-run", *allowed]), 0)

    def test_the_rental_checks_the_limits_itself(self):
        parsed = mock.Mock(max_dph=0.36, max_hours=1.0, max_cost=2.0, min_vram=24, cuda_min=13.0)
        with mock.patch.object(subprocess, "run") as run, self.assertRaisesRegex(ValueError, "max-dph"):
            train.rent_and_train(parsed)
        run.assert_not_called()


class SearchTest(unittest.TestCase):
    def arguments(self, **options):
        return mock.Mock(**{"max_dph": 0.35, "min_vram": 24, "cuda_min": 13.0, "vastai_bin": "vastai"} | options)

    def test_the_query_asks_for_native_bf16_in_the_unit_of_the_client(self):
        query = train.search_command(24, 13.0)[2].split()
        for term in ("gpu_ram>=24", "compute_cap>=800", "cuda_vers>=13.0", "disk_space>=80", "reliability>=0.98", "num_gpus=1"):
            self.assertIn(term, query)
        self.assertIn("gpu_ram>=32", train.search_command(32, 13.0)[2].split())

    def test_each_offer_is_compared_again(self):
        offers = {
            "RTX 3090": {}, "RTX 4090": {"compute_cap": 890, "gpu_ram": 24564, "dph_total": 0.35},
            "RTX PRO 4000": {"compute_cap": 1200, "gpu_ram": 24467, "dph_total": 0.30, "cuda_max_good": 13.1},
        }
        unfit = {
            "Tesla P40": {"compute_cap": 610}, "Tesla V100": {"compute_cap": 700, "gpu_ram": 32768}, "Titan RTX": {"compute_cap": 750},
            "L4": {"compute_cap": 890, "gpu_ram": 23034}, "RTX 3080": {"gpu_ram": 10240}, "too dear": {"dph_total": 0.351},
            "free": {"dph_total": 0}, "old driver": {"cuda_max_good": 12.8}, "excluded place": {"geolocation": "Hunan, CN"},
            "says no capability": {"compute_cap": None}, "says no memory": {"gpu_ram": None}, "says no price": {"dph_total": None},
        }
        everything = [GOOD | {"id": name, "dph_total": 0.20} | changes for name, changes in (unfit | offers).items()]
        with mock.patch.object(vast, "vast", return_value=everything):
            found = train.find_offers(self.arguments())
            self.assertEqual([offer["id"] for offer in found], ["RTX 3090", "RTX PRO 4000", "RTX 4090"])  # cheapest first
            self.assertIn("L4", [offer["id"] for offer in train.find_offers(self.arguments(min_vram=23))])
        with mock.patch.object(vast, "vast", return_value=[GOOD | {"dph_total": 0.2, "compute_cap": 700}]):
            with self.assertRaisesRegex(vast.VastError, "no card with native BF16"):
                train.find_offers(self.arguments())


def eval_vllm_benchmarks() -> tuple[str, ...]:
    from svmini.eval_engine import BENCHMARK_FILES

    return tuple(BENCHMARK_FILES)


class PlanTest(TemporaryFolder):
    STEPS = {
        "eval_baselines": {"eval_vllm.py"},
        "s2_sft": {"train.py", "merge_lora.py", "eval_vllm.py"},
        "s1b": {"train.py", "eval_vllm.py"},
        "s3_round": {"merge_lora.py", "eval_vllm.py", "run_s3_round.py"},
        "dpo": {"train_dpo.py", "merge_lora.py", "eval_vllm.py"},
        "eval_final": {"merge_lora.py", "eval_vllm.py"},
        "eval_s1b": {"eval_s1b_tools.py"},
        "all": {"train.py", "merge_lora.py", "eval_vllm.py", "run_s3_round.py"},
        "post_s2": {"train.py", "train_dpo.py", "merge_lora.py", "eval_vllm.py", "eval_s1b_tools.py", "run_s3_round.py"},
    }

    def commands(self, stage, **changes):
        settings = train.settings_of(arguments(stage)) | {"rounds": 2} | changes
        return [shlex.split(text) for text in re.split(r"^\+ ", train.remote_commands(settings), flags=re.M)[1:]]

    def test_dry_run_and_script_of_every_stage(self):
        out, _ = self.quiet()
        self.assertEqual(set(self.STEPS), set(train.STAGES))
        with (
            mock.patch.object(subprocess, "run") as run, mock.patch.object(subprocess, "Popen") as popen,
            mock.patch.object(vast, "vast") as client,
        ):
            for stage in train.STAGES:
                with self.subTest(stage=stage):
                    script = self.root / f"{stage}.py"
                    out.seek(0), out.truncate()
                    self.assertEqual(train.main(["--stage", stage, "--emit-remote-script", str(script)]), 0)
                    self.assertEqual(train.main(["--stage", stage, "--dry-run"]), 0)
                    shown = out.getvalue()
                    self.assertIn(script.read_text(), shown)
                    self.assertIn("at most $1.80 with the traffic", shown)
                    self.assertIn("sha256sum -c benchmarks/FROZEN_BENCHMARKS.sha256", shown)
                    for pin in (RATTLE_COMMIT, freeze_benchmarks.RAT_SDK_COMMIT, BASE_MODEL_REVISION, "14888f6d64c4a0ebe36ecf432214d187da8f27d0"):
                        self.assertIn(pin, shown)
                    self.assertEqual(list(hygiene_check.scan_text(stage, shown)), [])
                    self.assertNotIn(str(REPO_ROOT), shown)
        for called in (run, popen, client):
            called.assert_not_called()

    def test_the_script_runs_alone_and_does_what_the_dry_run_shows(self):
        self.quiet()
        script = self.root / "run_stage.py"
        train.main(["--stage", "all", "--emit-remote-script", str(script)])
        done = subprocess.run(
            [sys.executable, "-I", script, "--dry-run", "--root", self.root], capture_output=True, text=True, cwd=self.root, check=True
        )
        expected = train.remote_commands(train.settings_of(arguments("all"))).replace(vast.REMOTE_DIR, str(self.root.resolve()))
        self.assertEqual(done.stdout.split("JOB ENDS")[0], expected)
        self.assertEqual([path.name for path in self.root.iterdir()], ["run_stage.py"])

    def test_every_command_names_a_script_and_flags_that_exist(self):
        for stage, scripts in self.STEPS.items():
            used = set()
            for words in self.commands(stage):
                if words[0] != "python3" or not words[1].startswith("scripts/"):
                    continue
                used.add(Path(words[1]).name)
                known = set(re.findall(r'"(--[a-z0-9-]+)"', (REPO_ROOT / words[1]).read_text()))
                self.assertLessEqual({word for word in words if word.startswith("--")}, known, words[1])
                if "--config" in words:
                    self.assertTrue((REPO_ROOT / words[words.index("--config") + 1]).is_file())
            # Whatever is trained on is audited first, and whatever ran on the frozen benchmarks is counted from its predictions.
            trained = {"check_leakage.py"} if scripts & {"train.py", "train_dpo.py", "run_s3_round.py"} else set()
            self.assertEqual(used, scripts | trained | ({"recompute_scores.py"} if "eval_vllm.py" in scripts else set()), stage)

    def test_dtypes_backend_and_benchmarks(self):
        commands = self.commands("all")
        for words in commands:
            if "scripts/train.py" in words:
                self.assertEqual(value(words, "--backend"), "hf")
            if "--merge-dtype" in words:
                self.assertEqual((value(words, "--merge-dtype"), value(words, "--save-dtype")), ("float32", "float16"))
            if "scripts/eval_vllm.py" in words:
                self.assertEqual(value(words, "--dtype"), "auto")
                chosen, label = set(value(words, "--benchmarks").split(",")), value(words, "--model-label")
                # Nothing that is still being chosen may see a benchmark of the release.
                self.assertTrue(chosen == {"dev_150"} or label.startswith(("base_", "v1_")), label)
                self.assertEqual("--revision" in words, label == "base_qwen35_4b")
                if "rattlebench_1000" in chosen:
                    self.assertEqual(value(words, "--repair-turns"), "1")
        installs = [index for index, words in enumerate(commands) if words[1:4] == ["-m", "pip", "install"]]
        checks = [index for index, words in enumerate(commands) if train.GPU_CHECK in words or "sha256sum" in words]
        self.assertLess(max(checks), installs[0])  # a wrong card or a changed file is found before the large downloads

    def test_the_first_version_can_be_left_out(self):
        labels = lambda **changes: {words[words.index("--model-label") + 1] for words in self.commands("eval_baselines", **changes) if "--model-label" in words}
        self.assertEqual(labels(), {"base_qwen35_4b", "v1_v2prompt", "v1_minimal"})
        self.assertEqual(labels(v1=""), {"base_qwen35_4b"})

    def shown(self, *options) -> str:
        """The dry run, after a look at the emitted script: both must hold the same job."""
        out, _ = self.quiet()
        script = self.root / "emitted.py"
        with mock.patch.object(subprocess, "run") as run, mock.patch.object(subprocess, "Popen") as popen:
            self.assertEqual(train.main([*options, "--emit-remote-script", str(script)]), 0)
            self.assertEqual(train.main([*options, "--dry-run"]), 0)
        run.assert_not_called(), popen.assert_not_called()
        compile(script.read_text(), "emitted.py", "exec")
        self.assertIn(script.read_text(), out.getvalue())
        return out.getvalue().split("---- remote script ----")[0]

    def steps(self, shown) -> list[list[str]]:
        """The commands of the stage itself, after the setup."""
        job = shown.split("\n=== ", 1)[1].split("\n5. Fetch")[0]
        return [shlex.split(text) for text in re.split(r"^\+ ", job, flags=re.M)[1:]]

    def test_the_first_version_comes_from_hugging_face_by_itself(self):
        for stage in ("eval_baselines", "all"):
            shown = self.shown("--stage", stage)
            self.assertIn(f"downloaded there from Hugging Face: {HF_V1}, folder adapter", shown)
            commands = self.commands(stage)
            (fetch,) = [words for words in commands if train.V1_HF_REPO in words]
            self.assertEqual(fetch[3:], [train.V1_HF_REPO, train.V1_HF_REVISION, f"{vast.REMOTE_DIR}/v1_hf", "adapter/*"])
            (merge,) = [words for words in commands if train.MERGE_V1_LAYOUT in words and "/v1_hf/" in value(words, "--adapter-dir")]
            self.assertEqual(value(merge, "--adapter-dir"), f"{vast.REMOTE_DIR}/v1_hf/adapter")
            self.assertEqual((value(merge, "--merge-dtype"), value(merge, "--save-dtype")), ("float32", "float16"))
            runs = [words for words in commands if "--model" in words and value(words, "--model") == value(merge, "--out-dir")]
            self.assertEqual({value(words, "--prompt-style") for words in runs}, {"v2_strict", "minimal_baseline"})
            self.assertLess(commands.index(fetch), commands.index(merge))
        for options, source in (
            (["--v1-hf-repo", "someone/other"], "someone/other main"), (["--v1-hf-repo", "someone/other@v1.0"], "someone/other v1.0"),
            (["--v1-hf-repo", f"{train.V1_HF_REPO}@main"], f"{train.V1_HF_REPO} main"),
        ):
            self.assertIn(f"{source} {vast.REMOTE_DIR}/v1_hf", self.shown("--stage", "eval_baselines", *options))
        for options in (["--v1-adapter", "local"], ["--skip-v1"]):
            shown = self.shown("--stage", "eval_baselines", *options)
            self.assertNotIn(train.V1_HF_REPO, shown)
            self.assertEqual(f"{vast.REMOTE_DIR}/v1_adapter" in shown, options[0] == "--v1-adapter")

    def test_dpo_trains_against_its_start_and_sees_dev_150_alone(self):
        shown = self.shown("--stage", "dpo")
        commands = self.steps(shown)
        (words,) = [words for words in commands if "scripts/train_dpo.py" in words]
        expected = {
            "--reference": "start", "--objective": "dpo", "--lr": "5e-6", "--backend": "hf",
            "--pairs-file": f"{vast.REMOTE_DIR}/dpo_pairs.jsonl", "--resume-adapter": f"{vast.REMOTE_DIR}/resume_adapter",
        }
        self.assertEqual({flag: value(words, flag) for flag in expected}, expected)
        runs = [words for words in commands if "scripts/eval_vllm.py" in words]
        self.assertEqual([(value(words, "--model-label"), value(words, "--benchmarks")) for words in runs], [("start_nothink", "dev_150"), ("dpo_nothink", "dev_150")])
        merge = commands[commands.index(words) + 1]
        self.assertEqual((merge[1], value(merge, "--merge-dtype"), value(merge, "--save-dtype")), ("scripts/merge_lora.py", "float32", "float16"))
        self.assertIn("dev_150_dpo > dev_150_ei", shown)
        self.assertIn("check_leakage.py --dataset /workspace/svmini/dpo_pairs.jsonl", shown)
        thinking = self.steps(self.shown("--stage", "dpo", "--thinking-mode", "think", "--think-budget", "512"))
        self.assertEqual([value(words, "--model-label") for words in thinking if "--model-label" in words], ["start_think512", "dpo_think512"])

    def test_the_final_evaluation_is_one_run_of_all_five_benchmarks(self):
        mode = ["--stage", "eval_final", "--model-label", "v2", "--thinking-mode", "think", "--think-budget", "256"]
        for source in ("--resume-adapter", "--merged-dir"):
            with self.subTest(source=source):
                shown = self.shown(*mode, source, "local")
                *merges, run, recompute = self.steps(shown)
                self.assertEqual(value(run, "--benchmarks"), "proofbench_strict,dev_150,rat_sdk,lean_50,rattlebench_1000")
                self.assertEqual(set(value(run, "--benchmarks").split(",")), set(eval_vllm_benchmarks()))
                self.assertEqual([value(run, flag) for flag in ("--model-label", "--thinking-mode", "--think-budget")], ["v2", "think", "256"])
                self.assertEqual(recompute[1], "scripts/recompute_scores.py")
                self.assertEqual(len(merges), 1 if source == "--resume-adapter" else 0)
                for merge in merges:
                    self.assertEqual((value(merge, "--merge-dtype"), value(merge, "--save-dtype")), ("float32", "float16"))
                    self.assertEqual(value(merge, "--out-dir"), value(run, "--model"))
                # A merged folder has its own tokenizer, and nine gigabytes of traffic are enough.
                self.assertEqual(f"{BASE_MODEL_REVISION} {vast.REMOTE_DIR}/base_model" in shown, bool(merges))
        self.assertEqual(train.Job(self.root, {"stage": "eval_final", "merged": True}, 1).env["SVMINI_TOKENIZER_PATH"], str(self.root / "merged_model"))

    def test_the_tool_tasks_run_for_both_masks(self):
        shown = self.shown("--stage", "eval_s1b")
        runs = [words for words in self.steps(shown) if "scripts/eval_s1b_tools.py" in words]
        self.assertEqual([value(words, "--model-label") for words in runs[:2]], ["s1b_fixed_mask", "v1_buggy_mask"])
        for words in runs[:2]:
            self.assertEqual((value(words, "--test-split"), value(words, "--backend")), (f"{vast.REMOTE_DIR}/v1_test.jsonl", "vllm"))
        for words, flag in ((runs[0], "--combine-fixed"), (runs[1], "--combine-buggy")):
            self.assertEqual(value(runs[2], flag), f"{value(words, '--out-dir')}/{eval_s1b_tools.RESULT_FILE}")
        self.assertIn(HF_V1, shown)
        self.assertNotIn("antt", shown.split("4. Run it there")[1])
        self.assertNotIn("check_leakage.py", shown)  # a test split is no training data
        alone = [words for words in self.steps(self.shown("--stage", "eval_s1b", "--skip-v1")) if "scripts/eval_s1b_tools.py" in words]
        self.assertEqual([value(words, "--model-label") for words in alone], ["s1b_fixed_mask"])


# ---- the job on the machine

PYTHON_STUB = f"""#!/bin/sh
case "$1" in
  -m) echo "package==1"; exit 0;;
  -c) case "$2" in
    *merge_lora*) shift 2; exec {sys.executable} scripts/merge_lora.py --first "$@";;
    *snapshot_download*) [ -z "$6" ] && exit 0
      [ -n "$NO_HUB" ] && exit 1
      mkdir -p "$5/adapter" && echo "$3 $4" > "$5/adapter/adapter_model.safetensors"; exit;;
    *) exit 0;; esac;;
esac
exec {sys.executable} "$@"
"""
# One program in place of every script of the pipeline. It leaves the files that the real one leaves.
SCRIPT_STUB = """
import json, os, pathlib, sys
name, words = pathlib.Path(sys.argv[0]).name, sys.argv[1:]
get = lambda flag: words[words.index(flag) + 1]
plan = json.loads(os.environ["STUB_PLAN"])
with open(os.environ["STUB_LOG"], "a") as log:
    log.write(json.dumps([name, *words]) + "\\n")

def write(path, text="{}"):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)

def adapter(folder):
    write(f"{folder}/adapter_model.safetensors", "weights of " + str(folder)[-40:])
    write(f"{folder}/adapter_config.json")

print("symbols \\u2192 \\u03bb from", name, flush=True)
if name in plan["fail"]:
    raise SystemExit(7)
if name == "train.py":
    out = get("--out-dir")
    adapter(f"{out}/checkpoint-epoch-1"), adapter(f"{out}/adapter"), write(f"{out}/train-report.json")
if name == "merge_lora.py":
    assert pathlib.Path(get("--adapter-dir"), "adapter_model.safetensors").is_file(), "no adapter"
    write(get("--out-dir") + "/model-00001-of-00001.safetensors", "merged weights"), write(get("--out-dir") + "/merge-report.json")
if name == "eval_vllm.py":
    assert pathlib.Path(get("--model")).is_dir() or "base_model" in get("--model"), "no model"
    for benchmark in get("--benchmarks").split(","):
        score = {"passed": plan["scores"].get(get("--model-label"), 50), "total": 150}
        write(f"{get('--out-dir')}/{benchmark}_predictions.jsonl")
        write(f"{get('--out-dir')}/{benchmark}_summary.json", json.dumps({"run": {"benchmark": benchmark}, "scores": {"final": score}}))
if name == "run_s3_round.py":
    k, out = get("--round"), get("--out-dir")
    given = words[words.index("--dev-summaries") + 1:words.index("--train")]
    assert len(given) == int(k) and all(json.loads(pathlib.Path(path).read_text())["run"]["benchmark"] == "dev_150" for path in given)
    assert pathlib.Path(get("--model"), "model-00001-of-00001.safetensors").is_file(), "the merged model is gone"
    if int(k) in plan["stop"]:
        raise SystemExit(3)
    for part in ("samples", "sft", "dpo_pairs", "unsolved"):
        write(f"{out}/round_{k}_{part}.jsonl")
    write(f"{out}/round_{k}_report.json"), adapter(f"{out}/round_{k}_train/adapter"), write(f"{out}/round_{k}_train/train-report.json")
    write(f"{out}/round_{k}_merged/model-00001-of-00001.safetensors", "merged weights"), write(f"{out}/round_{k}_merged/merge-report.json")
if name == "train_dpo.py":
    assert pathlib.Path(get("--pairs-file")).is_file() and pathlib.Path(get("--resume-adapter"), "adapter_model.safetensors").is_file()
    adapter(get("--out-dir") + "/adapter"), write(get("--out-dir") + "/dpo-report.json")
if name == "eval_s1b_tools.py" and "--combine-fixed" in words:
    halves = [json.loads(pathlib.Path(get(flag)).read_text())["label"] for flag in ("--combine-buggy", "--combine-fixed")]
    write(get("--out-s1b-json"), json.dumps(halves))
elif name == "eval_s1b_tools.py":
    assert pathlib.Path(get("--test-split")).is_file() and pathlib.Path(get("--model"), "model-00001-of-00001.safetensors").is_file()
    write(get("--out-dir") + "/tool_use_result.json", json.dumps({"label": get("--model-label")}))
    write(get("--out-dir") + "/tool_use_records.jsonl")
if name == "recompute_scores.py":
    write(get("--json-out")), write(get("--markdown-out"), "| scores |")
"""
SCRIPTS = (
    "train.py", "train_dpo.py", "merge_lora.py", "eval_vllm.py", "eval_s1b_tools.py", "run_s3_round.py", "check_leakage.py", "recompute_scores.py",
)


class LocalJobTest(TemporaryFolder):
    """The real remote script and the real upload, polling and download, with a local folder as the machine."""

    def setUp(self):
        super().setUp()
        self.out, _ = self.quiet()
        self.machine, self.home, tools = self.root / "machine", self.root / "home", self.root / "tools"
        self.home.mkdir(), tools.mkdir()
        for name, text in {"python3": PYTHON_STUB, "nvidia-smi": "#!/bin/sh\necho card\n", "git": "#!/bin/sh\n"}.items():
            (tools / name).write_text(text)
            (tools / name).chmod(0o755)
        repo = self.root / "repo"
        for name in SCRIPTS:
            (repo / "scripts").mkdir(parents=True, exist_ok=True)
            (repo / "scripts" / name).write_text(SCRIPT_STUB)
        (repo / "configs").mkdir()
        (repo / "configs/ei_s3.json").write_text('{"lr": 1, "epochs": 1}')
        (repo / "benchmarks").mkdir()
        (repo / "benchmarks/FROZEN_BENCHMARKS.sha256").write_text(f"{train.sha256_file(repo / 'configs/ei_s3.json')}  configs/ei_s3.json\n")
        with tarfile.open(self.root / "repo.tgz", "w:gz") as archive:
            for part in ("scripts", "configs", "benchmarks"):
                archive.add(repo / part, part)
        self.log = self.root / "calls.jsonl"
        self.enterContext(mock.patch.object(vast, "REMOTE_DIR", str(self.machine)))
        self.enterContext(mock.patch.dict(os.environ, {"PATH": f"{tools}:{os.environ['PATH']}", "STUB_LOG": str(self.log)}))

    def job(self, stage, scores={}, fail=(), stop=(), adapter=None, **options):
        os.environ["STUB_PLAN"] = json.dumps({"scores": scores, "fail": list(fail), "stop": list(stop)})
        names = self.inputs()
        seconds = options.pop("seconds", 4 * 3600)
        args = arguments(stage, **{
            "resume_adapter": adapter, "v1_adapter": self.root / "v1", "antt_gz": Path(names["antt-gz"]), "train_s1": Path(names["train-s1"]),
            "train_s1b": Path(names["train-s1b"]), "s3_pool": Path(names["s3-pool"]), "pairs_file": Path(names["train-s1"]),
            "v1_test_split": Path(names["train-s1"]), "out_dir": self.home, "poll_seconds": 0.05,
        } | options)
        for name in ("v1", "start"):
            (self.root / name).mkdir(exist_ok=True)
            for file in ("adapter_model.safetensors", "adapter_config.json"):
                (self.root / name / file).write_text(name)
        box = vast.Box("box.invalid", 22, None, self.root / "known_hosts", time.time() + seconds)
        box.ssh = ["sh", "-c"]
        with (
            mock.patch.object(train, "pack_repo", lambda target: target.write_bytes((self.root / "repo.tgz").read_bytes()) and "c0mm17"),
            tempfile.TemporaryDirectory() as folder,
        ):
            return train.train_on_box(box, args, train.pack(args, Path(folder)))

    def calls(self, script):
        return [words[1:] for words in map(json.loads, self.log.read_text().splitlines()) if words[0] == script]

    def progress(self):
        return json.loads((self.home / "progress.json").read_text())

    def test_the_whole_pipeline(self):
        scores = {"s2_ep1_nothink": 60, "s2_ep2_nothink": 70, "s2_ep2_think256": 75, "s2_ep2_think512": 74, "s3_r1_think256": 80, "s3_r2_think256": 78}
        self.assertEqual(self.job("all", scores, stop=(3,)), 0, self.out.getvalue()[-3000:])
        progress = self.progress()
        self.assertEqual((progress["failed"], progress["exit_code"], progress["repo_commit"]), ([], 0, "c0mm17"))
        self.assertEqual({key: progress["best"][key] for key in ("label", "passed", "adapter")}, {"label": "s3_r1_think256", "passed": 80, "adapter": "adapters/s3_r1"})
        files = {path.relative_to(self.home).as_posix() for path in self.home.rglob("*") if path.is_file()}
        for name in (
            "adapters/s2_ep1/adapter_model.safetensors", "adapters/s2_ep2/adapter_model.safetensors", "adapters/s1b_mask_fix/adapter_config.json",
            "adapters/s3_r1/adapter_model.safetensors", "adapters/s3_r2/adapter_model.safetensors", f"adapters/s3_r1/{train.HISTORY}",
            "eval/base_qwen35_4b/rattlebench_1000_predictions.jsonl", "eval/base_qwen35_4b/lean_50_predictions.jsonl",
            "eval/v1_minimal/proofbench_strict_summary.json", "eval/s1b_v2prompt/dev_150_summary.json", "s3/round_1_sft.jsonl",
            "s3/round_2_dpo_pairs.jsonl", "reports/s2_train_report.json", "reports/v1_merge_report.json", "reports/pip_freeze.txt",
            "scores.json", "scores.md", "progress.json", "job.log",
        ):
            self.assertIn(name, files)
        # Merged weights exist on the machine, but none has come home, and only the best model is left on its disk.
        self.assertFalse([name for name in files if "merged weights" in (self.home / name).read_text()])
        self.assertEqual([path.parent.name for path in self.machine.rglob("model-*.safetensors")], ["round_1_merged"])
        self.assertIn("symbols \u2192 \u03bb", self.out.getvalue())

        rounds = self.calls("run_s3_round.py")
        self.assertEqual([value(words, "--round") for words in rounds], ["1", "2", "3"])
        self.assertTrue(value(rounds[0], "--resume-adapter").endswith("s2/adapter"))
        for words in rounds[1:]:  # round 2 was worse, so round 3 starts from round 1 again
            self.assertTrue(value(words, "--resume-adapter").endswith("round_1_train/adapter"))
        rates = [json.loads((self.machine / f"work/ei_s3_r{k}.json").read_text())["lr"] for k in (1, 2, 3)]
        self.assertEqual(rates, [5e-5, 3e-5, 2e-5])
        history = json.loads((self.home / f"adapters/s3_r1/{train.HISTORY}").read_text())["dev_150"]
        self.assertEqual([summary["scores"]["final"]["passed"] for summary in history], [75, 80, 78])

    def test_a_later_rental_goes_on_with_the_history_of_the_adapter(self):
        self.assertEqual(self.job("s3_round", {"start_nothink": 40, "s3_r1_nothink": 55}, adapter=self.root / "start"), 0)
        self.assertEqual(len(self.calls("run_s3_round.py")), 1)
        first = self.home / "adapters/s3_r1"
        self.assertEqual(self.progress()["best"]["adapter"], "adapters/s3_r1")
        self.home, self.machine = self.root / "home2", self.root / "machine2"
        self.home.mkdir()
        self.log.unlink()
        with mock.patch.object(vast, "REMOTE_DIR", str(self.machine)):
            self.assertEqual(self.job("s3_round", {"s3_r2_nothink": 54}, adapter=first), 0)
        (words,) = self.calls("run_s3_round.py")
        self.assertEqual(words[words.index("--round") + 1], "2")
        self.assertNotIn("start_nothink", [words[words.index("--model-label") + 1] for words in self.calls("eval_vllm.py")])
        # Round 2 was no better: the best adapter is still the uploaded one, now with a longer history.
        self.assertEqual(self.progress()["best"]["adapter"], "adapters/start")
        self.assertEqual(len(json.loads((self.home / f"adapters/start/{train.HISTORY}").read_text())["dev_150"]), 3)

    def home_files(self):
        return {path.relative_to(self.home).as_posix() for path in self.home.rglob("*") if path.is_file()}

    def test_the_first_version_is_fetched_on_the_machine(self):
        self.assertEqual(self.job("eval_baselines", v1_adapter=None), 0, self.out.getvalue()[-3000:])
        (merge,) = self.calls("merge_lora.py")
        self.assertEqual(value(merge, "--adapter-dir"), f"{self.machine.resolve()}/v1_hf/adapter")
        self.assertEqual((self.machine / "v1_hf/adapter/adapter_model.safetensors").read_text().strip(), HF_V1.replace("@", " "))
        self.assertLessEqual({"eval/v1_v2prompt/rattlebench_1000_predictions.jsonl", "eval/v1_minimal/dev_150_summary.json"}, self.home_files())
        self.assertFalse((self.machine / "v1_adapter").exists())
        self.assertEqual(self.progress()["v1"], HF_V1)

    def test_a_missing_first_version_costs_no_other_result(self):
        with mock.patch.dict(os.environ, {"NO_HUB": "1"}):
            self.assertEqual(self.job("eval_baselines", v1_adapter=None), 1)
        self.assertEqual({value(words, "--model-label") for words in self.calls("eval_vllm.py")}, {"base_qwen35_4b"})
        self.assertIn("eval/base_qwen35_4b/rattlebench_1000_predictions.jsonl", self.home_files())
        self.assertEqual(len(self.progress()["failed"]), 1)

    def test_dpo_stays_only_if_dev_150_gets_strictly_better(self):
        for number, (before, after) in enumerate(((60, 61), (60, 60), (60, 59))):
            with self.subTest(before=before, after=after):
                self.home, self.machine = self.root / f"home{number}", self.root / f"machine{number}"
                self.home.mkdir()
                self.log.unlink(missing_ok=True)
                with mock.patch.object(vast, "REMOTE_DIR", str(self.machine)):
                    code = self.job("dpo", {"start_nothink": before, "dpo_nothink": after}, adapter=self.root / "start")
                self.assertEqual(code, 0, self.out.getvalue()[-3000:])
                kept = keep_dpo({"passed": before, "total": 150}, {"passed": after, "total": 150})  # the rule itself
                gate = {"dev_150_ei": {"passed": before, "total": 150}, "dev_150_dpo": {"passed": after, "total": 150}, "kept": kept}
                self.assertEqual((kept, self.progress()["keep_dpo"]), (after > before, gate))
                self.assertEqual(self.progress()["best"]["adapter"], "adapters/dpo" if kept else "adapters/start")
                self.assertEqual({value(words, "--benchmarks") for words in self.calls("eval_vllm.py")}, {"dev_150"})
                files = self.home_files()
                self.assertLessEqual({
                    "adapters/dpo/adapter_model.safetensors", "adapters/dpo/adapter_config.json", "reports/dpo-report.json",
                    "reports/dpo_merge_report.json", "eval/dpo_nothink/dev_150_summary.json", "scores.json",
                }, files)
                self.assertFalse([name for name in files if "merged weights" in (self.home / name).read_text()])

    def test_dpo_takes_score_and_mode_from_the_history_of_the_adapter(self):
        start = self.root / "start"
        start.mkdir()
        summary = {"run": {"benchmark": "dev_150"}, "scores": {"final": {"passed": 74, "total": 148}}}  # two tasks without a verdict
        state = {"label": "s3_r3_think512", "thinking": "think", "budget": 512, "passed": 74, "total": 148, "dev_150": [summary]}
        (start / train.HISTORY).write_text(json.dumps(state))
        self.assertEqual(self.job("dpo", {"dpo_think512": 75}, adapter=start), 0, self.out.getvalue()[-3000:])
        self.assertEqual([value(words, "--model-label") for words in self.calls("eval_vllm.py")], ["dpo_think512"])
        self.assertEqual([value(words, "--out-dir").rsplit("/", 1)[1] for words in self.calls("merge_lora.py")], ["dpo"])
        self.assertFalse(self.progress()["keep_dpo"]["kept"])  # one more proof, but 75/150 is no larger share than 74/148
        self.assertEqual(self.progress()["best"]["label"], "s3_r3_think512")

    def test_the_final_evaluation_from_an_adapter_and_from_a_merged_folder(self):
        merged = self.root / "merged"
        merged.mkdir()
        (merged / "model-00001-of-00001.safetensors").write_text("merged weights")
        (merged / "tokenizer.json").write_text("{}")
        options = {"model_label": "v2", "thinking_mode": "think", "think_budget": 512}
        for number, source in enumerate(({"adapter": self.root / "start"}, {"merged_dir": merged})):
            with self.subTest(source=list(source)):
                self.home, self.machine = self.root / f"home{number}", self.root / f"machine{number}"
                self.home.mkdir()
                self.log.unlink(missing_ok=True)
                with mock.patch.object(vast, "REMOTE_DIR", str(self.machine)):
                    self.assertEqual(self.job("eval_final", v1_adapter=None, **options, **source), 0, self.out.getvalue()[-3000:])
                (run,) = self.calls("eval_vllm.py")
                self.assertEqual(value(run, "--benchmarks"), train.ALL_FIVE)
                self.assertEqual((value(run, "--thinking-mode"), value(run, "--think-budget")), ("think", "512"))
                self.assertEqual(len(self.calls("merge_lora.py")), 1 if "adapter" in source else 0)
                self.assertEqual(len(self.calls("recompute_scores.py")), 1)
                files = self.home_files()
                for benchmark in train.ALL_FIVE.split(","):
                    self.assertLessEqual({f"eval/v2/{benchmark}_predictions.jsonl", f"eval/v2/{benchmark}_summary.json"}, files)
                self.assertLessEqual({"scores.json", "scores.md", "progress.json"}, files)
                self.assertFalse([name for name in files if "merged weights" in (self.home / name).read_text()])

    def test_the_tool_tasks_come_home_as_one_file(self):
        adapter = self.root / "s1b"
        adapter.mkdir()
        (adapter / "adapter_model.safetensors").write_text("s1b")
        self.assertEqual(self.job("eval_s1b", v1_adapter=None, s1b_adapter=adapter, antt_gz=None), 0, self.out.getvalue()[-3000:])
        self.assertEqual(json.loads((self.home / "reports/s1b.json").read_text()), ["v1_buggy_mask", "s1b_fixed_mask"])
        self.assertLessEqual(
            {"reports/tools_s1b_fixed_mask/tool_use_result.json", "reports/tools_v1_buggy_mask/tool_use_records.jsonl"}, self.home_files(),
        )
        self.assertFalse(self.calls("recompute_scores.py") + self.calls("eval_vllm.py"))
        self.assertFalse(list(self.machine.rglob("model-*.safetensors")))  # both merged models are gone again
        self.assertFalse((self.machine / "antt.gz").exists())

    def test_a_failed_step_is_reported_and_the_rest_comes_home(self):
        self.assertEqual(self.job("s2_sft", fail=("eval_vllm.py",)), 1)
        self.assertTrue((self.home / "adapters/s2_ep2/adapter_model.safetensors").is_file())  # hours of training are not lost
        self.assertIn("eval_vllm.py ended with code 7", " ".join(self.progress()["failed"]))
        self.assertIsNone(self.progress()["best"])

    def test_the_job_stops_in_time_for_the_download(self):
        self.assertEqual(self.job("s2_sft", seconds=train.RESERVE_MINUTES * 60 + 1), train.OUT_OF_TIME)
        progress = self.progress()
        self.assertIn("time", progress["stopped"])
        self.assertEqual(progress["exit_code"], train.OUT_OF_TIME)

    def test_a_leak_or_a_changed_benchmark_stops_the_job_before_the_training(self):
        self.assertEqual(self.job("s2_sft", fail=("check_leakage.py",)), 1)
        self.assertFalse(self.calls("train.py"))


class JobTest(TemporaryFolder):
    def setUp(self):
        super().setUp()
        self.quiet()
        self.machine = train.Job(self.root, train.settings_of(arguments("s2_sft")), 60)
        self.machine.work.mkdir()

    def test_nothing_outlives_its_command(self):
        """Neither at the end of the time nor after a normal end: a worker that is left would keep the memory of the card."""
        for command, seconds in (("sleep 300 & echo $! > child; wait", 0.5), ("sleep 300 & echo $! > child", 60)):
            with self.subTest(command=command):
                self.machine.end = time.time() + seconds
                begin = time.monotonic()
                with self.assertRaises(train.OutOfTime) if seconds < 1 else contextlib.nullcontext():
                    self.machine.run("sh", "-c", command)
                self.assertLess(time.monotonic() - begin, 30)
                child = int((self.root / "child").read_text())
                for _ in range(100):
                    try:
                        state = Path(f"/proc/{child}/stat").read_text()
                    except (FileNotFoundError, ProcessLookupError):  # it is gone, perhaps while the file was read
                        break
                    if state.rsplit(")", 1)[1].split()[0] == "Z":
                        break
                    time.sleep(0.02)
                else:
                    self.fail("the child still runs")

    def test_the_newest_checkpoint_of_a_broken_training_is_saved(self):
        folder = self.machine.work / "s2"
        for age, name in enumerate(("checkpoint-epoch-1", "checkpoint-40")):
            adapter_at(folder / name)
            os.utime(folder / name / "adapter_model.safetensors", (1000 - age * 100,) * 2)
        (folder / "checkpoint-epoch-1/adapter_config.json").write_text('{"newest": true}')
        self.machine.unfinished = ("s2", folder)
        self.machine.salvage()
        self.assertEqual(json.loads((self.machine.out / "adapters/unfinished_s2/adapter_config.json").read_text()), {"newest": True})

    def test_only_compact_files_are_published(self):
        folder = self.machine.work / "merged"
        folder.mkdir()
        for name in ("model-00001-of-00002.safetensors", "model.safetensors", "optimizer.pt", "x.gguf", "merge-report.json", "adapter_model.safetensors"):
            (folder / name).write_text(name)
        self.machine.publish(folder, "reports/merged")
        listed = json.loads((self.machine.out / train.MANIFEST).read_text())
        self.assertEqual(set(listed), {"reports/merged/merge-report.json", "reports/merged/adapter_model.safetensors"})
        self.assertEqual(train.listed_files(json.dumps(listed)), listed)


class DownloadTest(TemporaryFolder):
    def test_a_list_of_the_machine_cannot_leave_the_folder_or_bring_large_files(self):
        item = {"bytes": 5, "sha256": "0" * 64}
        self.assertEqual(train.listed_files(""), {})
        for name in (
            "../x.json", "eval/../../x.json", "/etc/x.json", "eval//x.json", "eval/.ssh/x.json", "adapters/a/model.safetensors", "watchdog.log",
            "eval/x.sh", "known_hosts", "job.log", "eval/a b.json", "eval/x.json\n", "other/x.json",
        ):
            with self.subTest(name=name), self.assertRaises(vast.BuildFailed):
                train.listed_files(json.dumps({name: item}))
        for listing in (
            {"eval/x.json": item | {"bytes": train.MAX_FILE + 1}}, {"eval/x.json": item | {"bytes": -1}}, {"eval/x.json": {}}, ["eval/x.json"],
            {f"eval/{n}.jsonl": item | {"bytes": train.MAX_FILE} for n in range(6)},
        ):
            with self.subTest(listing=str(listing)[:60]), self.assertRaises(vast.BuildFailed):
                train.listed_files(json.dumps(listing))
        with self.assertRaises(vast.BuildFailed):
            train.listed_files('{"eval/x.json": ')

    def test_a_damaged_file_is_not_kept_and_an_unchanged_one_is_not_fetched_again(self):
        self.quiet()
        box, have = mock.Mock(), {}
        box.pull = mock.Mock(side_effect=lambda source, target: target.write_text("hello"))
        good = json.dumps({"eval/x.json": {"bytes": 5, "sha256": train.hashlib.sha256(b"hello").hexdigest()}})
        for _ in range(2):
            train.fetch(box, good, self.root, have)
        box.pull.assert_called_once()
        with self.assertRaisesRegex(vast.BuildFailed, "arrived damaged"):
            train.fetch(box, json.dumps({"eval/y.json": {"bytes": 5, "sha256": "0" * 64}}), self.root, have)
        self.assertEqual([path.name for path in (self.root / "eval").iterdir()], ["x.json"])

    def test_adapters_are_read_after_the_download(self):
        for name, profile in (("s2_ep2", V2_FULL), ("s1b_mask_fix", V1_ABLATION)):
            adapter_at(self.root / "adapters" / name, profile)
        self.assertEqual(train.damaged_adapters(self.root), [])
        weights = self.root / "adapters/s2_ep2/adapter_model.safetensors"
        weights.write_bytes(weights.read_bytes()[:100])
        self.assertEqual([text.split(":")[0] for text in train.damaged_adapters(self.root)], ["s2_ep2"])


@needs_torch
class FirstVersionMergeTest(TemporaryFolder):
    def test_the_layout_of_the_first_version_is_merged_in_fp32(self):
        import torch
        from safetensors.torch import load_file, save_file

        layout = LORA_PROFILES[V1_ABLATION]
        self.assertEqual(layout.lora_alpha / layout.r, LORA_ALPHA / LORA_R)  # merge_lora.py scales by the latter
        generator = torch.Generator().manual_seed(0)
        base = {key: torch.randn(3, 4, generator=generator).to(torch.bfloat16) for key in expected_qwen35_lora_keys()}
        states = {f"model.language_model.layers.0.linear_attn.{name}": torch.randn(4, generator=generator) for name in ("A_log", "dt_bias")}
        base |= states  # FP32 in the base model, and FP16 would round them
        (self.root / "base").mkdir()
        save_file(base, self.root / "base/model.safetensors")
        (self.root / "base/model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(base, "model.safetensors")}))
        (self.root / "base/config.json").write_text("{}")
        adapter = adapter_at(self.root / "adapter", V1_ABLATION)
        pairs = {key: torch.randn(value.shape, generator=generator) * 0.1 for key, value in load_file(adapter / "adapter_model.safetensors").items()}
        save_file(pairs, adapter / "adapter_model.safetensors")
        options = ["--base-dir", self.root / "base", "--adapter-dir", adapter, "--merge-dtype", "float32", "--save-dtype", "float16", "--out-dir"]
        plain = subprocess.run([sys.executable, "scripts/merge_lora.py", *options, self.root / "refused"], cwd=REPO_ROOT, capture_output=True, text=True)
        self.assertEqual(plain.returncode, 1, "merge_lora.py now takes this layout itself, so MERGE_V1_LAYOUT can go")
        done = subprocess.run([sys.executable, "-c", train.MERGE_V1_LAYOUT, *options, self.root / "out"], cwd=REPO_ROOT, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("merged pairs: 128/128", done.stdout)
        merged = load_file(self.root / "out/model.safetensors")
        targets = set(expected_qwen35_lora_keys(V1_ABLATION))
        for key, weight in merged.items():
            self.assertEqual(weight.dtype, torch.float32 if key in states else torch.float16, key)
        for key, weight in states.items():
            self.assertTrue(torch.equal(merged[key], weight), key)
        for key, weight in base.items():
            expected = weight.float()
            if key in targets:
                a, b = (pairs[f"base_model.model.{key.removesuffix('.weight')}.lora_{side}.weight"] for side in "AB")
                expected = expected + (b @ a) * layout.lora_alpha / layout.r
            self.assertTrue(torch.allclose(merged[key].float(), expected, atol=2e-3), key)


# ---- the rental


class FakeVast:
    """The Vast client: answers from memory and notes every call."""

    def __init__(self, dph=0.21, stubborn=0, create=None, **offer):
        self.calls, self.alive = [], {}
        self.dph, self.stubborn, self.create, self.offer = dph, stubborn, create, offer

    def __call__(self, command, **options):
        args = [str(part) for part in command[1:]]
        self.calls.append(args)
        kind = " ".join(args[:2])
        if kind == "search offers":
            answer = [
                GOOD | {"id": 1, "dph_total": 0.52}, GOOD | {"id": 2, "dph_total": 0.09, "compute_cap": 610, "gpu_name": "Tesla P40"},
                GOOD | {"id": 4, "dph_total": 0.34}, GOOD | {"id": 3, "dph_total": self.dph} | self.offer,
            ]
        elif kind == "create instance":
            if self.create != "refused":
                label = args[args.index("--label") + 1]
                self.alive[77] = {"id": 77, "label": label, "dph_total": self.dph, "ssh_host": "box.invalid", "ssh_port": 22}
            if self.create == "lost":
                raise subprocess.TimeoutExpired(command, 1)
            answer = {"success": self.create != "refused", "new_contract": 77}
        elif kind == "show instances":
            answer = [{"id": 5, "label": "somebody else's"}, *self.alive.values()]
        elif kind == "destroy instance":
            if self.stubborn:
                self.stubborn -= 1
                return subprocess.CompletedProcess(command, 1, "", "server error")
            if options.get("input") != "y\n" or "-y" in args:
                return subprocess.CompletedProcess(command, 0, "Aborted.\n", "")
            self.alive.pop(int(args[2]), None)
            return subprocess.CompletedProcess(command, 0, "", "")  # version 1.15.1 says nothing after a success
        else:
            raise AssertionError(f"unexpected call {args}")
        return subprocess.CompletedProcess(command, 0, json.dumps(answer), "")

    def kinds(self):
        return [" ".join(call[:2]) for call in self.calls]

    def destroyed(self):
        return [call[2] for call in self.calls if call[0] == "destroy"]


class RentalTest(TemporaryFolder):
    def setUp(self):
        super().setUp()
        self.out, self.err = self.quiet()
        self.watchdog = mock.Mock()

    def rent(self, fake, job=None, **options):
        """`main` with a fake client. `job` stands for all that happens on the machine."""
        given = self.inputs() | {"stage": "s2_sft", "out-dir": self.root / "out", "vastai-bin": sys.executable}
        with (
            mock.patch.object(subprocess, "run", fake), mock.patch.object(time, "sleep"),
            mock.patch.object(vast, "start_watchdog", return_value=self.watchdog) as self.started,
            mock.patch.object(vast.Box, "output", return_value=""), mock.patch.object(train, "pack_repo", return_value="c0mm17"),
            mock.patch.object(train, "train_on_box", job or mock.Mock(return_value=0)) as self.job,
        ):
            return train.main(flags(given | options))

    def assert_gone(self, fake):
        self.assertEqual((fake.destroyed(), fake.alive), (["77"], {}))
        self.assertEqual(fake.kinds()[-2:], ["show instances"] * 2)

    def test_success_destroys_and_confirms(self):
        fake = FakeVast()
        self.assertEqual(self.rent(fake), 0, self.err.getvalue())
        self.assert_gone(fake)
        self.watchdog.terminate.assert_called_once()
        created = next(call for call in fake.calls if call[0] == "create")
        self.assertEqual(created[2], "3")  # neither the dear one nor the cheaper card without BF16
        self.assertIn("CONTAINER_API_KEY", created[created.index("--onstart-cmd") + 1])
        self.assertIn("sleep 14400", created[created.index("--onstart-cmd") + 1])
        self.assertIn("compute_cap>=800", fake.calls[0][2])
        label = created[created.index("--label") + 1]
        self.assertEqual(self.started.call_args.args[1], label)  # the watchdog looks for this very machine
        self.assertEqual(self.job.call_args.args[2].keys(), {"antt.gz", "train_s1.jsonl", "repo.tgz", "run_stage.py"})

    def test_a_failing_job_still_destroys(self):
        errors = (
            vast.BuildFailed("the remote build ended"), RuntimeError("boom"), KeyboardInterrupt(), subprocess.TimeoutExpired("ssh", 1),
            subprocess.CalledProcessError(1, "train.py"), MemoryError(), OSError("disk full"),
        )
        for number, error in enumerate(errors):
            with self.subTest(error=type(error).__name__):
                fake = FakeVast()
                with contextlib.suppress(RuntimeError, KeyboardInterrupt, MemoryError):
                    self.assertEqual(self.rent(fake, mock.Mock(side_effect=error), **{"out-dir": self.root / f"out{number}"}), 1)
                self.assert_gone(fake)

    def test_exit_codes_of_the_job(self):
        for code, expected in ((0, 0), (1, 1), (7, 1), (train.OUT_OF_TIME, train.OUT_OF_TIME), (137, 1)):
            with self.subTest(code=code):
                fake = FakeVast()
                self.assertEqual(self.rent(fake, mock.Mock(return_value=code), **{"out-dir": self.root / f"code{code}"}), expected)
                self.assert_gone(fake)

    def test_a_useless_adapter_is_no_success(self):
        def job(box, args, uploads):
            adapter_at(args.out_dir / "adapters/s2_ep2", V1_ABLATION)
            return 0

        fake = FakeVast()
        self.assertEqual(self.rent(fake, job), 1)
        self.assertIn("unusable adapters: s2_ep2", self.err.getvalue())
        self.assert_gone(fake)

    def test_sigterm_still_destroys(self):
        fake = FakeVast()
        with self.assertRaises(SystemExit):
            self.rent(fake, lambda *_: os.kill(os.getpid(), signal.SIGTERM) or time.monotonic())
        self.assert_gone(fake)
        self.assertEqual(signal.getsignal(signal.SIGTERM), signal.SIG_DFL)

    def test_a_lost_answer_to_create_is_found_by_its_label(self):
        fake = FakeVast(create="lost")
        self.assertEqual(self.rent(fake, mock.Mock(side_effect=vast.BuildFailed("later"))), 1)
        self.assertEqual(fake.kinds().count("create instance"), 1)
        self.assert_gone(fake)

    def test_a_dearer_instance_than_offered_is_destroyed(self):
        fake = FakeVast()

        def dearer(command, **options):
            answer = fake(command, **options)
            for row in fake.alive.values():
                row["dph_total"] = 0.36
            return answer

        self.assertEqual(self.rent(dearer), 1)
        self.job.assert_not_called()
        self.assert_gone(fake)

    def test_a_survivor_is_reported(self):
        fake = FakeVast(stubborn=1000)
        self.assertEqual(self.rent(fake), 3)
        self.assertIn("DANGER", self.err.getvalue())
        self.watchdog.terminate.assert_not_called()  # it goes on trying

    def test_nothing_is_rented_without_a_fitting_offer(self):
        for offer in ({"compute_cap": 700}, {"gpu_ram": 16384}, {"cuda_max_good": 12.4}):
            fake = FakeVast(**offer)
            self.assertEqual(self.rent(fake, **{"max-dph": 0.30}), 1)
            self.assertEqual(fake.kinds(), ["search offers"])
            self.started.assert_not_called()

    def test_wrong_inputs_are_refused_before_the_first_request(self):
        first, second = adapter_at(self.root / "first", V1_ABLATION), adapter_at(self.root / "second")
        plain, empty, used = self.root / "plain", self.root / "empty", self.root / "used"
        plain.write_text("not packed"), empty.touch(), used.mkdir(), (used / "earlier.json").touch()
        chosen = adapter_at(self.root / "chosen")
        (chosen / train.HISTORY).write_text("{}")
        final = {"stage": "eval_final", "resume-adapter": second, "model-label": "v2", "thinking-mode": "none"}
        for options in (
            {"antt-gz": plain}, {"antt-gz": self.root / "missing"}, {"train-s1": empty}, {"out-dir": used}, {"resume-adapter": first},
            {"vastai-bin": "no-such-client"}, {"v1-adapter": first}, {"stage": "eval_baselines", "v1-hf-repo": "no-repo"},
            {"stage": "eval_baselines", "v1-adapter": second}, {"stage": "eval_baselines", "v1-adapter": first, "skip-v1": True},
            {"stage": "eval_baselines", "skip-v1": True, "resume-adapter": second}, {"stage": "s3_round"}, {"stage": "s1b", "resume-adapter": second},
            {"pairs-file": plain}, {"stage": "dpo", "pairs-file": plain}, {"stage": "dpo", "resume-adapter": second},
            {"stage": "dpo", "pairs-file": plain, "resume-adapter": first}, {"stage": "dpo", "pairs-file": plain, "resume-adapter": chosen, "thinking-mode": "none"},
            {"stage": "eval_final"}, final | {"model-label": "../v2"}, final | {"thinking-mode": "think"}, final | {"merged-dir": empty},
            final | {"think-budget": 0}, {"stage": "eval_final", "resume-adapter": second, "model-label": "v2"},
            {"stage": "eval_final", "merged-dir": self.root, "model-label": "v2", "thinking-mode": "none"},
            {"stage": "eval_s1b", "v1-test-split": plain}, {"stage": "eval_s1b", "v1-test-split": plain, "s1b-adapter": first},
        ):
            fake = FakeVast()
            with self.subTest(options={key: str(value)[-12:] for key, value in options.items()}):
                with self.assertRaises(SystemExit) as stopped:
                    self.rent(fake, **options)
                self.assertEqual((stopped.exception.code, fake.calls), (2, []))
        fake = FakeVast()
        self.assertEqual(self.rent(fake, stage="s3_round", **{"resume-adapter": second}), 0)
        self.assertIn("resume_adapter.tgz", self.job.call_args.args[2])

    def test_every_new_stage_uploads_what_it_needs_and_is_destroyed(self):
        first, second = adapter_at(self.root / "first", V1_ABLATION), adapter_at(self.root / "second")
        merged, pairs, split = self.root / "merged", self.root / "pairs.jsonl", self.root / "test.jsonl"
        merged.mkdir(), (merged / "model.safetensors").touch(), pairs.write_text("{}\n"), split.write_text("{}\n")
        final = {"stage": "eval_final", "model-label": "v2", "thinking-mode": "think", "think-budget": 256}
        common = {"repo.tgz", "run_stage.py"}
        for number, (options, expected) in enumerate((
            ({"stage": "eval_baselines"}, {"antt.gz"}),
            ({"stage": "eval_baselines", "v1-adapter": first}, {"antt.gz", "v1_adapter.tgz"}),
            ({"stage": "dpo", "resume-adapter": second, "pairs-file": pairs}, {"antt.gz", "resume_adapter.tgz", "dpo_pairs.jsonl"}),
            (final | {"resume-adapter": second}, {"antt.gz", "resume_adapter.tgz"}),
            (final | {"merged-dir": merged}, {"antt.gz", "merged_model/model.safetensors"}),
            ({"stage": "eval_s1b", "s1b-adapter": first, "v1-test-split": split}, {"v1_test.jsonl", "s1b_adapter.tgz"}),
        )):
            fake = FakeVast()
            with (
                self.subTest(options=options["stage"], number=number), mock.patch.object(vast, "verify_merged_dir") as verified,
                mock.patch.object(eval_s1b_tools, "load_tasks") as loaded,
            ):
                self.assertEqual(self.rent(fake, **options, **{"out-dir": self.root / f"new{number}"}), 0, self.err.getvalue())
                self.assertEqual(self.job.call_args.args[2].keys(), common | expected)
                self.assertEqual((verified.called, loaded.called), ("merged-dir" in options, options["stage"] == "eval_s1b"))
                self.assert_gone(fake)


class PackTest(TemporaryFolder):
    def test_the_committed_state_is_packed_and_uncommitted_edits_are_named(self):
        out, _ = self.quiet()
        repo = self.root / "repo"
        identity = ["-c", "user.name=Test", "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false"]
        git = lambda *command: subprocess.run(["git", "-C", repo, *identity, *command], check=True, capture_output=True, text=True).stdout.strip()
        repo.mkdir()
        (repo / "a.py").write_text("committed")
        git("init", "-q"), git("add", "."), git("commit", "-qm", "first")
        (repo / "a.py").write_text("edited")
        (repo / "secret.txt").write_text("untracked")
        with mock.patch.object(train, "REPO_ROOT", repo):
            self.assertEqual(train.pack_repo(self.root / "repo.tgz"), git("rev-parse", "HEAD"))
        with tarfile.open(self.root / "repo.tgz") as archive:
            self.assertEqual(archive.getnames(), ["a.py"])
            self.assertEqual(archive.extractfile("a.py").read(), b"committed")
        self.assertIn("without the uncommitted edits in a.py", out.getvalue())

    def test_an_adapter_is_packed_with_its_history_and_nothing_else(self):
        folder = adapter_at(self.root / "adapter")
        for name in (train.HISTORY, "optimizer.pt", "README.md"):
            (folder / name).write_text("{}")
        train.pack_adapter(folder, self.root / "adapter.tgz")
        with tarfile.open(self.root / "adapter.tgz") as archive:
            self.assertEqual(archive.getnames(), ["adapter_model.safetensors", "adapter_config.json", train.HISTORY])


class HygieneTest(unittest.TestCase):
    def test_the_new_files_are_clean(self):
        for name in ("scripts/vast_train.py", "tests/test_vast_train.py"):
            self.assertEqual(list(map(str, hygiene_check.scan_text(name, (REPO_ROOT / name).read_text()))), [])


if __name__ == "__main__":
    unittest.main()
