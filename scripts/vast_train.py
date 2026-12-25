"""Train and evaluate on a rented Vast machine with a 24 GB card, bring the results home, and always destroy the machine.

    python3 scripts/vast_train.py --stage s2_sft --dry-run
    python3 scripts/vast_train.py --stage s2_sft --antt-gz antt.gz --train-s1 train_s1.jsonl --out-dir OUT
    python3 scripts/vast_train.py --stage s3_round --antt-gz antt.gz --train-s1 train_s1.jsonl --s3-pool s3_pool.jsonl \
        --resume-adapter EARLIER_OUT/adapters/s2_ep2 --out-dir OUT
    python3 scripts/vast_train.py --stage dpo --antt-gz antt.gz --pairs-file round_3_dpo_pairs.jsonl \
        --resume-adapter EARLIER_OUT/adapters/s3_r3 --out-dir OUT
    python3 scripts/vast_train.py --stage eval_final --antt-gz antt.gz --resume-adapter EARLIER_OUT/adapters/dpo --model-label v2 \
        --thinking-mode think --think-budget 256 --out-dir OUT
    python3 scripts/vast_train.py --stage eval_s1b --s1b-adapter EARLIER_OUT/adapters/s1b_mask_fix --v1-test-split test.jsonl --out-dir OUT
    python3 scripts/vast_train.py --stage all --emit-remote-script run_stage.py

The first form prints the search, every command and the remote script, and touches no network. The last one writes the remote
script alone, which runs in any folder that holds the uploads, on Linux with Python 3.11 or newer and a card with native BF16.

    eval_baselines   the base model and the first version on all five frozen benchmarks
    s2_sft           training on S1, FP32 merges of both epochs, then the choice of epoch and thinking mode on dev_150 alone
    s1b              the first version's training with the fixed mask, and dev_150
    s3_round         self-training from `--resume-adapter`, one round unless `--s3-rounds` says more
    dpo              one preference round from `--resume-adapter`, kept only if dev_150 gets strictly better
    eval_final       the chosen model once on all five frozen benchmarks, from `--resume-adapter` or `--merged-dir`
    eval_s1b         the 40 frozen tool tasks for `--s1b-adapter` and for the first version, and the file for `--s1b-json`
    all              s2_sft, s1b, eval_baselines and up to three rounds of S3, as far as the time goes

The adapter of the first version comes from Hugging Face, at a pinned revision, unless `--v1-adapter` names a local folder or
`--skip-v1` leaves this version out. A merged folder has nine gigabytes to upload, an adapter less than one.

The rental is that of vast_gguf.py: no offer above $0.35 per hour, no rental that could cost more than $2.00 with its traffic,
destruction in a `finally` that two listings must confirm, a detached watchdog here, and a timer on the machine itself. Offers
need 24 GB and compute capability 8.0, the first one with native BF16. The search is asked for it, each offer is compared again,
and the machine has to show it before anything large is downloaded.

What a stage has finished comes home while the next one runs, so a machine that dies takes only its current step along. Only
adapters, predictions and reports are accepted, never merged weights. Shortly before the time is over the machine stops by
itself, and what exists by then is brought home as well. An adapter that comes from here carries its dev_150 history, with which
a later `s3_round` goes on at the right round.

The committed state of the repository is uploaded, not the working tree. Lean answers come back `unverified`: grade them with
`recompute_scores.py --verify-lean`. SVMINI_VASTAI_BIN and SVMINI_SSH_KEY name the Vast client and the private key.
Exit code 0 means done, 1 means failed and destroyed, 2 means refused before renting, 3 means that A MACHINE MAY STILL RUN, and
4 means that the time was over: destroyed, with partial results.
"""
from __future__ import annotations

import argparse
import codecs
from collections.abc import Callable, Mapping, Sequence
import contextlib
from datetime import datetime, timezone
import hashlib
import inspect
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import traceback
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for entry in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from freeze_benchmarks import RAT_SDK_COMMIT
import vast_gguf as vast
from vast_gguf import Box, BoxStillAlive, BuildFailed, VastError

from svmini.constants import BASE_MODEL_ID, BASE_MODEL_REVISION, RATTLE_COMMIT
from svmini.lora import ADAPTER_CONFIG, ADAPTER_WEIGHTS, V1_ABLATION, V2_FULL, verify_adapter_safetensors

MIN_VRAM = 24  # GB
LEAST_VRAM = 23  # GB: what an L4 reports. Below this the training batches do not fit
COMPUTE_CAP = 800  # the client's unit: capability 8.0 times 100. A plain 8.0 would let every card through
CUDA_MIN = 13.0  # what the image needs of the driver
TRAIN_IMAGE = "pytorch/pytorch:2.14.1-cuda13.0-cudnn9-runtime"  # 3.3 GB vs 13.8 GB devel; uv venv installs CUDA wheels
RESERVE_MINUTES = 15  # for the last download, after the remote job has stopped
MAX_FILE = 1_000_000_000  # bytes: an adapter has about a quarter of it, a merged model nine times as much
MAX_TOTAL = 5_000_000_000
MANIFEST = "manifest.json"

STAGES = {
    "eval_baselines": ("eval_baselines",),
    "s2_sft": ("s2_sft",),
    "s1b": ("s1b",),
    "s3_round": ("s3",),
    "dpo": ("dpo",),
    "eval_final": ("eval_final",),
    "eval_s1b": ("eval_s1b",),
    "all": ("s2_sft", "s1b", "eval_baselines", "s3"),
    "post_s2": ("s2_select", "eval_baselines", "s3", "post_s2_dpo", "eval_final", "s1b", "eval_s1b"),
}
SOURCES = {
    "rattle": ("https://github.com/anthropics/rattle.git", RATTLE_COMMIT),
    "proofbench": ("https://github.com/archit15singh/proofbench.git", "14888f6d64c4a0ebe36ecf432214d187da8f27d0"),
    "rat-sdk": ("https://github.com/fwmu/rat-sdk.git", RAT_SDK_COMMIT),
}
PACKAGES = (  # one environment for all stages. vLLM brings the PyTorch that it was built for
    "vllm==0.35.0", "transformers==5.24.1", "flash-linear-attention==0.6.2", "peft==0.22.0", "accelerate==1.16.0",
)
HOLES = "proofbench_strict,dev_150,rat_sdk"
ALL_FIVE = f"{HOLES},lean_50,rattlebench_1000"
V1_STAGES = {"eval_baselines", "eval_s1b"}  # those that run the first version
V1_HF_REPO = "n3f0r228/SVMini-4B"
V1_HF_REVISION = "80376b9b835877090fb926f66c9fa45aa87d45da"  # a later upload there must not become the first version
V1_SUBFOLDER = "adapter"
V1_TEST = "v1_test.jsonl"
ROUND_RATES = (5e-5, 3e-5, 2e-5)  # learning rates of the S3 rounds; the last one stays
ROUND_MINUTES = 45  # with less time than this no round of S3 begins
RULE_SAYS_STOP = 3  # exit code of run_s3_round.py
OUT_OF_TIME = 4
HISTORY = "dev_150_history.json"

GPU_CHECK = """\
import torch
assert torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 0), "no card with native BF16"
assert torch.cuda.is_bf16_supported(including_emulation=False), "BF16 is only emulated"
torch.ones(8, device="cuda", dtype=torch.bfloat16).sum().item()
print(torch.cuda.get_device_name(), torch.cuda.get_device_capability(), torch.cuda.get_device_properties(0).total_memory)"""
STACK_CHECK = """\
import fla, peft, torch, transformers, vllm
assert torch.cuda.is_available(), "CUDA unavailable in venv"
print("torch", torch.__version__, "cuda", torch.version.cuda, "transformers", transformers.__version__, "vllm", vllm.__version__)"""
FETCH = """\
import huggingface_hub as hub, sys
hub.snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3], allow_patterns=sys.argv[4:] or None)"""
# merge_lora.py takes the layout of the second version only. The first one has fewer pairs and the same alpha / r.
MERGE_V1_LAYOUT = """\
import functools, sys
sys.path[:0] = [".", "scripts"]
import merge_lora
from svmini.lora import V1_ABLATION, verify_adapter_safetensors
merge_lora.verify_adapter_safetensors = functools.partial(verify_adapter_safetensors, profile=V1_ABLATION)
raise SystemExit(merge_lora.main(sys.argv[1:]))"""


# ---- the job on the rented machine: standard library only, copied into the remote script


class StepFailed(RuntimeError):
    """A command ended with an error."""

    def __init__(self, message: str, code: int = 1) -> None:
        super().__init__(message)
        self.code = code


class OutOfTime(RuntimeError):
    """The rest of the time belongs to the download."""


def sha256_file(path: Path) -> str:
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def is_compact(name: str) -> bool:
    """Whether a file may leave the machine: the weights of an adapter, or text. Merged weights never do."""
    path = PurePosixPath(name)
    return path.name == "adapter_model.safetensors" or path.suffix in (".json", ".jsonl", ".md", ".txt")


class Job:
    """The stages. With `dry` every command is printed and nothing is done."""

    def __init__(self, root: Path, settings: Mapping[str, Any], seconds: float, dry: bool = False) -> None:
        self.root, self.settings, self.dry = root, settings, dry
        self.begin = time.time()
        self.end = self.begin + seconds
        self.repo, self.work, self.out, self.base = root / "repo", root / "work", root / "out", root / "base_model"
        self.uploaded = root / "merged_model" if settings.get("merged") else None  # it brings its own tokenizer
        sources = root / "sources"
        self.env = {
            **os.environ, "SVMINI_RATTLE_DIR": str(sources / "rattle"), "SVMINI_PROOFBENCH_DIR": str(sources / "proofbench"),
            "SVMINI_RAT_SDK_DIR": str(sources / "rat-sdk"), "SVMINI_ANTT_BIN": str(root / "antt"),
            "SVMINI_TOKENIZER_PATH": str(self.uploaded or self.base), "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "PIP_BREAK_SYSTEM_PACKAGES": "1", "PYTHONUNBUFFERED": "1",
        }
        self.best: dict[str, Any] | None = None
        self.s1b_trained: Path | None = None
        self.history: list[dict[str, Any]] = []  # summaries of dev_150: before S3, then after each round
        self.unfinished: tuple[str, Path] | None = None
        self.published: dict[str, dict[str, Any]] = {}
        self.progress: dict[str, Any] = {
            "schema": "svmini.vast_train.v1", **settings, "base": [BASE_MODEL_ID, BASE_MODEL_REVISION], "sources": SOURCES,
            "packages": PACKAGES, "steps": [], "failed": [], "dev_150": {}, "best": None,
        }

    # -- commands

    def run(self, *command: Any) -> None:
        """One command in a process group of its own, so that nothing of it stays on the GPU afterwards."""
        words = [str(word) for word in command]
        print(f"+ {shlex.join(words)}", flush=True)
        if self.dry:
            return
        begin = time.time()
        name = " ".join(PurePosixPath(word).name for word in words[:2]) + (" program" if words[1:2] == ["-c"] else "")
        if begin >= self.end:
            raise OutOfTime(f"no time is left for {name}")
        cwd = self.repo if (self.repo / "scripts").is_dir() else self.root
        process = subprocess.Popen(words, cwd=cwd, env=self.env, start_new_session=True)
        try:
            code = process.wait(self.end - begin)
        except subprocess.TimeoutExpired:
            raise OutOfTime(f"the time was over during {name}") from None
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        self.progress["steps"].append({"step": name, "code": code, "seconds": round(time.time() - begin)})
        self.save_progress()
        if code:
            raise StepFailed(f"{name} ended with code {code}", code)

    def attempt(self, step: Callable[..., Any], *args: Any, **options: Any) -> Any:
        """A step without which the others still make sense. Its failure is noted, and the job goes on."""
        try:
            return step(*args, **options)
        except StepFailed as error:
            print(f"FAILED, going on: {error}", flush=True)
            self.progress["failed"].append(str(error))
            return None

    # -- results

    def publish(self, source: Path, name: str) -> None:
        """Copy the compact files of `source` to `out`. Each one appears there whole, and then in the manifest."""
        if self.dry or not source.exists():
            return
        single = source.is_file()
        for path in [source] if single else sorted(path for path in source.rglob("*") if path.is_file()):
            place = name if single else f"{name}/{path.relative_to(source).as_posix()}"
            if is_compact(place):
                target = self.out / place
                target.parent.mkdir(parents=True, exist_ok=True)
                part = target.with_name(target.name + ".part")
                shutil.copyfile(path, part)
                part.replace(target)
                self.published[place] = {"bytes": target.stat().st_size, "sha256": sha256_file(target)}
        part = self.out / f"{MANIFEST}.part"
        part.write_text(json.dumps(self.published), encoding="utf-8")
        part.replace(self.out / MANIFEST)

    def publish_json(self, name: str, value: Any) -> None:
        if not self.dry:
            path = self.work / "published.json"
            path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            self.publish(path, name)

    def save_progress(self) -> None:
        self.publish_json("progress.json", self.progress | {"seconds": round(time.time() - self.begin)})

    def save_best(self) -> None:
        """The state of S3 travels with the best adapter, so that a later rental can go on from its folder."""
        best = self.best
        state = {key: best[key] for key in ("label", "thinking", "budget", "passed", "total")}
        self.publish_json(f"adapters/{best['name']}/{HISTORY}", state | {"dev_150": self.history})
        self.progress["best"] = state | {"adapter": f"adapters/{best['name']}"}
        self.save_progress()

    def salvage(self) -> None:
        """The newest checkpoint of a training that did not come to its end."""
        if self.unfinished and not self.dry:
            name, folder = self.unfinished
            weights = sorted(folder.rglob("adapter_model.safetensors"), key=lambda path: path.stat().st_mtime)
            if weights:
                self.publish(weights[-1].parent, f"adapters/unfinished_{name}")

    def drop(self, merged: Path | None) -> None:
        """Merged weights go as soon as nothing needs them: nine gigabytes each, on a disk of eighty."""
        if merged and not self.dry:
            shutil.rmtree(merged, ignore_errors=True)

    # -- steps

    def setup(self) -> None:
        """What is cheap to check comes first, and the large downloads last."""
        if not self.dry:
            for folder in (self.repo, self.work, self.out, self.root / "sources"):
                folder.mkdir(parents=True, exist_ok=True)
            apt_pkgs = [pkg for tool, pkg in (("git", "git"), ("gcc", "build-essential")) if not shutil.which(tool)]
            if apt_pkgs:
                self.run("sh", "-c", f"apt-get update -qq && apt-get install -y -qq {' '.join(apt_pkgs)}")
        self.run("nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader")
        self.run("python3", "-c", GPU_CHECK)
        self.run("tar", "xzf", self.root / "repo.tgz", "-C", self.repo)
        proofs = self.settings["stage"] != "eval_s1b"  # the tool tasks need neither AnTT nor the sources
        if proofs:
            antt = shlex.quote(str(self.root / "antt"))
            self.run("sh", "-c", f"gunzip -c {antt}.gz > {antt} && chmod +x {antt} && {antt} --version")
        self.run("sha256sum", "-c", "benchmarks/FROZEN_BENCHMARKS.sha256")
        for name, (url, commit) in SOURCES.items() if proofs else ():
            folder = self.root / "sources" / name
            self.run("git", "clone", "-q", "--filter=blob:none", "--no-checkout", url, folder)
            self.run("git", "-C", folder, "checkout", "-q", commit)
        for name in self.settings["data"]:
            self.run("python3", "scripts/check_leakage.py", "--dataset", self.root / name)
        venv = self.work / "venv"
        self.run("python3", "-m", "pip", "install", "-q", "uv")
        self.run("python3", "-m", "uv", "venv", "--seed", "--python", "python3", venv)
        self.run("python3", "-m", "uv", "pip", "install", "-q", "--python", venv / "bin/python3", *PACKAGES)
        self.env["PATH"] = f"{venv / 'bin'}:{self.env.get('PATH', '')}"
        self.env["VIRTUAL_ENV"] = str(venv)
        self.run("python3", "-c", STACK_CHECK)
        freeze = self.work / "pip_freeze.txt"
        self.run("sh", "-c", f"python3 -m pip freeze > {shlex.quote(str(freeze))}")
        self.publish(freeze, "reports/pip_freeze.txt")
        if not self.uploaded:
            self.run("python3", "-c", FETCH, BASE_MODEL_ID, BASE_MODEL_REVISION, self.base)

    def fetch_v1(self) -> Path | None:
        """The adapter of the first version: uploaded, or from Hugging Face. None if it is left out."""
        source = self.settings["v1"]
        if source in ("", "upload"):
            return self.root / "v1_adapter" if source else None
        cached = self.root / "v1_hf" / V1_SUBFOLDER
        if not self.dry and cached.is_dir():
            return cached
        repo, _, revision = source.partition("@")
        self.run("python3", "-c", FETCH, repo, revision, self.root / "v1_hf", f"{V1_SUBFOLDER}/*")
        return cached

    def train(self, name: str, config: str, data: str, adapters: Mapping[str, str], resume: Path | None = None) -> Path:
        folder = self.work / name
        self.unfinished = (name, folder)
        self.run(
            "python3", "scripts/train.py", "--config", config, "--train-file", self.root / data, "--out-dir", folder,
            "--backend", "hf", *(["--resume-adapter", resume] if resume else []),
        )
        self.publish(folder / "train-report.json", f"reports/{name}_train_report.json")
        for published, part in adapters.items():
            self.publish(folder / part, f"adapters/{published}")
        self.unfinished = None
        return folder

    def merge(self, adapter: Path, name: str, first_version: bool = False) -> Path:
        merged = self.work / "merged" / name
        self.run(
            "python3", *(["-c", MERGE_V1_LAYOUT] if first_version else ["scripts/merge_lora.py"]), "--base-dir", self.base,
            "--adapter-dir", adapter, "--out-dir", merged, "--merge-dtype", "float32", "--save-dtype", "float16",
        )
        self.publish(merged / "merge-report.json", f"reports/{name}_merge_report.json")
        return merged

    def evaluate(
        self, label: str, model: Path, benchmarks: str, *, repair: int = 1, style: str = "v2_strict", thinking: str = "none",
        budget: int = 256,
    ) -> None:
        folder = self.work / "eval" / label
        try:
            self.run(
                "python3", "scripts/eval_vllm.py", "--backend", "vllm", "--model", model,
                *(["--revision", BASE_MODEL_REVISION] if model == self.base else []), "--dtype", "auto", "--model-label", label,
                "--prompt-style", style, "--thinking-mode", thinking, "--think-budget", budget, "--benchmarks", benchmarks,
                "--repair-turns", repair, "--workers", 8, "--chunk-size", 64, "--out-dir", folder, "--resume",
            )
        finally:
            self.publish(folder, f"eval/{label}")

    def dev_150(self, name: str, adapter: Path, merged: Path, thinking: str = "none", budget: int = 256) -> dict[str, Any]:
        """One candidate on the only benchmark that may choose anything."""
        label = f"{name}_think{budget}" if thinking == "think" else f"{name}_nothink"
        self.evaluate(label, merged, "dev_150", thinking=thinking, budget=budget)
        summary: dict[str, Any] = {"scores": {"final": {"passed": 0, "total": 0}}}
        if not self.dry:
            summary = json.loads((self.work / "eval" / label / "dev_150_summary.json").read_text(encoding="utf-8"))
        self.progress["dev_150"][label] = final = summary["scores"]["final"]
        return {
            "name": name, "label": label, "adapter": adapter, "merged": merged, "thinking": thinking, "budget": budget,
            "passed": final["passed"], "total": final["total"], "summary": summary,
        }

    # -- stages

    def eval_baselines(self) -> None:
        def all_five(label: str, model: Path) -> None:
            self.attempt(self.evaluate, label, model, f"{HOLES},lean_50")
            self.attempt(self.evaluate, label, model, "rattlebench_1000", repair=1)

        v1 = self.attempt(self.fetch_v1)  # first, so that a missing one shows before hours of evaluation
        all_five("base_qwen35_4b", self.base)
        if v1:
            merged = self.merge(v1, "v1", first_version=True)
            all_five("v1_v2prompt", merged)
            # Its own kind of prompt as well: the first version must not look worse for a prompt that it never saw.
            self.attempt(self.evaluate, "v1_minimal", merged, HOLES, style="minimal_baseline")
            self.drop(merged)

    def s2_sft(self) -> None:
        folder = self.train(
            "s2", "configs/sft_s2.json", "train_s1.jsonl", {"s2_ep1": "checkpoint-epoch-1", "s2_ep2": "adapter"},
            self.root / "resume_adapter" if self.settings["resume"] else None,
        )

        def candidate(name: str, part: str) -> dict[str, Any]:
            return self.dev_150(name, folder / part, self.merge(folder / part, name))

        # On equal scores the first one stays: the second epoch, and no thoughts.
        epochs = [self.attempt(candidate, "s2_ep2", "adapter"), self.attempt(candidate, "s2_ep1", "checkpoint-epoch-1")]
        epochs = [epoch for epoch in epochs if epoch]
        if not epochs:
            raise StepFailed("S2 is trained, but no epoch has a score on dev_150")
        best = max(epochs, key=lambda epoch: epoch["passed"])
        for epoch in epochs:
            if epoch is not best:
                self.drop(epoch["merged"])
        thoughts = [
            self.attempt(self.dev_150, best["name"], best["adapter"], best["merged"], "think", budget) for budget in (256, 512)
        ]
        self.best = max([best, *filter(None, thoughts)], key=lambda one: one["passed"])
        self.history = [self.best["summary"]]
        self.save_best()

    def s2_select(self) -> None:
        """Evaluate an uploaded S2 adapter strictly on dev_150 to choose its thinking mode before S3."""
        adapter = self.root / "resume_adapter"
        self.publish(adapter, "adapters/s2_start")
        merged = self.merge(adapter, "s2_start")
        base = self.dev_150("s2_start", adapter, merged)
        thoughts = [
            self.attempt(self.dev_150, "s2_start", adapter, merged, "think", budget) for budget in (256, 512)
        ]
        self.best = max([base, *filter(None, thoughts)], key=lambda one: one["passed"])
        self.history = [self.best["summary"]]
        self.save_best()

    def s1b(self) -> None:
        if self.settings["stage"] == "post_s2" and not self.dry and self.end - time.time() < 25 * 60:
            print("skipping s1b: less than 25 minutes left", flush=True)
            return
        folder = self.train("s1b", "configs/s1b_v1_mask_fix.json", "train_s1b.jsonl", {"s1b_mask_fix": "adapter"})
        self.s1b_trained = folder / "adapter"
        merged = self.merge(folder / "adapter", "s1b", first_version=True)
        self.attempt(self.evaluate, "s1b_v2prompt", merged, "dev_150")
        self.attempt(self.evaluate, "s1b_minimal", merged, "dev_150", style="minimal_baseline")
        self.drop(merged)

    def start_from_upload(self) -> None:
        """The adapter of an earlier rental with its history, or any adapter, which then gets its first score here."""
        adapter = self.root / "resume_adapter"
        self.publish(adapter, "adapters/start")
        known = not self.dry and (adapter / HISTORY).is_file()
        # S3 samples from the merged model. DPO needs it for a missing score only.
        merged = None if known and self.settings["stage"] == "dpo" else self.merge(adapter, "start")
        if known:
            state = json.loads((adapter / HISTORY).read_text(encoding="utf-8"))
            self.history = state.pop("dev_150")
            self.best = state | {"name": "start", "adapter": adapter, "merged": merged}
        else:
            self.best = self.dev_150("start", adapter, merged, self.settings["thinking"], self.settings["budget"])
            self.history = [self.best["summary"]]
        self.save_best()

    def s3(self) -> None:
        if self.settings["stage"] == "s3_round":
            self.start_from_upload()
        if self.best is None:
            raise StepFailed("S3 has no adapter to start from")
        reserve = (ROUND_MINUTES + 35) * 60 if self.settings["stage"] == "post_s2" else ROUND_MINUTES * 60
        for _ in range(self.settings["rounds"]):
            if not self.dry and self.end - time.time() < reserve:
                if self.settings["stage"] == "post_s2":
                    print(f"stopping S3 before round {len(self.history)} to reserve time for eval_final", flush=True)
                    break
                raise OutOfTime(f"less than {ROUND_MINUTES} minutes are left, too few for round {len(self.history)} of S3")
            if not self.s3_round(len(self.history)):
                break

    def s3_round(self, number: int) -> bool:
        """Sample, train, merge and score. False if the rule on dev_150 has ended S3."""
        name, old = f"s3_r{number}", self.best
        folder, config = self.work / name, self.work / f"ei_{name}.json"
        summaries = [self.work / f"before_{name}_{place}.json" for place in range(number)]
        if not self.dry:
            settings = json.loads((self.repo / "configs/ei_s3.json").read_text(encoding="utf-8"))
            settings["lr"] = ROUND_RATES[min(number, len(ROUND_RATES)) - 1]
            config.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
            for path, summary in zip(summaries, self.history):
                path.write_text(json.dumps(summary), encoding="utf-8")
        self.unfinished = (name, folder)
        try:
            self.run(
                "python3", "scripts/run_s3_round.py", "--round", number, "--pool", self.root / "s3_pool.jsonl",
                "--s1-file", self.root / "train_s1.jsonl", "--out-dir", folder, "--model", old["merged"], "--n", 16,
                "--thinking-mode", "think", "--think-budget", 512, "--answer-budget", 512, "--repair-pass", "--repair-n", 4,
                "--workers", 6, "--chunk-size", 32, "--dev-summaries", *summaries, "--train", "--train-config", config,
                "--resume-adapter", old["adapter"], "--merge-base", self.base, "--resume",
            )
        except StepFailed as error:
            if error.code == RULE_SAYS_STOP:
                return False
            raise
        finally:
            for path in sorted(folder.glob("round_*.json*")):  # samples, training file, pairs and report, not the models
                self.publish(path, f"s3/{path.name}")
        adapter, merged = folder / f"round_{number}_train/adapter", folder / f"round_{number}_merged"
        self.publish(adapter, f"adapters/{name}")
        self.publish(adapter.parent / "train-report.json", f"reports/{name}_train_report.json")
        self.publish(merged / "merge-report.json", f"reports/{name}_merge_report.json")
        self.unfinished = None

        new = self.dev_150(name, adapter, merged, old["thinking"], old["budget"])
        if old["thinking"] == "none":
            new = max([new, self.attempt(self.dev_150, name, adapter, merged, "think", 256) or new], key=lambda one: one["passed"])
        self.history.append(new["summary"])
        better = new["passed"] >= old["passed"]
        self.best = new if better else old
        self.drop((old if better else new)["merged"])
        self.save_best()
        return True

    def dpo(self) -> None:
        """One preference round against the adapter that wrote the answers. dev_150 alone decides whether it stays."""
        self.start_from_upload()
        old, folder = self.best, self.work / "dpo"
        self.drop(old["merged"])
        self.unfinished = ("dpo", folder)
        self.run(
            "python3", "scripts/train_dpo.py", "--pairs-file", self.root / "dpo_pairs.jsonl", "--resume-adapter", old["adapter"],
            "--reference", "start", "--objective", "dpo", "--lr", "5e-6", "--backend", "hf", "--out-dir", folder,
        )
        self.publish(folder / "dpo-report.json", "reports/dpo-report.json")
        self.publish(folder / "adapter", "adapters/dpo")
        self.unfinished = None
        # In the mode of the earlier score: a second mode would be a second chance.
        new = self.dev_150("dpo", folder / "adapter", self.merge(folder / "adapter", "dpo"), old["thinking"], old["budget"])
        self.drop(new["merged"])
        # The rule of svmini.self_train.keep_dpo, in whole numbers: the share itself must grow.
        kept = new["passed"] * old["total"] > old["passed"] * new["total"]
        ei, dpo = ({key: one[key] for key in ("passed", "total")} for one in (old, new))
        if self.dry:
            print("keep_dpo: the new adapter stays only if dev_150_dpo > dev_150_ei")
        else:
            verdict = "kept" if kept else "refused, the adapter from before stays"
            print(f"keep_dpo: dev_150 {ei['passed']}/{ei['total']} -> {dpo['passed']}/{dpo['total']}: {verdict}", flush=True)
        self.progress["keep_dpo"] = {"dev_150_ei": ei, "dev_150_dpo": dpo, "kept": kept}
        self.best = new if kept else old
        self.save_best()

    def post_s2_dpo(self) -> None:
        """Optional offline DPO on pairs harvested in S3 during post_s2; kept strictly if dev_150 improves."""
        if self.best is None:
            return
        pairs = self.work / "all_dpo_pairs.jsonl"
        if not self.dry:
            if self.end - time.time() < 45 * 60:
                print("skipping post_s2 DPO to reserve time for eval_final", flush=True)
                return
            seen: set[str] = set()
            lines: list[str] = []
            for path in sorted(self.work.glob("s3_r*/round_*_dpo_pairs.jsonl")):
                for raw in path.read_text(encoding="utf-8").splitlines():
                    if not raw.strip():
                        continue
                    obj = json.loads(raw)
                    pid = str(obj.get("id", ""))
                    if pid in seen:
                        obj["id"] = f"{pid}__dup{len(lines)}"
                    seen.add(obj["id"])
                    lines.append(json.dumps(obj, ensure_ascii=False))
            if len(lines) < 30:
                print(f"skipping post_s2 DPO: only {len(lines)} harvested pairs (< 30)", flush=True)
                return
            pairs.write_text("\n".join(lines) + "\n", encoding="utf-8")
            self.publish(pairs, "s3/all_dpo_pairs.jsonl")
        old, folder = self.best, self.work / "dpo"
        self.unfinished = ("dpo", folder)
        self.run(
            "python3", "scripts/train_dpo.py", "--pairs-file", pairs, "--resume-adapter", old["adapter"],
            "--reference", "start", "--objective", "dpo", "--lr", "5e-6", "--backend", "hf", "--out-dir", folder,
        )
        self.publish(folder / "dpo-report.json", "reports/dpo-report.json")
        self.publish(folder / "adapter", "adapters/dpo")
        self.unfinished = None
        new = self.dev_150("dpo", folder / "adapter", self.merge(folder / "adapter", "dpo"), old["thinking"], old["budget"])
        kept = new["passed"] * old["total"] > old["passed"] * new["total"]
        ei, dpo = ({key: one[key] for key in ("passed", "total")} for one in (old, new))
        if not self.dry:
            verdict = "kept" if kept else "refused, the adapter from before stays"
            print(f"keep_dpo: dev_150 {ei['passed']}/{ei['total']} -> {dpo['passed']}/{dpo['total']}: {verdict}", flush=True)
        self.progress["keep_dpo"] = {"dev_150_ei": ei, "dev_150_dpo": dpo, "kept": kept}
        self.drop((old if kept else new)["merged"])
        self.best = new if kept else old
        self.save_best()

    def eval_final(self) -> None:
        """The chosen model, once, on everything. Nothing may be chosen by these scores."""
        label = self.settings["label"]
        if self.settings["stage"] == "post_s2" and self.best is not None:
            merged = self.best["merged"] if (self.best.get("merged") and (self.dry or self.best["merged"].is_dir())) else self.merge(self.best["adapter"], label)
            self.progress["eval_final"] = {
                "label": label, "adapter": f"adapters/{self.best['name']}",
                "thinking": self.best["thinking"], "budget": self.best["budget"],
            }
            self.save_progress()
            self.evaluate(label, merged, ALL_FIVE, thinking=self.best["thinking"], budget=self.best["budget"])
            self.drop(merged)
            return
        merged = self.uploaded or self.merge(self.root / "resume_adapter", label)
        self.evaluate(label, merged, ALL_FIVE, thinking=self.settings["thinking"], budget=self.settings["budget"])

    def eval_s1b(self) -> None:
        """The tool tasks with the fixed mask and with the buggy one, both from FP16 weights, so that only the training differs."""
        if self.settings["stage"] == "post_s2" and not self.dry:
            if self.end - time.time() < 15 * 60 or not getattr(self, "s1b_trained", None):
                print("skipping eval_s1b: insufficient time or s1b not trained", flush=True)
                return

        def tool_tasks(label: str, adapter: Path) -> Path:
            merged, folder = self.merge(adapter, label, first_version=True), self.work / "tools" / label
            try:
                self.run(
                    "python3", "scripts/eval_s1b_tools.py", "--test-split", self.root / V1_TEST, "--backend", "vllm", "--model", merged,
                    "--model-label", label, "--out-dir", folder,
                )
            finally:
                self.publish(folder, f"reports/tools_{label}")
            self.drop(merged)
            return folder / "tool_use_result.json"

        fixed = tool_tasks("s1b_fixed_mask", getattr(self, "s1b_trained", None) or (self.root / "s1b_adapter"))
        if v1 := self.fetch_v1():
            buggy, combined = tool_tasks("v1_buggy_mask", v1), self.work / "s1b.json"
            self.run(
                "python3", "scripts/eval_s1b_tools.py", "--combine-buggy", buggy, "--combine-fixed", fixed, "--out-s1b-json", combined,
            )
            self.publish(combined, "reports/s1b.json")

    def work_through(self) -> None:
        for stage in STAGES[self.settings["stage"]]:
            print(f"=== {stage}", flush=True)
            self.attempt(getattr(self, stage))
        if self.settings["stage"] == "eval_s1b":
            return  # none of the frozen benchmarks was run
        scores = self.work / "scores.json", self.work / "scores.md"
        self.attempt(
            self.run, "python3", "scripts/recompute_scores.py", self.work / "eval", "--json-out", scores[0], "--markdown-out", scores[1],
        )
        for path in scores:
            self.publish(path, path.name)


def remote_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=f"Run the stage {SETTINGS['stage']} in the folder that holds the uploads.")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--seconds", type=float, default=SETTINGS["seconds"], help="stop after this time")
    parser.add_argument("--dry-run", action="store_true", help="print the commands and do nothing")
    args = parser.parse_args(argv)
    job = Job(args.root.resolve(), SETTINGS, args.seconds, args.dry_run)
    try:
        job.setup()
        job.work_through()
        code = 1 if job.progress["failed"] else 0
    except OutOfTime as error:
        print(f"OUT OF TIME: {error}", flush=True)
        job.progress["stopped"] = str(error)
        code = OUT_OF_TIME
    except Exception as error:
        traceback.print_exc()
        job.progress["failed"].append(f"{type(error).__name__}: {error}")
        code = 1
    job.salvage()
    job.progress["exit_code"] = code
    job.save_progress()
    print(f"JOB ENDS with code {code}; failed: {job.progress['failed'] or 'nothing'}", flush=True)
    return code


REMOTE_IMPORTS = """\
import argparse
from collections.abc import Callable, Mapping, Sequence
import contextlib
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import shutil
import signal
import subprocess
import time
import traceback
from typing import Any
"""
REMOTE_CONSTANTS = (
    "BASE_MODEL_ID", "BASE_MODEL_REVISION", "MANIFEST", "STAGES", "SOURCES", "PACKAGES", "HOLES", "ALL_FIVE", "ROUND_RATES",
    "ROUND_MINUTES", "RULE_SAYS_STOP", "OUT_OF_TIME", "HISTORY", "V1_SUBFOLDER", "V1_TEST", "GPU_CHECK", "STACK_CHECK", "FETCH",
    "MERGE_V1_LAYOUT",
)
REMOTE_PARTS = (StepFailed, OutOfTime, sha256_file, is_compact, Job, remote_main)


def remote_script(settings: Mapping[str, Any]) -> str:
    """The job as one file."""
    return "\n".join([
        "#!/usr/bin/env python3",
        f'"""Stage {settings["stage"]} on a machine with one 24 GB card. Written by scripts/vast_train.py."""',
        "from __future__ import annotations\n",
        REMOTE_IMPORTS,
        *(f"{name} = {globals()[name]!r}" for name in REMOTE_CONSTANTS),
        f"SETTINGS = {dict(settings)!r}",
        "\n",
        "\n\n".join(inspect.getsource(part) for part in REMOTE_PARTS),
        '\nif __name__ == "__main__":\n    raise SystemExit(remote_main())\n',
    ])


def remote_commands(settings: Mapping[str, Any]) -> str:
    """Every command of the job, from the code that will run it."""
    job = Job(Path(vast.REMOTE_DIR), settings, 0, dry=True)
    with contextlib.redirect_stdout(io.StringIO()) as shown:
        job.setup()
        job.work_through()
    return shown.getvalue()


# ---- the rental


def check_budget(args: argparse.Namespace) -> None:
    """Refuse whatever could cost more than the owner's limits, or rent a card that cannot train. NaN fails every comparison."""
    vast.check_limits(args.max_dph, args.max_hours)
    if not 0 < args.max_cost <= vast.MAX_SPEND:
        raise ValueError(f"--max-cost {args.max_cost} is refused: the limit is ${vast.MAX_SPEND:.2f}")
    if not (worst := worst_cost(args)) <= args.max_cost:
        raise ValueError(
            f"{args.max_hours} h at ${args.max_dph:.2f} per hour and ${vast.TRAFFIC_COST:.2f} of traffic can cost ${worst:.2f}, "
            f"over --max-cost {args.max_cost:.2f}: lower --max-hours or --max-dph"
        )
    if not args.max_hours * 60 > RESERVE_MINUTES:
        raise ValueError(f"--max-hours {args.max_hours} leaves nothing beside the {RESERVE_MINUTES} minutes for the download")
    if not LEAST_VRAM <= args.min_vram < math.inf:
        raise ValueError(f"--min-vram {args.min_vram} is refused: the training needs {LEAST_VRAM} GB or more")
    if not CUDA_MIN <= args.cuda_min < math.inf:
        raise ValueError(f"--cuda-min {args.cuda_min} is refused: the image needs a driver for CUDA {CUDA_MIN}")


def worst_cost(args: argparse.Namespace) -> float:
    return round(args.max_hours * args.max_dph + vast.TRAFFIC_COST, 4)


def search_command(min_vram: float, cuda_min: float) -> list[str]:
    query = (
        f"verified=true rentable=true rented=false num_gpus=1 gpu_ram>={min_vram:g} compute_cap>={COMPUTE_CAP} "
        f"cuda_vers>={cuda_min} cpu_arch=amd64 cpu_cores_effective>=8 cpu_ram>=32 disk_space>={vast.DISK_GB} inet_down>=500 "
        "inet_up>=100 inet_down_cost<=0.02 inet_up_cost<=0.02 reliability>=0.98 direct_port_count>=1"
    )
    return ["search", "offers", query, "-o", "dph+", "--storage", str(vast.DISK_GB)]


def fits(offer: Mapping[str, Any], args: argparse.Namespace) -> bool:
    """The offer itself, whatever the search was asked for. What it does not say counts against it."""

    def number(key: str) -> float:
        return float(offer.get(key) or 0)

    return (
        0 < number("dph_total") <= args.max_dph
        and number("compute_cap") >= COMPUTE_CAP
        and number("gpu_ram") >= args.min_vram * 1000
        and number("cuda_max_good") >= args.cuda_min
        and "CN" not in str(offer.get("geolocation"))
    )


def find_offers(args: argparse.Namespace) -> list[dict[str, Any]]:
    offers = [offer for offer in vast.vast(args.vastai_bin, *search_command(args.min_vram, args.cuda_min)) if fits(offer, args)]
    if not offers:
        raise VastError(f"no card with native BF16 and {args.min_vram:g} GB at ${args.max_dph:.2f} per hour or less")
    return sorted(offers, key=lambda offer: offer["dph_total"])


def inputs_of(args: argparse.Namespace) -> dict[str, Path | None]:
    """The files that the stage needs, by their names on the machine."""
    stages = STAGES[args.stage]
    if args.stage == "eval_s1b":
        return {V1_TEST: args.v1_test_split}
    needed = {"antt.gz": args.antt_gz}
    if "s2_sft" in stages or "s3" in stages:
        needed["train_s1.jsonl"] = args.train_s1
    if "s1b" in stages:
        needed["train_s1b.jsonl"] = args.train_s1b
    if "s3" in stages:
        needed["s3_pool.jsonl"] = args.s3_pool
    if "dpo" in stages:
        needed["dpo_pairs.jsonl"] = args.pairs_file
    if "eval_s1b" in stages:
        needed[V1_TEST] = args.v1_test_split
    return needed


def v1_source(args: argparse.Namespace) -> str:
    """Where the first version comes from: `upload`, or REPO@REVISION on Hugging Face. Empty if the stage goes without it."""
    if args.skip_v1 or not V1_STAGES & set(STAGES[args.stage]):
        return ""
    if args.v1_adapter:
        return "upload"
    repo, _, revision = args.v1_hf_repo.partition("@")
    return f"{repo}@{revision or (V1_HF_REVISION if repo == V1_HF_REPO else 'main')}"


def settings_of(args: argparse.Namespace, commit: str = "HEAD") -> dict[str, Any]:
    default_rounds = 3 if args.stage == "all" else 2 if args.stage == "post_s2" else 1
    return {
        "stage": args.stage, "rounds": args.s3_rounds or default_rounds, "v1": v1_source(args),
        "resume": args.resume_adapter is not None, "merged": args.merged_dir is not None, "label": args.model_label or "final",
        "thinking": args.thinking_mode or "none", "budget": args.think_budget or 256,
        "data": [name for name in inputs_of(args) if name.endswith(".jsonl") and name != V1_TEST],  # what is trained on
        "seconds": args.max_hours * 3600 - RESERVE_MINUTES * 60, "repo_commit": commit,
    }


def check_inputs(args: argparse.Namespace) -> None:
    """All that can be wrong before anything is rented."""
    flags = {
        "antt.gz": "--antt-gz", "train_s1.jsonl": "--train-s1", "train_s1b.jsonl": "--train-s1b", "s3_pool.jsonl": "--s3-pool",
        "dpo_pairs.jsonl": "--pairs-file", V1_TEST: "--v1-test-split",
    }
    for name, path in inputs_of(args).items():
        if path is None or not path.is_file() or not path.stat().st_size:
            raise ValueError(f"the stage {args.stage} needs {flags[name]}, found {path}")
    if V1_TEST in inputs_of(args):
        from eval_s1b_tools import load_tasks

        load_tasks(args.v1_test_split)  # it compares the hash of the frozen split
    if "antt.gz" in inputs_of(args):
        with open(args.antt_gz, "rb") as handle:
            if handle.read(2) != b"\x1f\x8b":
                raise ValueError("--antt-gz is not a gzip file")
    if args.out_dir is None or (args.out_dir.exists() and (not args.out_dir.is_dir() or any(args.out_dir.iterdir()))):
        raise ValueError(f"--out-dir must be a new or an empty folder, found {args.out_dir}")
    if args.resume_adapter:
        verify_adapter_safetensors(args.resume_adapter, V2_FULL).raise_if_failed()
        if args.stage == "dpo" and args.thinking_mode and (args.resume_adapter / HISTORY).is_file():
            raise ValueError(f"the adapter carries {HISTORY}, which names the thinking mode: leave --thinking-mode out")
    for adapter in filter(None, (args.v1_adapter, args.s1b_adapter)):
        verify_adapter_safetensors(adapter, V1_ABLATION).raise_if_failed()
    if args.merged_dir:
        vast.verify_merged_dir(args.merged_dir)
    if not shutil.which(args.vastai_bin):
        raise ValueError("the Vast client is missing, see --vastai-bin")


def pack_repo(target: Path) -> str:
    """The committed state as an archive, and its commit. Edits that nobody has committed are named, not uploaded."""

    def git(*command: str) -> str:
        return subprocess.run(["git", "-C", str(REPO_ROOT), *command], capture_output=True, text=True, check=True).stdout

    commit = git("rev-parse", "HEAD").strip()
    git("archive", "--format=tar.gz", "-o", str(target), commit)
    if changed := [line[3:] for line in git("status", "--porcelain", "--untracked-files=no").splitlines()]:
        print(f"NOTE: commit {commit[:12]} is uploaded, without the uncommitted edits in {', '.join(changed)}", flush=True)
    return commit


def pack_adapter(source: Path, target: Path) -> None:
    with tarfile.open(target, "w:gz", compresslevel=1) as archive:
        for name in (ADAPTER_WEIGHTS, ADAPTER_CONFIG, HISTORY):
            if (source / name).is_file():
                archive.add(source / name, name)


def adapters_of(args: argparse.Namespace) -> dict[str, Path]:
    """The adapters to upload, by the names of their folders on the machine."""
    given = {"resume_adapter": args.resume_adapter, "v1_adapter": args.v1_adapter, "s1b_adapter": args.s1b_adapter}
    return {name: path for name, path in given.items() if path}


def pack(args: argparse.Namespace, folder: Path) -> dict[str, Path]:
    """Every upload by its name on the machine."""
    files = {name: path for name, path in inputs_of(args).items() if path}
    files["repo.tgz"] = folder / "repo.tgz"
    settings = settings_of(args, pack_repo(files["repo.tgz"]))
    for name, source in adapters_of(args).items():
        files[f"{name}.tgz"] = folder / f"{name}.tgz"
        pack_adapter(source, files[f"{name}.tgz"])
    if args.merged_dir:
        files |= {f"merged_model/{path.name}": path for path in sorted(args.merged_dir.iterdir()) if path.is_file()}
    files["run_stage.py"] = folder / "run_stage.py"
    files["run_stage.py"].write_text(remote_script(settings), encoding="utf-8")
    return files


def listed_files(text: str) -> dict[str, dict[str, Any]]:
    """The manifest of the machine, which is somebody else's: no path may leave the folder, and nothing large is taken."""
    place = re.compile(r"(?:(?:adapters|eval|reports|s3)(?:/[A-Za-z0-9_][A-Za-z0-9_.-]*)+|progress\.json|scores\.(?:json|md))")
    try:
        files = {str(name): {"bytes": int(item["bytes"]), "sha256": str(item["sha256"])} for name, item in json.loads(text or "{}").items()}
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise BuildFailed(f"the list of results is unreadable: {type(error).__name__}") from error
    for name, item in files.items():
        if not place.fullmatch(name) or not is_compact(name):
            raise BuildFailed(f"the machine offers {name!r}, which is no result")
        if not 0 <= item["bytes"] <= MAX_FILE:
            raise BuildFailed(f"{name} has {item['bytes']} bytes, over the limit")
    if sum(item["bytes"] for item in files.values()) > MAX_TOTAL:
        raise BuildFailed("the results are too large: merged weights stay on the machine")
    return files


def fetch(box: Box, listing: str, out_dir: Path, have: dict[str, str]) -> None:
    """Bring home what is new or has changed. `have` keeps the hashes of what is here."""
    for name, item in listed_files(listing).items():
        if have.get(name) != item["sha256"]:
            target = out_dir / name
            target.parent.mkdir(parents=True, exist_ok=True)
            # Without the size: a file that the job has just replaced would be asked for six times. The hash finds it at once.
            box.pull(f"{vast.REMOTE_DIR}/out/{name}", target)
            if sha256_file(target) != item["sha256"]:
                target.unlink()
                raise BuildFailed(f"{name} arrived damaged")
            have[name] = item["sha256"]


def train_on_box(box: Box, args: argparse.Namespace, uploads: Mapping[str, Path]) -> int:
    """Upload, start, follow the log, and fetch each result as soon as it is there. Returns the exit code of the job."""
    remote = vast.REMOTE_DIR
    box.output("mkdir -p " + " ".join(sorted({str(PurePosixPath(remote, name).parent) for name in uploads})))
    for name, path in uploads.items():
        print(f"upload {name} ({path.stat().st_size / 1e6:.1f} MB)", flush=True)
        box.push(path, f"{remote}/{name}")
    for name in uploads:
        if name.endswith("_adapter.tgz"):
            folder = f"{remote}/{name.removesuffix('.tgz')}"
            box.output(f"mkdir -p {folder} && tar xzf {remote}/{name} -C {folder}")

    # Detached, so that a broken connection does not stop the job.
    seconds = int(box.deadline - time.time() - RESERVE_MINUTES * 60)
    job = f"python3 -u run_stage.py --seconds {seconds} > job.log 2>&1; echo $? > job.exit"
    box.output(f"cd {remote} && (setsid sh -c {shlex.quote(job)} < /dev/null > /dev/null 2>&1 &)")
    seen, failures, code, listing, have = 0, 0, "", "", {}
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")  # a poll may end inside a symbol
    with open(args.out_dir / "job.log", "wb") as log:
        while not code:
            time.sleep(args.poll_seconds)
            try:
                code = box.output(f"cat {remote}/job.exit 2>/dev/null || true").strip()
                news = box.run(f"tail -c +{seen + 1} {remote}/job.log", timeout=60, capture_output=True, check=True).stdout
                latest = box.output(f"cat {remote}/out/{MANIFEST} 2>/dev/null || true")
                failures = 0
            except subprocess.SubprocessError as error:
                failures += 1
                if failures == 10:
                    raise BuildFailed("the machine no longer answers") from error
                code = ""
                continue
            seen += len(news)
            log.write(news)
            log.flush()
            print(decoder.decode(news), end="", flush=True)
            if latest != listing and not code:
                try:
                    fetch(box, latest, args.out_dir, have)
                    listing = latest
                except (BuildFailed, subprocess.SubprocessError, OSError) as error:
                    print(f"download: {error}, once more later", flush=True)
    fetch(box, latest, args.out_dir, have)
    return int(code)


def damaged_adapters(out_dir: Path) -> list[str]:
    """Adapters that came home but could not be used, read here and not on the machine."""
    found = []
    for weights in sorted(out_dir.glob(f"adapters/*/{ADAPTER_WEIGHTS}")):
        profile = V1_ABLATION if "s1b" in weights.parent.name else V2_FULL
        try:
            verify_adapter_safetensors(weights.parent, profile).raise_if_failed()
        except (OSError, ValueError, KeyError) as error:
            found.append(f"{weights.parent.name}: {error}")
    return found


def rent_and_train(args: argparse.Namespace) -> int:
    """Rent, train and destroy. Whatever happens after the first request to rent, the machine is destroyed."""
    check_budget(args)
    check_inputs(args)
    with tempfile.TemporaryDirectory() as folder, vast.signals_as_exceptions():
        uploads = pack(args, Path(folder))  # what cannot be packed must not cost a rental
        offers = find_offers(args)
        label = f"svmini-train-{args.stage}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{secrets.token_hex(3)}"
        args.out_dir.mkdir(parents=True, exist_ok=True)
        begin = time.time()
        deadline = begin + args.max_hours * 3600
        box_id = None
        watchdog = vast.start_watchdog(args.vastai_bin, label, deadline, args.out_dir / "watchdog.log")
        try:
            box_id = vast.create_box(args.vastai_bin, offers, label, args.max_hours, image=TRAIN_IMAGE)
            print(f"rented instance {box_id} as {label}", flush=True)
            known_hosts = args.out_dir / "known_hosts"
            box = vast.wait_for_box(
                args.vastai_bin, label, box_id, args.max_dph,
                lambda host, port: Box(host, port, args.ssh_key, known_hosts, deadline),
            )
            return train_on_box(box, args, uploads)
        finally:
            with vast.signals_ignored():
                vast.destroy_box(args.vastai_bin, label, box_id)  # raises if it cannot confirm, and the watchdog then goes on
                watchdog.terminate()
                watchdog.wait()
                hours = (time.time() - begin) / 3600
                print(f"rented for {hours:.2f} h, at most ${hours * args.max_dph:.2f} and the traffic", flush=True)


def missing_options(args: argparse.Namespace) -> list[str]:
    """What a rental needs beside the files. A plan can do without."""
    missing = []
    if args.stage in ("s3_round", "dpo", "post_s2") and not args.resume_adapter:
        missing.append("--resume-adapter")
    if args.stage == "eval_s1b" and not args.s1b_adapter:
        missing.append("--s1b-adapter")
    if args.stage == "eval_final":  # it runs once, so nothing about it may be a silent default
        if not (args.resume_adapter or args.merged_dir):
            missing.append("--resume-adapter or --merged-dir")
        missing += [flag for flag, value in (("--model-label", args.model_label), ("--thinking-mode", args.thinking_mode)) if not value]
    if args.thinking_mode == "think" and not args.think_budget:
        missing.append("--think-budget")
    return missing


def plan(args: argparse.Namespace) -> str:
    """What a rental would do, in the commands that it would use."""
    show = lambda command: shlex.join(["vastai", *command, "--raw"])
    settings = settings_of(args)
    uploads = ["repo.tgz (git archive HEAD)", *(f"{name} ({path or 'NOT GIVEN'})" for name, path in inputs_of(args).items())]
    uploads += [f"{name}.tgz" for name in adapters_of(args)] + ([f"merged_model/ ({args.merged_dir})"] if args.merged_dir else [])
    notes = [f"a rental needs {missing}" for missing in missing_options(args)]
    if V1_STAGES & set(STAGES[args.stage]):
        source = settings["v1"]
        notes.append("the first version is left out" if not source else "the first version is " + (
            "uploaded" if source == "upload" else f"downloaded there from Hugging Face: {source}, folder {V1_SUBFOLDER}"))
    if args.stage == "s3_round":
        notes.append(f"an adapter that carries {HISTORY} goes on at its next round, without the evaluation of `start`")
    if args.stage == "dpo":
        notes.append(f"an adapter that carries {HISTORY} is compared by that score and in its mode, without the evaluation of `start`")
    if args.stage == "all":
        notes.append("the time may end before the last stage does: what is finished is kept, and the rest can be rented again")
    return f"""\
DRY RUN: nothing is rented, no network is used, $0.00 is spent.

Stage {args.stage}. Limits: ${args.max_dph:.2f} per hour, {args.max_hours} h, at most ${worst_cost(args):.2f} with the traffic, of ${args.max_cost:.2f}.
{"".join(f"NOTE: {note}.{chr(10)}" for note in notes)}
1. Search, then keep the offers at ${args.max_dph:.2f} or less with {args.min_vram:g} GB, compute capability {COMPUTE_CAP / 100} and CUDA {args.cuda_min}:
   {show(search_command(args.min_vram, args.cuda_min))}
2. Start the local watchdog, then rent the cheapest offer. The container destroys itself after {args.max_hours} h:
   {show(vast.create_command("OFFER_ID", "LABEL", args.max_hours, image=TRAIN_IMAGE))}
3. Upload to {vast.REMOTE_DIR}: {", ".join(uploads)}, and the script below.
4. Run it there. It stops by itself {RESERVE_MINUTES} minutes before the time is over. On equal scores the first candidate is taken, as here:

{remote_commands(settings)}
5. Fetch adapters, predictions and reports to {args.out_dir or "OUT_DIR"} whenever a step is done, and compare their SHA-256.
   A file over {MAX_FILE / 1e9:g} GB is refused, and so are merged weights.
6. Always, in `finally`, until two listings in a row show no instance with the label:
   echo y | {show(["destroy", "instance", "INSTANCE_ID"])}
   {show(["show", "instances"])}

---- remote script ----
{remote_script(settings)}"""


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a training or evaluation stage on a rented Vast machine and destroy the machine.")
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--antt-gz", type=Path, help="the AnTT checker for Linux on amd64, packed with gzip; for all but eval_s1b")
    parser.add_argument("--train-s1", type=Path, help="train_s1.jsonl, for s2_sft, s3_round and all")
    parser.add_argument("--train-s1b", type=Path, help="train_s1b.jsonl, for s1b and all")
    parser.add_argument("--s3-pool", type=Path, help="s3_pool.jsonl, for s3_round and all")
    parser.add_argument("--resume-adapter", type=Path, help="s3_round and dpo start from this adapter, s2_sft and all train on from it, eval_final scores it")
    parser.add_argument("--v1-adapter", type=Path, help="local adapter of the first version, instead of the one on Hugging Face")
    parser.add_argument("--v1-hf-repo", default=V1_HF_REPO, metavar="REPO[@REVISION]",
                        help=f"where eval_baselines, eval_s1b and all get {V1_SUBFOLDER}/* of the first version (default: %(default)s, pinned)")
    parser.add_argument("--skip-v1", action="store_true", help="leave the first version out")
    parser.add_argument("--pairs-file", type=Path, help="round_k_dpo_pairs.jsonl of S3, for dpo")
    parser.add_argument("--merged-dir", type=Path, help="merged FP16 model for eval_final, instead of --resume-adapter: 9 GB to upload")
    parser.add_argument("--model-label", help="name of the model in every record and table, for eval_final")
    parser.add_argument("--thinking-mode", choices=("none", "think"),
                        help=f"for eval_final, and for dpo from an adapter without {HISTORY} (then default: none)")
    parser.add_argument("--think-budget", type=int, help="tokens for the thoughts, with --thinking-mode think")
    parser.add_argument("--s1b-adapter", type=Path, help="adapter of the s1b stage, for eval_s1b")
    parser.add_argument("--v1-test-split", type=Path, help="test.jsonl of the first version's benchmark, for eval_s1b")
    parser.add_argument("--s3-rounds", type=int, choices=(1, 2, 3), help="default: 1, or 3 with --stage all")
    parser.add_argument("--out-dir", type=Path, help="new folder for adapters, predictions and reports")
    parser.add_argument("--max-dph", type=float, default=vast.MAX_DPH, help=f"dollars per hour, at most {vast.MAX_DPH}")
    parser.add_argument("--max-cost", type=float, default=vast.MAX_SPEND, help=f"dollars in all, at most {vast.MAX_SPEND}")
    parser.add_argument("--max-hours", type=float, default=4.0, help="the machine is destroyed after this time")
    parser.add_argument("--min-vram", type=float, default=MIN_VRAM, help="GB of the card; an L4 reports 23")
    parser.add_argument("--cuda-min", type=float, default=CUDA_MIN, help="CUDA version that the driver must support")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and the remote script, and rent nothing")
    parser.add_argument("--emit-remote-script", type=Path, metavar="FILE", help="write the remote script alone, and rent nothing")
    parser.add_argument("--vastai-bin", default=os.environ.get("SVMINI_VASTAI_BIN", "vastai"))
    parser.add_argument("--ssh-key", default=os.environ.get("SVMINI_SSH_KEY"))
    parser.add_argument("--poll-seconds", type=float, default=15, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        check_budget(args)
    except ValueError as error:
        parser.error(str(error))
    if args.v1_adapter and (args.skip_v1 or not V1_STAGES & set(STAGES[args.stage])):
        parser.error("--v1-adapter is for eval_baselines, eval_s1b and all, without --skip-v1")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+(@[\w./-]+)?", args.v1_hf_repo):
        parser.error(f"--v1-hf-repo must be REPO or REPO@REVISION, found {args.v1_hf_repo!r}")
    if args.resume_adapter and args.stage in ("eval_baselines", "s1b", "eval_s1b"):
        parser.error(f"--resume-adapter has no use in {args.stage}")
    for flag, stages in {
        "--pairs-file": ("dpo",), "--merged-dir": ("eval_final",), "--model-label": ("eval_final", "post_s2"),
        "--thinking-mode": ("eval_final", "dpo"), "--think-budget": ("eval_final", "dpo"),
        "--s1b-adapter": ("eval_s1b",), "--v1-test-split": ("eval_s1b", "post_s2"),
    }.items():
        if getattr(args, flag[2:].replace("-", "_")) is not None and args.stage not in stages:
            parser.error(f"{flag} has no use in {args.stage}")
    if args.resume_adapter and args.merged_dir:
        parser.error("give --resume-adapter or --merged-dir, not both")
    if args.model_label is not None and not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", args.model_label):
        parser.error("--model-label is also a folder name: letters, digits, `_`, `.` and `-` only")
    if args.think_budget is not None and (args.think_budget < 1 or not args.thinking_mode):
        parser.error("--think-budget must be positive, and it needs --thinking-mode")
    if args.emit_remote_script:
        args.emit_remote_script.write_text(remote_script(settings_of(args)), encoding="utf-8")
        print(f"wrote {args.emit_remote_script}")
        return 0
    if args.dry_run:
        print(plan(args))
        return 0
    if missing := missing_options(args):
        parser.error(f"{args.stage} needs {', '.join(missing)}")
    try:
        check_inputs(args)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    try:
        code = rent_and_train(args)
    except BoxStillAlive as error:
        print(f"DANGER: {error}", file=sys.stderr)
        return 3
    except (VastError, BuildFailed, OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        print(f"vast_train: failed: {error}\nwhat came home before is in {args.out_dir}", file=sys.stderr)
        return 1
    if damaged := damaged_adapters(args.out_dir):
        print("vast_train: unusable adapters: " + "; ".join(damaged), file=sys.stderr)
        code = code or 1
    progress = args.out_dir / "progress.json"
    best = json.loads(progress.read_text(encoding="utf-8")).get("best") if progress.is_file() else None
    if best:
        print(f"best on dev_150: {best['label']}, {best['passed']} passed, in {args.out_dir / best['adapter']}")
    print(f"the job ended with code {code}, results in {args.out_dir}")
    return code if code in (0, OUT_OF_TIME) else 1


if __name__ == "__main__":
    raise SystemExit(main())
