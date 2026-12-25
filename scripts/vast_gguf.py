"""Quantize the merged checkpoint on a rented Vast machine, measure it on the CPU, and always destroy the machine.

    python3 scripts/vast_gguf.py --merged-dir MERGED --calib imatrix_calib.txt --out-dir OUT --dry-run
    python3 scripts/vast_gguf.py --merged-dir MERGED --calib imatrix_calib.txt --out-dir OUT
    python3 scripts/vast_gguf.py --emit-remote-script build_gguf.py

The first form prints the search, every command and the remote script, and touches no network. The second one rents. The third
one writes the build script alone, which runs on any rented Linux machine with Python 3.11 or newer.

Spending is bounded three times. No offer above $0.35 per hour is taken, and the longest rental with its traffic may not pass
$2.00. The machine is destroyed in a `finally`, and two consecutive listings must confirm it. If this process dies, a
detached local watchdog destroys the machine at once, and a timer on the machine itself does so when `--max-hours` are over,
with the key that Vast gives every container for its own instance. No key of the account is ever sent.

The build checks the merge, converts to an F16 GGUF, runs `llama-imatrix`, and writes one file per variant:

    Q4_K_M-imatrix                  plain Q4_K_M
    Q4_K_M-deltanet-q6k-imatrix     the same, with the DeltaNet mixers in Q6_K and their small gates in Q8_0
    Q5_K_M-imatrix                  the fallback, if Q4 loses more than two points

The `--tensor-type` patterns are made from the names in the converted file, and every quantized file is read back to confirm
its tensor types. `gguf_build_report.json` holds sizes, hashes, tensor types, CPU speed and peak memory.
SVMINI_VASTAI_BIN and SVMINI_SSH_KEY name the Vast client and the private key that the account knows.
Exit code 0 means built, 1 means failed and destroyed, 2 means refused before renting, 3 means that A MACHINE MAY STILL RUN.
"""
from __future__ import annotations

import argparse
import codecs
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
import inspect
import json
import math
import os
from pathlib import Path
import re
import secrets
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
for entry in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import freeze_weights
from freeze_weights import (
    EXTRA_RULES, GGUF, MODEL_NAME, NAME_RULES, GGUFError, Tensor, banned_strings, gguf_strings, read_gguf, read_tensor_file,
    sha256_file, tensor_types, verify_merged_dir,
)

from svmini.constants import BASE_MODEL_ID, DELTANET_LAYERS

MAX_DPH = 0.35  # dollars per hour, disk included
MAX_SPEND = 2.00  # dollars
TRAFFIC_COST = 0.40  # dollars: about 10 GB up and 10 GB down, at no more than $0.02 per GB
DISK_GB = 80
IMAGE = "pytorch/pytorch:2.14.1-cuda13.0-cudnn9-devel"
QUERY = (
    "verified=true rentable=true rented=false num_gpus=1 gpu_ram>=15 cuda_vers>=13.0 cpu_arch=amd64 cpu_cores_effective>=8 "
    f"cpu_ram>=32 disk_space>={DISK_GB} inet_down>=500 inet_down_cost<=0.02 inet_up_cost<=0.02 reliability>=0.98 direct_port_count>=1"
)
API = "https://console.vast.ai/api/v0/instances/"
REMOTE_DIR = "/workspace/svmini"
REPORT = "gguf_build_report.json"

LLAMA_REPO = "https://github.com/ggml-org/llama.cpp"
LLAMA_TAG = "b13563"
LLAMA_COMMIT = "cf11ccf42ac683a251039bb1353d98f52855d5b3"
CONVERT_PACKAGES = ("transformers==5.27.1", "sentencepiece==0.2.3", "protobuf==7.37.1", "safetensors==0.8.0")
VARIANTS = {  # name -> base type, DeltaNet override
    "Q4_K_M-imatrix": ("Q4_K_M", False),
    "Q4_K_M-deltanet-q6k-imatrix": ("Q4_K_M", True),
    "Q5_K_M-imatrix": ("Q5_K_M", False),
}
SMALL_GATE = 1 << 20  # a DeltaNet matrix with fewer weights costs next to nothing in Q8_0
IMATRIX_CTX = 2048
IMATRIX_CHUNKS = 200
SERVER_CTX = 8192
BENCH_THREADS = 8
RAM_TARGET, RAM_LIMIT = 3_500_000_000, 4_000_000_000
METADATA = {
    "general.name": MODEL_NAME, "general.basename": "SVMini", "general.version": "v2", "general.size_label": "4B",
    "general.base_models": [
        {"name": BASE_MODEL_ID.split("/")[1], "organization": "Qwen", "repo_url": f"https://huggingface.co/{BASE_MODEL_ID}"}
    ],
    "general.tags": ["text-generation", "theorem-proving", "rattle"],
}


# ---- the build on the rented machine: standard library only, copied into the remote script


def run(command: Sequence[Any], **options: Any) -> subprocess.CompletedProcess:
    print("+ " + shlex.join(map(str, command)), flush=True)
    return subprocess.run([str(part) for part in command], check=True, **options)


def run_measured(command: Sequence[Any], env: Mapping[str, str]) -> tuple[str, int]:
    """Standard output and peak resident memory in bytes of one command."""
    print("+ " + shlex.join(map(str, command)), flush=True)
    with tempfile.TemporaryFile() as output:
        process = subprocess.Popen([str(part) for part in command], stdout=output, env=env)
        _, status, usage = os.wait4(process.pid, 0)
        process.returncode = os.waitstatus_to_exitcode(status)
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, command)
        output.seek(0)
        return output.read().decode(), usage.ru_maxrss * 1024


def usable_cores() -> int:
    """The cores of the container. `os.cpu_count()` gives those of the whole host."""
    cores = len(os.sched_getaffinity(0))
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        return cores if quota == "max" else max(1, min(cores, int(quota) // int(period)))
    except (OSError, ValueError):
        return cores


def build_llama(work: Path, cores: int) -> dict[str, Any]:
    """The pinned llama.cpp: CPU tools for all that is measured, and a CUDA build of `llama-imatrix` where possible."""
    if missing := [tool for tool in ("git", "cmake", "g++") if not shutil.which(tool)]:
        print(f"installing {', '.join(missing)}")
        run(["apt-get", "update", "-qq"])
        run(["apt-get", "install", "-y", "-qq", "git", "cmake", "build-essential"])
    source = work / "llama.cpp"
    if not source.is_dir():
        run(["git", "clone", "-q", "--depth", "1", "--branch", LLAMA_TAG, LLAMA_REPO, source])
    commit = run(["git", "-C", source, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if commit != LLAMA_COMMIT:
        raise RuntimeError(f"llama.cpp {LLAMA_TAG} is commit {commit}, expected {LLAMA_COMMIT}")

    def compile_tools(folder: Path, targets: Sequence[str], *flags: str, jobs: int = cores) -> Path:
        off = ("BUILD_SHARED_LIBS", "LLAMA_BUILD_TESTS", "LLAMA_BUILD_EXAMPLES", "LLAMA_USE_PREBUILT_UI", "LLAMA_OPENSSL")
        run(["cmake", "-S", source, "-B", folder, "-DCMAKE_BUILD_TYPE=Release", *(f"-D{name}=OFF" for name in off), *flags],
            stdout=subprocess.DEVNULL)
        run(["cmake", "--build", folder, "-j", jobs, "--target", *targets], stdout=subprocess.DEVNULL)
        return folder / "bin"

    tools = compile_tools(work / "build-cpu", ("llama-imatrix", "llama-quantize", "llama-bench", "llama-server"))
    found = {name: tools / f"llama-{name}" for name in ("imatrix", "quantize", "bench", "server")}
    backend = "cpu"
    if shutil.which("nvidia-smi") and shutil.which("nvcc"):
        try:
            # Every nvcc job takes gigabytes of memory, so many cores must not mean as many jobs.
            folder = compile_tools(work / "build-cuda", ("llama-imatrix",), "-DGGML_CUDA=ON", jobs=min(cores, 8))
            found["imatrix"] = folder / "llama-imatrix"
            backend = "cuda"
        except subprocess.CalledProcessError as error:
            print(f"no CUDA build, so the imatrix runs on the CPU: {error}", flush=True)

    packages = work / "packages"
    wanted = [*CONVERT_PACKAGES]
    if subprocess.run([sys.executable, "-c", "import torch"], capture_output=True).returncode:
        wanted.append("torch")
    run([sys.executable, "-m", "pip", "install", "-q", "--target", packages, *wanted])
    return found | {"convert": source / "convert_hf_to_gguf.py", "python_path": f"{source / 'gguf-py'}:{packages}", "backend": backend}


def deltanet_overrides(tensors: Sequence[Tensor]) -> dict[str, str]:
    """`--tensor-type` patterns and types for the DeltaNet mixers, from the names that the converter really wrote.

    The names differ between versions of llama.cpp: this one joins the input projections as `attn_qkv_gate` and the two
    gates as `ssm_beta_alpha`. So a layer counts as DeltaNet if it holds `ssm_` tensors, and every matrix of its mixer is
    taken. Norms, state vectors and convolution kernels are never quantized. The quantizer takes the first pattern that
    matches anywhere in a name, and it puts patterns in lower case, so each pattern is anchored and names its layers.
    """
    layers: dict[int, list[tuple[str, Tensor]]] = {}
    for tensor in tensors:
        if match := re.fullmatch(r"blk\.(\d+)\.(\w+)\.weight", tensor.name):
            layers.setdefault(int(match[1]), []).append((match[2], tensor))
    mixers = sorted(layer for layer, parts in layers.items() if any(part.startswith("ssm_") for part, _ in parts))
    if mixers != sorted(DELTANET_LAYERS):
        raise RuntimeError(f"DeltaNet tensors in the layers {mixers}, expected {sorted(DELTANET_LAYERS)}")
    chosen: dict[str, str] = {}
    counts: dict[str, int] = {}
    for layer in mixers:
        for part, tensor in layers[layer]:
            matrix = len(tensor.shape) == 2 and tensor.shape[0] % 256 == 0
            if part.startswith(("ssm_", "attn_")) and not part.endswith("_norm") and matrix:
                chosen[part] = "q8_0" if math.prod(tensor.shape) < SMALL_GATE else "q6_k"
                counts[part] = counts.get(part, 0) + 1
    if not chosen or set(counts.values()) != {len(mixers)}:
        raise RuntimeError(f"the DeltaNet matrices are not the same in all {len(mixers)} layers: {counts}")
    numbers = "|".join(map(str, mixers))
    patterns = {rf"^blk\.(?:{numbers})\.{part}\.weight$": kind for part, kind in sorted(chosen.items())}
    # Tied embeddings are the output matrix as well.
    whole = {tensor.name for tensor in tensors} & {"token_embd.weight", "output.weight"}
    return patterns | {f"^{name.removesuffix('.weight')}\\.weight$": "q6_k" for name in sorted(whole)}


def check_overrides(tensors: Sequence[Tensor], overrides: Mapping[str, str]) -> None:
    """The quantizer may fall back to another type with no more than a warning, so the file itself has to show the types."""
    for pattern, kind in overrides.items():
        types = {tensor.type for tensor in tensors if re.search(pattern, tensor.name)}
        if types != {kind.upper()}:
            raise RuntimeError(f"{pattern} should be {kind}, but the file has {sorted(types)}")


def check_server(server: Path, model: str, threads: int, prompt: str, env: Mapping[str, str]) -> dict[str, Any]:
    """Load the file as a prover would, answer one real prompt, and read the peak memory with a full-size context."""
    port = 18080
    command = [server, "-m", model, "-c", SERVER_CTX, "-np", 1, "-t", threads, "--host", "127.0.0.1", "--port", port]
    print("+ " + shlex.join(map(str, command)), flush=True)
    with open("llama-server.log", "wb") as log:
        process = subprocess.Popen([str(part) for part in command], stdout=log, stderr=subprocess.STDOUT, env=env)
    try:
        for _ in range(180):
            if process.poll() is not None:
                raise RuntimeError(f"llama-server stopped with code {process.returncode}, see llama-server.log")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5).close()
                break
            except OSError:
                time.sleep(1)
        body = json.dumps({"prompt": prompt, "n_predict": 64, "temperature": 0}).encode()
        request = urllib.request.Request(f"http://127.0.0.1:{port}/completion", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=600) as response:
            answer = json.load(response)
        if not answer["content"].strip():
            raise RuntimeError("llama-server gave an empty answer")
        status = Path(f"/proc/{process.pid}/status").read_text()
        peak = int(re.search(r"VmHWM:\s+(\d+) kB", status)[1]) * 1024
        speed = answer.get("timings", {}).get("predicted_per_second")
        return {"context": SERVER_CTX, "peak_rss_bytes": peak, "tokens_per_second": speed}
    finally:
        process.kill()
        process.wait()


def measure(tools: Mapping[str, Any], model: str, threads: int, prompt: str) -> dict[str, Any]:
    """Speed and memory on the CPU alone."""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    output, peak = run_measured(
        [tools["bench"], "-m", model, "-p", 512, "-n", 128, "-t", threads, "-ngl", 0, "-r", 3, "-o", "json"], env
    )
    speeds = {("pp" if row["n_prompt"] else "tg") + str(row["n_prompt"] or row["n_gen"]): row["avg_ts"] for row in json.loads(output)}
    server = check_server(tools["server"], model, threads, prompt, env)
    highest = max(peak, server["peak_rss_bytes"])
    verdict = "within target" if highest <= RAM_TARGET else "within limit" if highest <= RAM_LIMIT else "OVER LIMIT"
    return {
        "threads": threads, "pp512_tokens_per_second": round(speeds["pp512"], 2), "tg128_tokens_per_second": round(speeds["tg128"], 2),
        "bench_peak_rss_bytes": peak, "server": server, "peak_rss_gb": round(highest / 1e9, 3), "ram_check": verdict,
    }


def remote_build(merged: Path, calib: Path, work: Path, variants: Sequence[str], threads: int, keep_mtp: bool) -> dict[str, Any]:
    begin = time.time()
    merged, calib = merged.resolve(), calib.resolve()
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)  # llama.cpp writes the paths that it is given into the file, so it is given bare names
    merge = verify_merged_dir(merged)
    if merge["merge_report"] is None:
        print("WARNING: no merge-report.json, so nothing shows that the merge ran in FP32", flush=True)
    text = calib.read_text(encoding="utf-8")
    if calib != Path.cwd() / "imatrix_calib.txt":
        shutil.copyfile(calib, "imatrix_calib.txt")
    cores = usable_cores()
    tools = build_llama(Path.cwd(), cores)

    Path("metadata.json").write_text(json.dumps(METADATA), encoding="utf-8")
    run(
        [sys.executable, tools["convert"], os.path.relpath(merged), "--outfile", "model-f16.gguf", "--outtype", "f16",
         "--model-name", MODEL_NAME, "--metadata", "metadata.json", *([] if keep_mtp else ["--no-mtp"])],
        env={**os.environ, "PYTHONPATH": tools["python_path"]},
    )
    name_rules, extra_rules = ([(rule, re.compile(bytes.fromhex(p).decode(), flags)) for rule, p, flags in part] for part in RULES_HEX)

    def read_clean(file: str) -> GGUF:
        header = read_gguf(file)
        if found := banned_strings(gguf_strings(header, file), name_rules, extra_rules):
            raise RuntimeError(f"{file}: {'; '.join(found)}")
        if header.metadata.get("general.name") != MODEL_NAME:
            raise RuntimeError(f"{file}: general.name is {header.metadata.get('general.name')!r}")
        return header

    overrides = deltanet_overrides(read_clean("model-f16.gguf").tensors)
    print("DeltaNet overrides:\n  " + "\n  ".join(f"{pattern} -> {kind}" for pattern, kind in overrides.items()), flush=True)

    # Without --parse-special the chat markers would be measured as plain text.
    run([
        tools["imatrix"], "-m", "model-f16.gguf", "-f", "imatrix_calib.txt", "-o", "imatrix.dat", "--output-format", "dat",
        "--chunks", IMATRIX_CHUNKS, "-c", IMATRIX_CTX, "-b", IMATRIX_CTX, "--parse-special", "--no-ppl", "-t", cores,
        *(["-ngl", 99] if tools["backend"] == "cuda" else []),
    ])

    marker = "<|im_start|>assistant\n"
    prompt = text[: text.index(marker)] + marker + "<think>\n\n</think>\n\n"
    built = []
    for variant in variants:
        base, hybrid = VARIANTS[variant]
        file = f"{MODEL_NAME}-{variant}.gguf"
        chosen = overrides if hybrid else {}
        flags = [part for pattern, kind in chosen.items() for part in ("--tensor-type", f"{pattern}={kind}")]
        run([tools["quantize"], "--imatrix", "imatrix.dat", *flags, "model-f16.gguf", file, base, cores])
        header = read_clean(file)
        check_overrides(header.tensors, chosen)
        built.append({
            "variant": variant, "file": file, "bytes": os.path.getsize(file), "sha256": sha256_file(file),
            "tensor_type_overrides": chosen, "tensor_types": tensor_types(header.tensors),
            "cpu": measure(tools, file, min(threads, cores), prompt),
        })
        print(json.dumps(built[-1], indent=2), flush=True)

    cpu = re.search(r"model name\s*:\s*(.+)", Path("/proc/cpuinfo").read_text())
    report = {
        "schema": "svmini.gguf_build.v1", "name": MODEL_NAME, "llama_cpp": {"tag": LLAMA_TAG, "commit": LLAMA_COMMIT},
        "merged": merge, "mtp_layer": keep_mtp,
        "f16": {"bytes": os.path.getsize("model-f16.gguf"), "sha256": sha256_file("model-f16.gguf")},
        "imatrix": {
            "file": "imatrix.dat", "bytes": os.path.getsize("imatrix.dat"), "sha256": sha256_file("imatrix.dat"),
            "calib_sha256": sha256_file("imatrix_calib.txt"), "max_chunks": IMATRIX_CHUNKS, "context": IMATRIX_CTX,
            "backend": tools["backend"],
        },
        "variants": built, "machine": {"cpu": cpu[1] if cpu else None, "cores": cores}, "seconds": round(time.time() - begin),
    }
    Path(REPORT).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"BUILD OK in {report['seconds']} s", flush=True)
    return report


def remote_main() -> int:
    parser = argparse.ArgumentParser(description="Quantize a merged checkpoint and measure it on the CPU.")
    parser.add_argument("--merged-dir", type=Path, default=Path("merged"))
    parser.add_argument("--calib", type=Path, default=Path("imatrix_calib.txt"))
    parser.add_argument("--work-dir", type=Path, default=Path("."))
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=DEFAULTS["variants"])
    parser.add_argument("--bench-threads", type=int, default=DEFAULTS["bench_threads"])
    parser.add_argument("--keep-mtp", action="store_true", default=DEFAULTS["keep_mtp"])
    args = parser.parse_args()
    remote_build(args.merged_dir, args.calib, args.work_dir, args.variants, args.bench_threads, args.keep_mtp)
    return 0


REMOTE_IMPORTS = """\
import argparse
from collections.abc import Iterable, Iterator, Mapping, Sequence
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any, NamedTuple
import urllib.request
"""
REMOTE_CONSTANTS = {
    freeze_weights: ("GGUF_SCALARS", "GGML_TYPES", "LORA_WEIGHT", "VOCABULARY", "EXPECTED_LORA_PAIR_COUNT", "DELTANET_LAYERS"),
    sys.modules[__name__]: (
        "MODEL_NAME", "LLAMA_REPO", "LLAMA_TAG", "LLAMA_COMMIT", "CONVERT_PACKAGES", "VARIANTS", "SMALL_GATE", "IMATRIX_CTX",
        "IMATRIX_CHUNKS", "SERVER_CTX", "RAM_TARGET", "RAM_LIMIT", "METADATA", "REPORT",
    ),
}
REMOTE_PARTS = (
    GGUFError, Tensor, GGUF, read_gguf, gguf_strings, banned_strings, tensor_types, sha256_file, read_tensor_file,
    verify_merged_dir, run, run_measured, usable_cores, build_llama, deltanet_overrides, check_overrides, check_server, measure,
    remote_build, remote_main,
)


def remote_script(variants: Sequence[str], bench_threads: int = BENCH_THREADS, keep_mtp: bool = False) -> str:
    """The build as one file. The banned names stay in hex, so that the script is clean as well."""
    constants = {name: getattr(module, name) for module, names in REMOTE_CONSTANTS.items() for name in names}
    constants["RULES_HEX"] = [
        [(rule, pattern.pattern.encode().hex(), pattern.flags) for rule, pattern in rules] for rules in (NAME_RULES, EXTRA_RULES)
    ]
    constants["DEFAULTS"] = {"variants": list(variants), "bench_threads": bench_threads, "keep_mtp": keep_mtp}
    return "\n".join([
        "#!/usr/bin/env python3",
        f'"""Build the {MODEL_NAME} GGUF files with llama.cpp {LLAMA_TAG}. Written by scripts/vast_gguf.py."""',
        "from __future__ import annotations\n",
        REMOTE_IMPORTS,
        *(f"{name} = {value!r}" for name, value in constants.items()),
        "\n",
        "\n\n".join(inspect.getsource(part) for part in REMOTE_PARTS),
        '\nif __name__ == "__main__":\n    raise SystemExit(remote_main())\n',
    ])


# ---- the rental


class VastError(RuntimeError):
    """The Vast client failed or gave no usable answer."""


class BuildFailed(RuntimeError):
    """The build did not finish. The machine is destroyed all the same."""


class BoxStillAlive(RuntimeError):
    """Nothing confirms that the machine is gone."""


def check_limits(max_dph: float, max_hours: float) -> None:
    """Refuse a price or a duration over the owner's limits. A NaN fails both comparisons."""
    if not 0 < max_dph <= MAX_DPH:
        raise ValueError(f"--max-dph {max_dph} is refused: the limit is ${MAX_DPH:.2f} per hour")
    if not TRAFFIC_COST < max_hours * max_dph + TRAFFIC_COST <= MAX_SPEND:
        raise ValueError(
            f"--max-hours {max_hours} at ${max_dph:.2f} per hour and ${TRAFFIC_COST:.2f} of traffic is refused: "
            f"the limit is ${MAX_SPEND:.2f} in all"
        )


def search_command() -> list[str]:
    return ["search", "offers", QUERY, "-o", "dph+", "--storage", str(DISK_GB)]


def self_destruct_command(seconds: int) -> str:
    """Start script of the container: when the time is over, it destroys its own instance, again and again until it is gone."""
    call = (
        "import os, urllib.request as u; u.urlopen(u.Request("
        f"'{API}' + os.environ['CONTAINER_ID'] + '/', b'{{}}', "
        "{'Authorization': 'Bearer ' + os.environ['CONTAINER_API_KEY'], 'Content-Type': 'application/json'}, method='DELETE'), timeout=60)"
    )
    loop = f"sleep {seconds}; while :; do python3 -c {shlex.quote(call)}; sleep 30; done"
    return f"nohup sh -c {shlex.quote(loop)} > /var/log/self-destruct.log 2>&1 &"


def create_command(offer_id: int | str, label: str, max_hours: float, image: str = IMAGE) -> list[str]:
    return [
        "create", "instance", str(offer_id), "--image", image, "--disk", str(DISK_GB), "--ssh", "--direct", "--cancel-unavail",
        "--label", label, "--onstart-cmd", self_destruct_command(int(max_hours * 3600)),
    ]


def vast(client: str, *args: str, timeout: float = 120) -> Any:
    """The answer of the Vast client. Its own output is cut, and the account's key is never on the command line.

    `destroy` has no answer here, since only a listing shows that a machine is gone. Version 1.15.1 prints nothing after a
    success, and without a flag that other versions refuse it first asks for a `y`. Standard input gives it in any version.
    """
    destroy = args[0] == "destroy"
    try:
        done = subprocess.run(
            [client, *args, "--raw"], input="y\n" if destroy else None, capture_output=True, text=True, timeout=timeout
        )
        if done.returncode:
            raise VastError(f"vastai {' '.join(args[:2])}: {(done.stderr or done.stdout)[-300:].strip()}")
        return None if destroy else json.loads(done.stdout)
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        raise VastError(f"vastai {' '.join(args[:2])}: {type(error).__name__}") from error


def labelled(client: str, label: str, box_id: int | None = None) -> list[dict[str, Any]]:
    rows = vast(client, "show", "instances")
    if not isinstance(rows, list):
        raise VastError("vastai show instances: no list")
    return [row for row in rows if row.get("label") == label or (box_id is not None and row.get("id") == box_id)]


def destroy_box(client: str, label: str, box_id: int | None = None, *, attempts: int = 12, pause: float = 5) -> None:
    """Destroy every instance with this label, and confirm by two listings in a row that none is left.

    The label also finds a machine whose creation timed out on our side. A failed listing confirms nothing.
    """
    confirmed = 0
    for attempt in range(attempts):
        if attempt:
            time.sleep(pause)
        targets = {box_id} - {None}
        try:
            alive = {row["id"] for row in labelled(client, label, box_id)}
            confirmed = 0 if alive else confirmed + 1
            targets = alive | (targets if attempt == 0 else set())
        except VastError as error:
            confirmed = 0
            print(f"destroy: {error}", file=sys.stderr, flush=True)
        for target in sorted(targets):
            try:
                vast(client, "destroy", "instance", str(target))
                print(f"destroy: instance {target} asked to go", flush=True)
            except VastError as error:
                print(f"destroy: {error}", file=sys.stderr, flush=True)
        if confirmed == 2:
            print("destroy: confirmed, no instance with this label is left", flush=True)
            return
    raise BoxStillAlive(f"instance {box_id or '(id unknown)'} with label {label} may still run. Run: vastai show instances")


def watch(client: str, label: str, parent: int, deadline: float) -> None:
    """Body of the detached watchdog: destroy as soon as the parent is gone or the time is over."""
    while time.time() < deadline and os.getppid() == parent:
        time.sleep(5)
    destroy_box(client, label, attempts=120, pause=30)


def start_watchdog(client: str, label: str, deadline: float, log_path: Path) -> subprocess.Popen:
    command = [
        sys.executable, str(Path(__file__).resolve()), "--watchdog", label, "--parent", str(os.getpid()),
        "--deadline", str(deadline), "--vastai-bin", client,
    ]
    with open(log_path, "ab") as log:
        return subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)


@contextmanager
def signals_as_exceptions() -> Iterator[None]:
    """SIGTERM and SIGHUP end Python without running any `finally`, unless they are turned into an exception."""

    def stop(number: int, _: Any) -> None:
        raise SystemExit(128 + number)

    previous = {number: signal.signal(number, stop) for number in (signal.SIGTERM, signal.SIGHUP)}
    try:
        yield
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


@contextmanager
def signals_ignored() -> Iterator[None]:
    """A second Ctrl-C must not stop the destruction."""
    previous = {number: signal.signal(number, signal.SIG_IGN) for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    try:
        yield
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


def find_offers(client: str, max_dph: float) -> list[dict[str, Any]]:
    """Offers within the price, cheapest first. The price is compared here again, whatever the search returned."""
    offers = [
        offer for offer in vast(client, *search_command())
        if 0 < float(offer.get("dph_total") or math.inf) <= max_dph and "CN" not in str(offer.get("geolocation"))
    ]
    if not offers:
        raise VastError(f"no offer at ${max_dph:.2f} per hour or less")
    return sorted(offers, key=lambda offer: offer["dph_total"])


def create_box(client: str, offers: Sequence[Mapping[str, Any]], label: str, max_hours: float, image: str = IMAGE) -> int:
    for offer in offers[:5]:
        try:
            answer = vast(client, *create_command(offer["id"], label, max_hours, image=image))
            if answer.get("success") and answer.get("new_contract"):
                return int(answer["new_contract"])
            print(f"offer {offer['id']} was refused", flush=True)
        except VastError as error:
            print(f"offer {offer['id']}: {error}", flush=True)
        # An answer that got lost may still have rented the machine. Never rent a second one beside it.
        if found := labelled(client, label):
            return int(found[0]["id"])
    raise VastError("no offer could be rented")


class Box:
    """Commands and files over SSH. Transfers go on where they broke off."""

    def __init__(self, host: str, port: int | str, key: str | None, known_hosts: Path, deadline: float) -> None:
        options = (
            "StrictHostKeyChecking=accept-new", f"UserKnownHostsFile={known_hosts}", "BatchMode=yes", "LogLevel=ERROR",
            "ConnectTimeout=15", "ServerAliveInterval=30",
        )
        identity = ["-i", key] if key else []
        self.ssh = ["ssh", *identity, "-p", str(port), *(part for option in options for part in ("-o", option)), f"root@{host}"]
        self.deadline = deadline

    def run(self, command: str, *, timeout: float | None = None, **options: Any) -> subprocess.CompletedProcess:
        left = self.deadline - time.time()
        if left <= 0:
            raise BuildFailed("the time is over")
        return subprocess.run([*self.ssh, command], timeout=min(left, timeout or left), **options)

    def output(self, command: str, timeout: float = 60) -> str:
        return self.run(command, timeout=timeout, capture_output=True, text=True, check=True).stdout

    def push(self, source: Path, target: str) -> None:
        size, place = source.stat().st_size, shlex.quote(target)
        count = f"stat -c %s {place} 2>/dev/null || echo -1"  # a missing file is not an empty one
        for _ in range(6):
            try:
                have = int(self.output(count))
                if have == size:
                    return
                resume = 0 < have < size
                with open(source, "rb", buffering=0) as handle:
                    handle.seek(have if resume else 0)
                    self.run(f"cat {'>>' if resume else '>'} {place}", stdin=handle)
                if int(self.output(count)) == size:
                    return
            except subprocess.SubprocessError as error:
                print(f"upload of {source.name}: {type(error).__name__}, going on", flush=True)
                time.sleep(5)
        raise BuildFailed(f"could not upload {source.name}")

    def pull(self, source: str, target: Path, size: int | None = None) -> None:
        part = target.with_name(target.name + ".part")
        part.unlink(missing_ok=True)
        for _ in range(6):
            have = part.stat().st_size if part.exists() else 0
            try:
                with open(part, "ab") as handle:
                    done = self.run(f"tail -c +{have + 1} {shlex.quote(source)}", stdout=handle)
                if done.returncode == 0 and size in (None, part.stat().st_size):
                    part.replace(target)
                    return
            except subprocess.SubprocessError as error:
                print(f"download of {target.name}: {type(error).__name__}, going on", flush=True)
            time.sleep(5)
        raise BuildFailed(f"could not download {target.name}")


def wait_for_box(client: str, label: str, box_id: int, max_dph: float, connect: Any, *, patience: float = 1200) -> Any:
    """The first SSH endpoint that answers. The price of the running instance is compared once more."""
    end = time.time() + patience
    while time.time() < end:
        try:
            rows = labelled(client, label, box_id)
        except VastError as error:
            print(error, flush=True)
            rows = []
        for row in rows:
            if float(row.get("dph_total") or 0) > max_dph:
                raise BuildFailed(f"the instance costs ${row['dph_total']} per hour, over ${max_dph:.2f}")
            mapped = (row.get("ports") or {}).get("22/tcp")
            direct = [(row["public_ipaddr"].strip(), mapped[0]["HostPort"])] if mapped and row.get("public_ipaddr") else []
            proxy = [(row["ssh_host"], row["ssh_port"])] if row.get("ssh_host") else []
            for host, port in direct + proxy:
                box = connect(host, port)
                try:
                    box.output("python3 -c 'import sys; assert sys.version_info >= (3, 11)'", timeout=30)
                    return box
                except subprocess.SubprocessError:
                    pass
        time.sleep(10)
    raise BuildFailed("the machine never answered over SSH")


def build_on_box(box: Box, args: argparse.Namespace) -> dict[str, Any]:
    """Upload, build, download. The report's hashes must be those of the files that arrive."""
    box.output(f"mkdir -p {REMOTE_DIR}/merged")
    with tempfile.TemporaryDirectory() as folder:
        script = Path(folder, "build_gguf.py")
        script.write_text(remote_script(args.variants, args.bench_threads, args.keep_mtp), encoding="utf-8")
        box.push(script, f"{REMOTE_DIR}/build_gguf.py")
    box.push(args.calib, f"{REMOTE_DIR}/imatrix_calib.txt")
    for path in sorted(args.merged_dir.iterdir()):
        if path.is_file():
            print(f"upload {path.name} ({path.stat().st_size / 1e6:.0f} MB)", flush=True)
            box.push(path, f"{REMOTE_DIR}/merged/{path.name}")

    # Detached, so that a broken connection does not stop the build.
    build = "python3 -u build_gguf.py > build.log 2>&1; echo $? > build.exit"
    box.output(f"cd {REMOTE_DIR} && (setsid sh -c {shlex.quote(build)} < /dev/null > /dev/null 2>&1 &)")
    seen, failures, code = 0, 0, ""
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")  # a poll may end inside a symbol
    while not code:
        time.sleep(args.poll_seconds)
        try:
            code = box.output(f"cat {REMOTE_DIR}/build.exit 2>/dev/null || true").strip()
            news = box.run(f"tail -c +{seen + 1} {REMOTE_DIR}/build.log", timeout=60, capture_output=True, check=True).stdout
            failures = 0
        except subprocess.SubprocessError as error:
            failures += 1
            if failures == 10:
                raise BuildFailed("the machine no longer answers") from error
            continue
        seen += len(news)
        print(decoder.decode(news), end="", flush=True)
    if code != "0":
        raise BuildFailed(f"the remote build ended with code {code}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    box.pull(f"{REMOTE_DIR}/{REPORT}", args.out_dir / REPORT)
    report = json.loads((args.out_dir / REPORT).read_text(encoding="utf-8"))
    if report["imatrix"]["calib_sha256"] != sha256_file(args.calib):
        raise BuildFailed("the imatrix was measured on another calibration text")
    for item in (report["imatrix"], *report["variants"]):
        name = Path(item["file"]).name
        print(f"download {name} ({item['bytes'] / 1e6:.0f} MB)", flush=True)
        box.pull(f"{REMOTE_DIR}/{name}", args.out_dir / name, item["bytes"])
        if sha256_file(args.out_dir / name) != item["sha256"]:
            raise BuildFailed(f"{name} arrived damaged")
    return report


def rent_and_build(args: argparse.Namespace) -> dict[str, Any]:
    """Rent, build and destroy. Whatever happens after the first request to rent, the machine is destroyed."""
    check_limits(args.max_dph, args.max_hours)
    verify_merged_dir(args.merged_dir)  # a broken upload must not cost a rental
    offers = find_offers(args.vastai_bin, args.max_dph)
    label = f"svmini-gguf-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{secrets.token_hex(3)}"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    begin = time.time()
    deadline = begin + args.max_hours * 3600
    box_id = None
    with signals_as_exceptions():
        watchdog = start_watchdog(args.vastai_bin, label, deadline, args.out_dir / "watchdog.log")
        try:
            box_id = create_box(args.vastai_bin, offers, label, args.max_hours)
            print(f"rented instance {box_id} as {label}", flush=True)
            known_hosts = args.out_dir / "known_hosts"
            box = wait_for_box(
                args.vastai_bin, label, box_id, args.max_dph,
                lambda host, port: Box(host, port, args.ssh_key, known_hosts, deadline),
            )
            return build_on_box(box, args)
        finally:
            with signals_ignored():
                destroy_box(args.vastai_bin, label, box_id)  # raises if it cannot confirm, and the watchdog then goes on
                watchdog.terminate()
                watchdog.wait()
                hours = (time.time() - begin) / 3600
                print(f"rented for {hours:.2f} h, at most ${hours * args.max_dph:.2f} and the traffic", flush=True)


def plan(args: argparse.Namespace) -> str:
    """What a rental would do, in the commands that it would use."""
    client = "vastai"
    show = lambda command: shlex.join([client, *command, "--raw"])
    variants = "\n".join(
        f"   llama-quantize --imatrix imatrix.dat {'--tensor-type PATTERN=TYPE ... ' if VARIANTS[name][1] else ''}"
        f"model-f16.gguf {MODEL_NAME}-{name}.gguf {VARIANTS[name][0]}"
        for name in args.variants
    )
    return f"""\
DRY RUN: nothing is rented, no network is used, $0.00 is spent.

Limits: ${args.max_dph:.2f} per hour, {args.max_hours} h, at most ${args.max_dph * args.max_hours + TRAFFIC_COST:.2f} with the traffic.

1. Search, then keep the offers at ${args.max_dph:.2f} or less:
   {show(search_command())}
2. Start the local watchdog, then rent the cheapest offer. The container destroys itself after {args.max_hours} h:
   {show(create_command("OFFER_ID", "LABEL", args.max_hours))}
3. Upload {args.merged_dir or "MERGED_DIR"}, {args.calib or "CALIB"} and the script below to {REMOTE_DIR}, and run it there:
   convert_hf_to_gguf.py merged --outfile model-f16.gguf --outtype f16 --model-name {MODEL_NAME}{"" if args.keep_mtp else " --no-mtp"}
   llama-imatrix -m model-f16.gguf -f imatrix_calib.txt -o imatrix.dat --chunks {IMATRIX_CHUNKS} -c {IMATRIX_CTX} --parse-special
{variants}
   llama-bench -p 512 -n 128 -t {args.bench_threads} -ngl 0 and llama-server -c {SERVER_CTX}, for speed and peak memory
4. Download the files to {args.out_dir or "OUT_DIR"} and compare their SHA-256.
5. Always, in `finally`, until two listings in a row show no instance with the label:
   echo y | {show(["destroy", "instance", "INSTANCE_ID"])}
   {show(["show", "instances"])}

---- remote script ----
{remote_script(args.variants, args.bench_threads, args.keep_mtp)}"""


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the GGUF files on a rented Vast machine and destroy the machine.")
    parser.add_argument("--merged-dir", type=Path, help="merged checkpoint of scripts/merge_lora.py")
    parser.add_argument("--calib", type=Path, help="imatrix_calib.txt of scripts/build_imatrix_calib.py")
    parser.add_argument("--out-dir", type=Path, help="where the GGUF files and the report go")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--max-dph", type=float, default=MAX_DPH, help=f"dollars per hour, at most {MAX_DPH}")
    parser.add_argument("--max-hours", type=float, default=2.0, help="the machine is destroyed after this time")
    parser.add_argument("--bench-threads", type=int, default=BENCH_THREADS, help="CPU threads of the measurement")
    parser.add_argument("--keep-mtp", action="store_true", help="keep the draft layer, which is untrained and unused in plain decoding")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and the remote script, and rent nothing")
    parser.add_argument("--emit-remote-script", type=Path, metavar="FILE", help="write the build script alone, and rent nothing")
    parser.add_argument("--vastai-bin", default=os.environ.get("SVMINI_VASTAI_BIN", "vastai"))
    parser.add_argument("--ssh-key", default=os.environ.get("SVMINI_SSH_KEY"))
    parser.add_argument("--poll-seconds", type=float, default=15, help=argparse.SUPPRESS)
    for hidden, kind in (("--watchdog", str), ("--parent", int), ("--deadline", float)):
        parser.add_argument(hidden, type=kind, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.watchdog:
        watch(args.vastai_bin, args.watchdog, args.parent, args.deadline)
        return 0
    try:
        check_limits(args.max_dph, args.max_hours)
    except ValueError as error:
        parser.error(str(error))
    if args.emit_remote_script:
        args.emit_remote_script.write_text(remote_script(args.variants, args.bench_threads, args.keep_mtp), encoding="utf-8")
        print(f"wrote {args.emit_remote_script}")
        return 0
    if args.dry_run:
        print(plan(args))
        return 0
    if not (args.merged_dir and args.calib and args.out_dir):
        parser.error("--merged-dir, --calib and --out-dir are needed to rent")
    if not args.calib.is_file() or not shutil.which(args.vastai_bin):
        parser.error("the calibration text or the Vast client is missing")
    try:
        report = rent_and_build(args)
    except BoxStillAlive as error:
        print(f"DANGER: {error}", file=sys.stderr)
        return 3
    except (VastError, BuildFailed, OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        print(f"vast_gguf: failed: {error}", file=sys.stderr)
        return 1
    for item in report["variants"]:
        cpu = item["cpu"]
        print(
            f"{item['file']}: {item['bytes'] / 1e9:.2f} GB, {cpu['tg128_tokens_per_second']} tokens/s, "
            f"{cpu['peak_rss_gb']} GB of memory ({cpu['ram_check']})\n  sha256 {item['sha256']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
