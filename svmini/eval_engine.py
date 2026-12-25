"""Generate answers for the frozen benchmarks, grade them, and keep every raw answer.

Four rules hold for every benchmark here:

* A prompt is the training prompt (`v2_strict`) or a short one without the guide (`minimal_baseline`), rendered as text.
  The model's side of the text is only ever continued, never edited.
* An answer is cleaned of its formatting and nothing else. A wrong use of `first_of` is counted and graded as it stands.
* Every answer is written to a checkpoint before the next batch starts, so a lost machine loses one batch at most.
* A score is computed by `summarize` from the saved records alone. `scripts/recompute_scores.py` calls the same function.

On the strict ProofBench track all answers of attempt 1 exist before the checker starts for the first time. A retry may show
more signatures than the first prompt did, but only from the same text above the hole that the first prompt was cut from.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from functools import cached_property
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import textwrap
import threading
import time
from typing import Any, Protocol
import urllib.error
import urllib.request

from svmini.antt_checker import (
    AnttChecker, CheckResult, HoleTask, ProofBenchSession, ProofBenchTrack, ProtocolViolation, Status, unwrap_misused_first_of,
)
from svmini.benchmarks import hole_task, one_line, prompt_source
from svmini.constants import DEFAULT_MAX_LENGTH, LEAN_VERSION
from svmini.extractor import (
    ANSWER_RULES, BLOCK_RULES, MAX_FEEDBACK_CHARS, ExtractedContext, ExtractorOptions, Message, build_strict_messages,
    build_strict_repair_messages, extract_context, retrieve_error_lemmas,
)
from svmini.masking import ASSISTANT_HEADER, CONTROL_TOKENS, EMPTY_THINK, IM_END, IM_START
from svmini.proofbench import FreezeError, ProofBench, sha256

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_DIR = REPO_ROOT / "benchmarks"
PROTOCOL_DIR = REPO_ROOT / "protocol"
FROZEN_LIST = "FROZEN_BENCHMARKS.sha256"

PREDICTION_SCHEMA = "svmini.eval_prediction.v1"
BENCHMARK_FILES = {
    "proofbench_strict": "proofbench_strict/manifest.json",
    "dev_150": "dev_150.jsonl",
    "rattlebench_1000": "rattlebench_1000.jsonl",
    "rat_sdk": "rat_sdk_tasks.jsonl",
    "lean_50": "lean_50.jsonl",
}
FRONTIER_HARD = ("List-273", "List-278", "List-285", "List-288")  # every model of the ProofBench study missed these at first

THINKING_MODES = ("none", "think")
PROMPT_STYLES = ("v2_strict", "minimal_baseline")
THINK_OPEN = "<think>\n"
THINK_END = "</think>"
THINK_CLOSE = f"\n{THINK_END}\n\n"

ACCEPTED = Status.ACCEPTED.value
NEEDS_BUILD = "requires_rattle_build"  # generated and saved, but `antt` alone cannot grade it
UNVERIFIED = "unverified"  # a Lean answer that no toolchain has seen yet
UNSCORED = (NEEDS_BUILD, UNVERIFIED)
# Verdicts that may say more about the machine than about the answer.
CHECKER_FAULTS = tuple(status.value for status in (Status.BAD_CALL, Status.CRASHED, Status.TIMEOUT, Status.NO_SUMMARY))

CONTEXT_SIZES = (4096, 3072, 2048, 1024, 512)  # budgets for the extractor, the first one as in training
LEAN_ATTEMPTS = 4
LEAN_TEMPERATURE, LEAN_TOP_P = 0.7, 0.95

Json = dict[str, Any]


# ---- backends


class GeneratorBackend(Protocol):
    """Continues each prompt `n` times, in the order of the prompts.

    A text that ended at a string of `stop` keeps that string as its end. A text that ran out of tokens does not.
    Every text of a batch has a seed of its own, counted up from the backend's. Equal prompts are common: samples with empty
    thoughts all go on from the same one, and with one seed they would be copies of a single answer.
    """

    def generate_batch(
        self, prompts: list[str], *, n: int, max_tokens: int, temperature: float, top_p: float, stop: Sequence[str] | None
    ) -> list[list[str]]: ...


class VllmBackend:
    """vLLM in this process. The library is imported and the weights are loaded at the first call."""

    LORA_RANKS = (8, 16, 32, 64, 128, 256, 320, 512)  # the values that vLLM takes for `max_lora_rank`

    def __init__(
        self,
        model_id: str,
        revision: str | None = None,
        lora_path: Path | str | None = None,
        *,
        max_model_len: int = DEFAULT_MAX_LENGTH,
        gpu_memory_utilization: float = 0.85,
        dtype: str = "auto",  # the one that the checkpoint names, so that merged FP16 weights are not rounded to BF16
        seed: int = 0,
    ) -> None:
        self.model_id = model_id
        self.revision = revision or None
        self.lora_path = Path(lora_path).resolve(strict=True) if lora_path else None
        self.seed = seed
        self.options: Json = {
            "dtype": dtype, "max_model_len": max_model_len, "gpu_memory_utilization": gpu_memory_utilization,
            "enable_prefix_caching": True, "trust_remote_code": False,
        }
        if self.lora_path:
            rank = json.loads((self.lora_path / "adapter_config.json").read_text(encoding="utf-8"))["r"]
            self.options |= {
                "enable_lora": True, "max_loras": 1, "max_lora_rank": next(size for size in self.LORA_RANKS if size >= rank),
            }

    @cached_property
    def llm(self) -> Any:
        from vllm import LLM

        return LLM(
            model=self.model_id, revision=self.revision, tokenizer_revision=self.revision, **self.options, **self._text_only(LLM)
        )

    @staticmethod
    def _text_only(llm: type) -> Json:
        """The option of this vLLM that keeps the vision encoder out of memory: every prompt here is text.

        `LLM` passes most options on to `EngineArgs` and does not name them itself, so both are asked.
        """
        known = set(inspect.signature(llm.__init__).parameters)
        try:
            from vllm.engine.arg_utils import EngineArgs

            known |= set(inspect.signature(EngineArgs).parameters)
        except ImportError:
            pass
        return {"language_model_only": True} if "language_model_only" in known else {"limit_mm_per_prompt": {"image": 0, "video": 0}}

    @cached_property
    def _lora_request(self) -> Any:
        if self.lora_path is None:
            return None
        from vllm.lora.request import LoRARequest

        return LoRARequest("adapter", 1, str(self.lora_path))

    def count_tokens(self, text: str) -> int:
        return len(self.llm.get_tokenizer()(text, add_special_tokens=False)["input_ids"])

    def generate_batch(
        self, prompts: list[str], *, n: int, max_tokens: int, temperature: float, top_p: float, stop: Sequence[str] | None
    ) -> list[list[str]]:
        from vllm import SamplingParams

        params = [
            SamplingParams(
                n=n, max_tokens=max_tokens, temperature=temperature, top_p=top_p, stop=list(stop or ()) or None,
                include_stop_str_in_output=True, seed=self.seed + place * n,  # vLLM counts up from here for the `n` texts
            )
            for place in range(len(prompts))
        ]
        results = self.llm.generate(prompts, params, use_tqdm=False, lora_request=self._lora_request)
        return [[output.text for output in result.outputs] for result in results]


class OpenAICompatBackend:
    """`/v1/completions` of `llama-server`, or of any server that speaks the same protocol.

    The chat endpoint is not used: it would put the server's own template around the prompt, and it cannot continue a
    think block that was cut off. Each sample is a request of its own with its own seed, so `parallel` fills the slots.
    """

    def __init__(
        self, api_base: str, model: str = "default", *, seed: int = 0, parallel: int = 4, timeout: float = 1800.0, retries: int = 6
    ) -> None:
        self.root = api_base.rstrip("/").removesuffix("/v1")
        self.model = model
        self.seed = seed
        self.parallel = max(1, parallel)
        self.timeout = timeout
        self.retries = retries

    def _post(self, path: str, payload: Json) -> Json:
        request = urllib.request.Request(
            self.root + path, json.dumps(payload).encode(), {"Content-Type": "application/json"}, method="POST"
        )
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return json.load(response)
            except urllib.error.HTTPError as error:
                detail = error.read().decode("utf-8", errors="replace")[:500]
                if error.code not in (429, 500, 502, 503) or attempt == self.retries:  # 503: the model is still loading
                    raise RuntimeError(f"{path}: HTTP {error.code}: {detail}") from error
            except (urllib.error.URLError, ConnectionError):
                if attempt == self.retries:
                    raise
            time.sleep(min(30, 2**attempt))
        raise AssertionError("unreachable")

    def count_tokens(self, text: str) -> int:
        """`/tokenize` is `llama-server`'s own endpoint. For another server give the evaluator a tokenizer."""
        return len(self._post("/tokenize", {"content": text, "add_special": False, "parse_special": True})["tokens"])

    @staticmethod
    def _text(choice: Mapping, stop: Sequence[str]) -> str:
        text, named = choice["text"], choice.get("stop_reason")
        if choice.get("finish_reason") != "stop" or not stop or text.endswith(tuple(stop)):
            return text
        if "stop_reason" in choice:  # vLLM's server names the string, or gives null for the end of the turn
            return text + named if named in stop else text
        # `llama-server` does not say what ended the text. The first string is assumed, and only a statistic rests on it.
        return text + stop[0]

    def generate_batch(
        self, prompts: list[str], *, n: int, max_tokens: int, temperature: float, top_p: float, stop: Sequence[str] | None
    ) -> list[list[str]]:
        def one(job: tuple[int, str]) -> str:
            payload = {
                "model": self.model, "prompt": job[1], "max_tokens": max_tokens, "temperature": temperature, "top_p": top_p,
                "seed": self.seed + job[0], "stop": list(stop or ()), "stream": False,
            }
            return self._text(self._post("/v1/completions", payload)["choices"][0], stop or ())

        with ThreadPoolExecutor(self.parallel) as pool:
            texts = list(pool.map(one, enumerate(prompt for prompt in prompts for _ in range(n))))
        return [texts[i : i + n] for i in range(0, len(texts), n)]


# ---- prompts as text


def render_chat(messages: Sequence[Message]) -> str:
    """The Qwen3.5 template for text-only turns, up to the header of the answer. The think block is not opened here."""
    parts = []
    for message in messages:
        content = message["content"].strip()
        if any(token in content for token in CONTROL_TOKENS):
            raise ValueError("a message holds a control token")
        parts.append(f"{IM_START}{message['role']}\n{content}{IM_END}\n")
    return "".join(parts) + ASSISTANT_HEADER


@dataclass(frozen=True)
class Generation:
    thinking: str
    answer: str
    think_forced: bool  # the think block was closed for the model, because its budget ran out


def generate_with_budget(
    backend: GeneratorBackend,
    prompts: Sequence[str],
    *,
    thinking_mode: str = "none",
    think_budget: int = 256,
    answer_budget: int = 512,
    n: int = 1,
    temperature: float = 0.0,
    top_p: float = 1.0,
) -> list[list[Generation]]:
    """Answers to prompts that end in the header of the assistant's turn, `n` for each.

    `none` puts the empty think block of the no-think template there. `think` lets the model reason for at most
    `think_budget` tokens. Then the block is closed as in training, by the model or for it, and the answer gets
    `answer_budget` tokens of its own.
    """
    if thinking_mode not in THINKING_MODES:
        raise ValueError(f"thinking_mode must be one of {THINKING_MODES}, got {thinking_mode!r}")

    def ask(texts: list[str], count: int, max_tokens: int, stop: Sequence[str]) -> list[list[str]]:
        if not texts:
            return []
        found = backend.generate_batch(texts, n=count, max_tokens=max_tokens, temperature=temperature, top_p=top_p, stop=stop)
        if len(found) != len(texts) or any(len(row) != count for row in found):
            raise RuntimeError("the backend returned another number of texts than it was asked for")
        return found

    if thinking_mode == "none":
        rows = ask([prompt + EMPTY_THINK for prompt in prompts], n, answer_budget, (IM_END,))
        return [[Generation("", text.split(IM_END)[0], False) for text in row] for row in rows]

    opened = [prompt + THINK_OPEN for prompt in prompts]
    thoughts = [
        [(text.split(THINK_END)[0].split(IM_END)[0].rstrip(), THINK_END not in text) for text in row]
        for row in ask(opened, n, think_budget, (THINK_END, IM_END))
    ]
    closed = [prompt + thinking + THINK_CLOSE for prompt, row in zip(opened, thoughts) for thinking, _ in row]
    answers = iter(ask(closed, 1, answer_budget, (IM_END,)))
    return [[Generation(thinking, next(answers)[0].split(IM_END)[0], forced) for thinking, forced in row] for row in thoughts]


MINIMAL_SYSTEM = (
    "You are an AnTT theorem prover. Provide ONLY the AnTT term that replaces `?` in the goal below. Do NOT alter the "
    "statement, do NOT declare new names, and do NOT use axioms, holes or comments."
)
MINIMAL_RULES = {
    "proofbench": "Provide ONLY the term, on one line of at most 800 characters.",
    "block": "Provide ONLY the term.",
}
RULES = {"proofbench": ANSWER_RULES, "block": BLOCK_RULES}


def first_messages(context: ExtractedContext, rule: str, prompt_style: str) -> list[Message]:
    if prompt_style == "v2_strict":
        return build_strict_messages(context, RULES[rule])
    if prompt_style != "minimal_baseline":
        raise ValueError(f"prompt_style must be one of {PROMPT_STYLES}, got {prompt_style!r}")
    return [
        {"role": "system", "content": MINIMAL_SYSTEM},
        {"role": "user", "content": f"```antt\n{context.render()}```\n\n{MINIMAL_RULES[rule]}"},
    ]


def truncate_feedback(text: str, limit: int = MAX_FEEDBACK_CHARS) -> str:
    return text[:limit]


def feedback_of(status: str, output: str) -> str:
    """What a repair prompt may say of a refused answer: the start of the checker's output, or the bare verdict without one."""
    return truncate_feedback(output) if output.strip() else f"status: {status}"


_CONTROL_TOKEN = re.compile("|".join([*map(re.escape, CONTROL_TOKENS), r"<\|[A-Za-z0-9_]+\|>"]))  # also `<|image_pad|>` and its like


def without_control_tokens(text: str) -> str:
    """Text of a model or a checker as a prompt may hold it. Again and again, since what is left may close up to a new token."""
    while (shorter := _CONTROL_TOKEN.sub("", text)) != text:
        text = shorter
    return text


def repair_messages(
    first: list[Message], answer: str, feedback: str, rule: str, prompt_style: str, extra_lemmas: Sequence[str] = ()
) -> list[Message]:
    """The second prompt. Only here do control tokens leave an answer and its log: what is saved and graded keeps them.

    `extra_lemmas` are for `v2_strict` alone. The baseline's prompt stays what it was.
    """
    answer, feedback = without_control_tokens(answer), truncate_feedback(without_control_tokens(feedback))
    answer = answer if answer.strip() else "?"
    if prompt_style == "v2_strict":
        messages = build_strict_repair_messages(first, answer, feedback, [without_control_tokens(lemma) for lemma in extra_lemmas])
        # The rules of the retry are those of the first turn, also for a proof that may stand on several lines.
        messages[-1] = messages[-1] | {"content": messages[-1]["content"].replace(ANSWER_RULES, RULES[rule])}
        return messages
    log = f"The checker refused this term:\n\n```\n{feedback}\n```\n\nCorrect it. {MINIMAL_RULES[rule]}"
    return [*first, {"role": "assistant", "content": answer}, {"role": "user", "content": log}]


# ---- answers

_FENCE = re.compile(r"```(?:[\w+-]*[ \t]*\n)?(.*?)(```|\Z)", re.S)
_FIRST_OF_CALL = re.compile(r"(?<![^\s(){}⦃⦄.;,])first_of(?=\s*\()")


@dataclass(frozen=True)
class Candidate:
    term: str
    had_misused_first_of: bool = False


def has_misused_first_of(term: str) -> bool:
    """Whether a `first_of (…)` holds anything but tactic calls. Each call is looked at with the others out of the way."""

    def alone(index: int) -> str:
        places = iter(range(len(calls)))
        return _FIRST_OF_CALL.sub(lambda match: match.group() if next(places) == index else "search", term)

    calls = _FIRST_OF_CALL.findall(term)
    return any(unwrap_misused_first_of(text) != text for text in map(alone, range(len(calls))))


def answer_text(raw: str) -> tuple[str, bool]:
    """An answer without think block, end marks and Markdown, and whether it stood in a fence."""
    text = raw.split(IM_END)[0]
    if THINK_END in text:
        text = text.rsplit(THINK_END, 1)[1]
    elif "<think>" in text:  # never closed, so what follows is no answer
        text = text.split("<think>")[0]
    blocks = [(body, bool(mark)) for body, mark in _FENCE.findall(text) if body.strip()]
    if blocks:
        whole = [body for body, closed in blocks if closed]
        return (whole or [blocks[-1][0]])[-1], True
    text = re.sub(r"```(?:[\w+-]*[ \t]*(?=\n))?", "", text).strip()  # a lone mark, or a fence around nothing
    if len(text) > 2 and text[0] == text[-1] == "`" and "`" not in text[1:-1]:
        text = text[1:-1]
    return text, False


def extract_proof_candidate(raw: str, rule: str = "proofbench") -> Candidate:
    """The term in a raw answer: one line under the `proofbench` rule, lines as they stand under `block`.

    Formatting goes: think block, fences, blank lines, and an `= ` that repeats the one before the hole. Without a fence the
    answer ends at the first blank line. The term itself is never changed, and a wrong `first_of` is only reported.
    """
    if rule not in RULES:
        raise ValueError(f"unknown term rule {rule!r}")
    text, fenced = answer_text(raw)
    if not fenced:
        text = re.split(r"\n[ \t]*\n", text, maxsplit=1)[0]
    text = "\n".join(line.rstrip() for line in text.splitlines() if line.strip()).strip()
    text = re.sub(r"\A=\s+", "", text)
    term = one_line(text) if rule == "proofbench" else text
    return Candidate(term, has_misused_first_of(term))


def extract_lean_body(raw: str, theorem: str) -> str:
    """The tactic block in a raw answer. A repeated header of the theorem goes, since the frozen one is put back."""
    text = answer_text(raw)[0].strip("\r\n")
    header = re.search(rf"(?:\A|\n)[ \t]*(?:theorem|lemma)\s+{re.escape(theorem)}\b.*?:=\s*by[ \t]*(?:\n|\Z|(?=\S))", text, re.S)
    if header is not None:
        text = re.sub(r"\n[ \t]*end\s+[\w.]+\s*\Z", "", text[header.end() :])
    else:
        text = re.sub(r"\A\s*(?::=\s*)?by(?:[ \t]*\n|[ \t]+)", "", text)
    return textwrap.dedent(text).strip("\r\n")


# ---- configuration, frozen files, checkpoint


@dataclass(frozen=True)
class EvalConfig:
    model: str
    model_label: str
    revision: str = ""
    lora_sha256: str = ""
    backend: str = "vllm"
    prompt_style: str = "v2_strict"
    thinking_mode: str = "none"
    think_budget: int = 256
    answer_budget: int = 512
    lean_answer_budget: int = 2048
    n: int = 1
    repair_turns: int = 1
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int = 0
    max_model_len: int = DEFAULT_MAX_LENGTH
    dtype: str = ""  # as asked of vLLM; empty for a server, which has chosen its own
    chunk_size: int = 64
    workers: int = 8

    def __post_init__(self) -> None:
        if self.prompt_style not in PROMPT_STYLES or self.thinking_mode not in THINKING_MODES:
            raise ValueError(f"prompt_style must be one of {PROMPT_STYLES}, thinking_mode one of {THINKING_MODES}")
        if min(self.n, self.chunk_size, self.workers, self.answer_budget, self.lean_answer_budget, self.think_budget) < 1:
            raise ValueError("n, chunk_size, workers and the token budgets must be at least 1")
        if self.repair_turns not in (0, 1):
            raise ValueError("repair_turns must be 0 or 1")
        if self.n > 1 and self.temperature <= 0:
            raise ValueError("n > 1 needs a temperature above 0: greedy samples are all the same")
        if self.n > 1 and self.repair_turns:
            raise ValueError("a repair follows one answer: use repair_turns=0 with n > 1")

    def for_lean(self) -> EvalConfig:
        """Four samples whatever `n` is, so that the numbers stand next to those of the first version."""
        return replace(
            self, n=LEAN_ATTEMPTS, repair_turns=0, temperature=LEAN_TEMPERATURE, top_p=LEAN_TOP_P,
            answer_budget=self.lean_answer_budget,
        )

    def provenance(self, frozen: FrozenBenchmark) -> Json:
        """Everything that an answer depends on. It stands in every record."""
        hidden = {"chunk_size", "workers", "lean_answer_budget"}
        run = {key: value for key, value in asdict(self).items() if key not in hidden}
        if self.thinking_mode == "none":
            run["think_budget"] = 0
        return {"benchmark": frozen.name, "benchmark_sha256": frozen.sha256} | run


@dataclass(frozen=True)
class FrozenBenchmark:
    name: str
    sha256: str
    rows: tuple[Json, ...]  # in the order of the file

    def group(self, row: Mapping) -> str:
        if self.name == "lean_50":
            return row["input"]["difficulty"]
        return row["module"] if self.name in ("proofbench_strict", "rat_sdk") else row["group"]

    def scoring(self, row: Mapping) -> str:
        if self.name == "lean_50":
            return "lean"
        return "antt" if self.name == "proofbench_strict" or row["check"]["tool"] == "antt" else "rattle_build"


def read_jsonl(path: Path) -> list[Json]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def load_frozen(name: str, folder: Path = BENCHMARK_DIR) -> FrozenBenchmark:
    """The tasks of a benchmark, if its file is the one that the list of frozen files names."""
    if name not in BENCHMARK_FILES:
        raise ValueError(f"unknown benchmark {name!r}: choose from {', '.join(BENCHMARK_FILES)}")
    listed = dict(reversed(line.split("  ", 1)) for line in (folder / FROZEN_LIST).read_text(encoding="utf-8").splitlines() if line)
    file = BENCHMARK_FILES[name]
    expected = listed.get(f"benchmarks/{file}")
    if expected is None:
        raise FreezeError(f"{file} is not frozen: {FROZEN_LIST} does not list it")
    if sha256((folder / file).read_bytes()) != expected:
        raise FreezeError(f"{file} is not the frozen file")
    if name == "proofbench_strict":
        rows = json.loads((folder / file).read_text(encoding="utf-8"))["tasks"]
    else:
        rows = [row for row in read_jsonl(folder / file) if row.get("scored", True)]
    return FrozenBenchmark(name, expected, tuple(rows))


class CheckpointMismatch(ValueError):
    """The checkpoint belongs to another run."""


class Checkpoint:
    """An append-only JSONL log: a header with the run's provenance, then one line for each task and stage."""

    def __init__(self, path: Path, run: Json, resume: bool) -> None:
        self.path = path
        self.stages: dict[str, dict[str, Json]] = defaultdict(dict)
        self._lock = threading.Lock()
        known = path.is_file() and path.stat().st_size > 0
        if known and not resume:
            raise FileExistsError(f"{path} exists: resume it, or choose another folder")
        path.parent.mkdir(parents=True, exist_ok=True)
        if known:
            self._load(run)
        self._handle = open(path, "a", encoding="utf-8")
        if path.stat().st_size == 0:
            self._write({"stage": "header", "schema": PREDICTION_SCHEMA, "run": run})

    def _load(self, run: Json) -> None:
        data = self.path.read_bytes()
        whole = data[: data.rfind(b"\n") + 1]
        if whole != data:  # the machine died within a line
            with open(self.path, "r+b") as handle:
                handle.truncate(len(whole))
        rows = [json.loads(line) for line in whole.decode("utf-8").split("\n") if line]
        if rows and rows[0].get("run") != run:
            old = rows[0].get("run") or {}
            changed = sorted(key for key in old.keys() | run.keys() if old.get(key) != run.get(key))
            raise CheckpointMismatch(f"{self.path.name} belongs to another run: {', '.join(changed)} differ")
        for row in rows[1:]:
            self.stages[row["stage"]][row["id"]] = row

    def _write(self, row: Json) -> None:
        self._handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        self._handle.flush()
        os.fsync(self._handle.fileno())

    def append(self, stage: str, task_id: str, **fields: Any) -> None:
        with self._lock:
            row = {"stage": stage, "id": task_id} | fields
            self._write(row)
            self.stages[stage][task_id] = row

    def close(self) -> None:
        self._handle.close()

    def __enter__(self) -> Checkpoint:
        return self

    def __exit__(self, *error: object) -> None:
        self.close()


def write_atomically(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


# ---- running a stage


class Run:
    """One benchmark, one model, one folder: what the three evaluators share."""

    def __init__(
        self,
        frozen: FrozenBenchmark,
        backend: GeneratorBackend,
        config: EvalConfig,
        out_dir: Path | str,
        count_tokens: Callable[[str], int],
        resume: bool,
    ) -> None:
        self.frozen, self.backend, self.config = frozen, backend, config
        self.count_tokens = count_tokens
        self.out_dir = Path(out_dir)
        self.provenance = config.provenance(frozen)
        self.log = Checkpoint(checkpoint_path(self.out_dir, frozen.name), self.provenance, resume)

    def fitted(self, *builds: Callable[[int], list[Message]]) -> str:
        """The prompt with the largest context that leaves room for the answer. Of one size the first of `builds` that fits."""
        room = self.config.max_model_len - self.config.answer_budget
        room -= self.config.think_budget + 16 if self.config.thinking_mode == "think" else 16
        for size in CONTEXT_SIZES:
            for build in builds:
                prompt = render_chat(build(size))
                if self.count_tokens(prompt) <= room:
                    return prompt
        raise ValueError(f"a prompt does not fit into {self.config.max_model_len} tokens even with the smallest context")

    def first_messages(self, source: str, hole: str | None, rule: str, size: int) -> list[Message]:
        return first_messages(extract_context(source, hole, ExtractorOptions(max_tokens=size)), rule, self.config.prompt_style)

    def repair_prompt(self, source: str, hole: str | None, rule: str, term: str, feedback: str) -> str:
        """The second prompt, with the lemmas of `source` that the checker's words point at and its first turn does not show.

        `source` is what the first prompt was cut from. Where room is short the lemmas go before any of the context does.
        """
        style = self.config.prompt_style

        def plain(size: int) -> list[Message]:
            return repair_messages(self.first_messages(source, hole, rule, size), term, feedback, rule, style)

        def helped(size: int) -> list[Message]:
            first = self.first_messages(source, hole, rule, size)
            error = truncate_feedback(without_control_tokens(feedback))
            lemmas = retrieve_error_lemmas(source, hole, first[-1]["content"], error)
            return repair_messages(first, term, feedback, rule, style, lemmas)

        return self.fitted(helped, plain) if style == "v2_strict" else self.fitted(plain)

    def generate(
        self, stage: str, rows: Iterable[Json], prompt_of: Callable[[Json], str], done: Callable[[Json], None] = lambda row: None
    ) -> None:
        """Answer the rows that the checkpoint does not hold yet. `done` is called for each one once it is saved."""
        config = self.config
        missing = [row for row in rows if row["id"] not in self.log.stages[stage]]
        for start in range(0, len(missing), config.chunk_size):
            chunk = missing[start : start + config.chunk_size]
            began = time.monotonic()
            answers = generate_with_budget(
                self.backend, [prompt_of(row) for row in chunk], thinking_mode=config.thinking_mode,
                think_budget=config.think_budget, answer_budget=config.answer_budget, n=config.n,
                temperature=config.temperature, top_p=config.top_p,
            )
            share = round((time.monotonic() - began) / len(chunk), 3)
            for row, generations in zip(chunk, answers):
                self.log.append(stage, row["id"], samples=[asdict(generation) for generation in generations], elapsed_s=share)
            for row in chunk:
                done(row)

    def candidates(self, stage: str, row: Mapping) -> list[Candidate]:
        return [candidate_of(self.frozen, row, sample["answer"]) for sample in self.log.stages[stage][row["id"]]["samples"]]

    def finish(self, verdicts: Mapping[str, Mapping[str, Sequence[tuple[str, str]]]], **protocol: Any) -> Json:
        """Write the records and their summary. `verdicts` holds stage -> task -> (status, feedback) for each sample."""
        records = [self._record(row, verdicts) for row in self.frozen.rows]
        return write_results(self.out_dir, self.frozen, self.provenance, records, protocol)

    def _record(self, row: Json, verdicts: Mapping[str, Mapping[str, Sequence[tuple[str, str]]]]) -> Json:
        def samples(stage: str) -> list[Json]:
            if row["id"] not in verdicts[stage]:
                return []
            return [
                {
                    "raw": sample["answer"], "thinking": sample["thinking"], "think_forced": sample["think_forced"],
                    "term": candidate.term, "had_misused_first_of": candidate.had_misused_first_of,
                    "status": status, "feedback": feedback,
                }
                for sample, candidate, (status, feedback) in zip(
                    self.log.stages[stage][row["id"]]["samples"], self.candidates(stage, row), verdicts[stage][row["id"]], strict=True
                )
            ]

        first, second = samples("attempt1"), samples("attempt2")
        record = {"schema": PREDICTION_SCHEMA, "id": row["id"], "group": self.frozen.group(row)} | self.provenance
        for name, attempt in (("attempt1", first[0]), ("attempt2", second[0] if second else dict.fromkeys(first[0]))):
            record |= {f"{name}_{key}": value for key, value in attempt.items()}
        if len(first) > 1:
            record["samples"] = first
        record["had_misused_first_of"] = any(sample["had_misused_first_of"] for sample in first + second)
        record["passed_attempt1"], record["passed_final"] = outcome(record)
        spent = [self.log.stages[stage][row["id"]]["elapsed_s"] for stage in ("attempt1", "attempt2") if row["id"] in verdicts[stage]]
        return record | {"elapsed_s": round(sum(spent), 3)}  # seconds of generation, shared equally within a batch


def checkpoint_path(out_dir: Path, name: str) -> Path:
    return out_dir / f"{name}_checkpoint.jsonl"


def predictions_path(out_dir: Path, name: str) -> Path:
    return out_dir / f"{name}_predictions.jsonl"


def summary_path(out_dir: Path, name: str) -> Path:
    return out_dir / f"{name}_summary.json"


def candidate_of(frozen: FrozenBenchmark, row: Mapping, raw: str) -> Candidate:
    """What is graded of a raw answer to a task."""
    if frozen.name == "lean_50":
        return Candidate(extract_lean_body(raw, row["input"]["theorem_name"]))
    return extract_proof_candidate(raw, row.get("term_rule", "proofbench"))


def write_results(out_dir: Path, frozen: FrozenBenchmark, run: Json, records: list[Json], protocol: Json) -> Json:
    summary = {"schema": PREDICTION_SCHEMA, "run": run, "scores": summarize(frozen.name, records), "protocol": protocol}
    text = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
    write_atomically(predictions_path(out_dir, frozen.name), text)
    write_atomically(summary_path(out_dir, frozen.name), json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return summary


# ---- scores, from records alone

TASK_KEYS = ("schema", "id", "group", "samples", "had_misused_first_of", "passed_attempt1", "passed_final", "elapsed_s")


def run_of(record: Mapping) -> Json:
    """The part of a record that is the same for all tasks of a run: its provenance."""
    return {key: value for key, value in record.items() if key not in TASK_KEYS and not key.startswith(("attempt1_", "attempt2_"))}


def samples_of(record: Mapping) -> list[Mapping]:
    """All answers of attempt 1."""
    return record.get("samples") or [{key.removeprefix("attempt1_"): record[key] for key in record if key.startswith("attempt1_")}]


def outcome(record: Mapping) -> tuple[bool | None, bool | None]:
    """Whether the first answer passed, and whether any did. None if nothing here could grade the task."""
    statuses = [sample["status"] for sample in samples_of(record)]
    if any(status in UNSCORED for status in statuses):
        return None, None
    return statuses[0] == ACCEPTED, ACCEPTED in (*statuses, record["attempt2_status"])


def rate(passed: Iterable[bool]) -> Json:
    passed = list(passed)
    return {"passed": sum(passed), "total": len(passed), "pct": round(100 * sum(passed) / len(passed), 1) if passed else None}


def _pair(outcomes: Iterable[tuple[bool | None, bool | None]]) -> Json:
    outcomes = list(outcomes)
    scored = [(first, final) for first, final in outcomes if final is not None]
    return {
        "attempt1": rate(first for first, _ in scored), "final": rate(final for _, final in scored),
        "unscored": len(outcomes) - len(scored),
    }


def summarize(name: str, records: Sequence[Mapping]) -> Json:
    """Every number of a benchmark. `attempt1` is the first answer, `final` what `final_means` says."""
    outcomes = {record["id"]: outcome(record) for record in records}
    answers = [sample for record in records for sample in samples_of(record)]
    second = [record for record in records if record["attempt2_status"] is not None]
    n, repairs = (records[0]["n"], records[0]["repair_turns"]) if records else (1, 0)
    scores: Json = _pair(outcomes.values())
    scores["final_means"] = f"pass@{n}" if n > 1 else "1+1" if repairs else "attempt 1"
    if n > 1:
        scores["sample_accept_rate"] = rate(sample["status"] == ACCEPTED for sample in answers if sample["status"] not in UNSCORED)
    groups = dict.fromkeys(record["group"] for record in records)
    scores["by_group"] = {group: _pair(outcomes[r["id"]] for r in records if r["group"] == group) for group in groups}
    if name == "proofbench_strict":
        hard = {key: outcomes[key] for key in FRONTIER_HARD if key in outcomes}
        scores["frontier_hard"] = _pair(hard.values()) | {
            "tasks": {key: {"attempt1": first, "final": final} for key, (first, final) in hard.items()}
        }
    if name == "rat_sdk":
        scores["curve"] = scores["by_group"].get("curve")
    scores["repairs"] = rate(record["attempt2_status"] == ACCEPTED for record in second)
    flags = [sample["had_misused_first_of"] for sample in answers] + [record["attempt2_had_misused_first_of"] for record in second]
    scores["misused_first_of"] = rate(flags)
    scores["think_forced"] = rate(
        [sample["think_forced"] for sample in answers] + [record["attempt2_think_forced"] for record in second]
    )
    scores["statuses"] = {
        "attempt1": dict(sorted(Counter(sample["status"] for sample in answers).items())),
        "attempt2": dict(sorted(Counter(record["attempt2_status"] for record in second).items())),
    }
    return scores


# ---- ProofBench, track 1


class StrictProofBenchGrader(ProofBenchSession):
    """The strict track with a count of the checker's starts, and with several checks at a time."""

    def __init__(self, bench: ProofBench, checker: AnttChecker, workers: int = 1) -> None:
        super().__init__(ProofBenchTrack.STRICT_1PLUS1, bench, checker)
        self.workers = workers
        self.checker_runs = {"before_attempt_1": 0, "attempt_1": 0, "attempt_2": 0}
        self._lock = threading.Lock()

    def _guard(self) -> None:
        with self._lock:
            stage = f"attempt_{len(self.attempts) + 1}" if self._may_run else "before_attempt_1"
            if self._may_run or not self.attempts:
                self.checker_runs[stage] += 1
        super()._guard()

    def _grade(self, task_ids: Iterable[str]) -> dict[str, CheckResult]:
        def grade(key: str) -> tuple[str, CheckResult]:
            return key, self.checker.grade_term(HoleTask.from_proofbench(self.bench.tasks[key]), self.answers.get(key))

        def run() -> dict[str, CheckResult]:
            with ThreadPoolExecutor(self.workers) as pool:
                return dict(pool.map(grade, task_ids))

        return self._allowed(run)


def evaluate_proofbench_strict(
    frozen: FrozenBenchmark,
    bench: ProofBench,
    checker: AnttChecker,
    backend: GeneratorBackend,
    config: EvalConfig,
    out_dir: Path | str,
    *,
    count_tokens: Callable[[str], int],
    resume: bool = False,
) -> Json:
    """Track 1: all first answers from the four masked views, then the checker, then one retry for what it refused."""
    if config.n != 1:
        raise ValueError("the strict track takes one answer per attempt: use n=1")
    if [row["id"] for row in frozen.rows] != list(bench.tasks):
        raise FreezeError("the rebuilt ProofBench has other tasks than the frozen manifest")
    grader = StrictProofBenchGrader(bench, checker, config.workers)
    run = Run(frozen, backend, config, out_dir, count_tokens, resume)

    def messages(row: Json, size: int) -> list[Message]:
        return run.first_messages(grader.view(row["view"]), f"HOLE_{row['id']}", "proofbench", size)

    with run.log as log:
        if log.stages["attempt2"] and len(log.stages["attempt1"]) != len(bench.tasks):
            raise ProtocolViolation("the checkpoint holds second answers, but not all of the first ones")
        run.generate("attempt1", frozen.rows, lambda row: run.fitted(lambda size: messages(row, size)))
        terms = {row["id"]: run.candidates("attempt1", row)[0].term for row in frozen.rows}
        first = grader.submit(terms)  # the checker cannot start before this line
        verdicts = {"attempt1": {key: [_verdict(result)] for key, result in first.items()}, "attempt2": {}}

        failed = grader.feedback()
        if config.repair_turns:
            def retry(row: Json) -> str:
                feedback = feedback_of(first[row["id"]].status.value, failed[row["id"]])
                view, hole = grader.view(row["view"]), f"HOLE_{row['id']}"  # masked, as for attempt 1
                return run.repair_prompt(view, hole, "proofbench", terms[row["id"]], feedback)

            rows = [row for row in frozen.rows if row["id"] in failed]
            run.generate("attempt2", rows, retry)
            patch = {row["id"]: run.candidates("attempt2", row)[0].term for row in rows}
            second = grader.submit_repairs(patch)
            verdicts["attempt2"] = {key: [_verdict(second[key])] for key in patch}
        return run.finish(verdicts, track=grader.track.value, checker_runs=grader.checker_runs, prompt_views=sorted(bench.views))


def _verdict(result: CheckResult) -> tuple[str, str]:
    return result.status.value, "" if result.accepted else feedback_of(result.status.value, result.output)


# ---- benchmarks of single holes


def evaluate_hole_benchmark(
    frozen: FrozenBenchmark,
    checkout: Path | str,
    checker: AnttChecker,
    backend: GeneratorBackend,
    config: EvalConfig,
    out_dir: Path | str,
    *,
    count_tokens: Callable[[str], int],
    resume: bool = False,
) -> Json:
    """dev_150, RattleBench-1000 or rat-sdk. `checkout` is the pinned repository that the tasks were cut from.

    The checker works on finished answers while the model writes the next ones. Tasks that only a Rattle build can judge are
    answered once and saved as `requires_rattle_build`; no score counts them.
    """
    run = Run(frozen, backend, config, out_dir, count_tokens, resume)
    log = run.log

    def grade(stage: str, row: Json) -> None:
        task, seen = hole_task(row, checkout), {}
        for candidate in run.candidates(stage, row):
            if candidate.term not in seen:
                seen[candidate.term] = _verdict(checker.grade_term(task, candidate.term))
        log.append(f"{stage}_verdicts", row["id"], verdicts=[seen[c.term] for c in run.candidates(stage, row)])

    def messages(row: Json, size: int) -> list[Message]:
        return run.first_messages(prompt_source(row, checkout), None, row["term_rule"], size)

    def answer(stage: str, rows: Sequence[Json], prompt_of: Callable[[Json], str]) -> None:
        verdicts = log.stages[f"{stage}_verdicts"]
        jobs: list[Future] = []
        pool = ThreadPoolExecutor(config.workers)

        def check(row: Json) -> None:
            if frozen.scoring(row) == "antt" and row["id"] not in verdicts:
                jobs.append(pool.submit(grade, stage, row))
            for job in jobs:
                if job.done():
                    job.result()  # a checker that cannot run must stop the evaluation, not finish it with zeros

        try:
            for row in rows:
                if row["id"] in log.stages[stage]:
                    check(row)
            run.generate(stage, rows, prompt_of, check)
            for job in jobs:
                job.result()
        finally:
            pool.shutdown(cancel_futures=True)

    def verdicts_of(stage: str) -> dict[str, list[tuple[str, str]]]:
        found = {key: [tuple(verdict) for verdict in row["verdicts"]] for key, row in log.stages[f"{stage}_verdicts"].items()}
        return {
            row["id"]: found[row["id"]] if frozen.scoring(row) == "antt" else [(NEEDS_BUILD, "")] * config.n
            for row in frozen.rows if row["id"] in log.stages[stage]
        }

    with log:
        answer("attempt1", frozen.rows, lambda row: run.fitted(lambda size: messages(row, size)))
        first = verdicts_of("attempt1")
        if config.repair_turns:
            def retry(row: Json) -> str:
                term, (_, feedback) = run.candidates("attempt1", row)[0].term, first[row["id"]][0]
                return run.repair_prompt(prompt_source(row, checkout), None, row["term_rule"], term, feedback)

            answer("attempt2", [row for row in frozen.rows if first[row["id"]][0][0] not in (ACCEPTED, NEEDS_BUILD)], retry)
        return run.finish({"attempt1": first, "attempt2": verdicts_of("attempt2")})


# ---- Lean 50

LEAN_SYSTEM = (
    "You are a Lean 4.36.0 theorem prover for SVMini.Impl. Provide ONLY the Lean 4.36.0 tactic proof body for the exact "
    "frozen theorem declaration below (which already ends with `:= by`). Do NOT alter the theorem statement, do NOT declare "
    "new theorems/defs/axioms/options, do NOT use sorry, admit, axiom, native_decide, bv_decide, set_option, or tabs, and "
    "ensure the proof compiles cleanly with `-DwarningAsError=true` using only propext, Classical.choice, and Quot.sound."
)
LEAN_FILES = ("Types", "Math", "Settlement", "Lifecycle")
_LEAN_DEFINITION = re.compile(r"^(?:def|structure|inductive|abbrev)\s+([A-Za-z_][A-Za-z0-9_']*)\b")
_LEAN_NEXT = re.compile(r"end |namespace |/-|section ")
LEAN_CONTEXT_CHARS = 4800  # as in training
_LEAN_NAME = re.compile(r"\b[A-Za-z_][A-Za-z0-9_']*\b")


class LeanContext:
    """The definitions of the frozen library that a statement needs, as the training prompts show them."""

    def __init__(self, protocol_dir: Path = PROTOCOL_DIR) -> None:
        self.blocks: dict[str, str] = {}  # in the order of the files
        for name in LEAN_FILES:
            lines = (protocol_dir / "Impl" / f"{name}.lean").read_text(encoding="utf-8").splitlines()
            for start, line in enumerate(lines):
                found = _LEAN_DEFINITION.match(line)
                if found is None:
                    continue
                end = start + 1
                while end < len(lines) and not (_LEAN_DEFINITION.match(lines[end]) or _LEAN_NEXT.match(lines[end])):
                    end += 1
                first = start - 1 if start and lines[start - 1].lstrip().startswith("/--") else start
                self.blocks.setdefault(found[1], "\n".join(lines[first:end]).rstrip())

    def _used(self, text: str) -> set[str]:
        return {name for name in _LEAN_NAME.findall(text) if name in self.blocks}

    def of(self, declaration: str, max_chars: int = LEAN_CONTEXT_CHARS) -> str:
        chosen = self._used(declaration)
        for name in list(chosen):
            chosen |= self._used(self.blocks[name])
        for name in list(chosen):  # one step further for short definitions, such as constants
            chosen |= {other for other in self._used(self.blocks[name]) if len(self.blocks[other]) <= 220}
        parts, used = [], 0
        for name, block in self.blocks.items():
            if name in chosen and (not parts or used + len(block) + 2 <= max_chars):
                parts.append(block)
                used += len(block) + 2
        return "\n\n".join(parts)


def lean_messages(task: Mapping, context: LeanContext, max_chars: int = LEAN_CONTEXT_CHARS) -> list[Message]:
    given = task["input"]
    user = (
        f"Goal summary: {given['goal_summary']}\nImports: {', '.join(given['imports'])}\n"
        f"Open namespaces: {', '.join(given['open_namespaces'])}\n\nRelevant public SVMini.Impl definitions:\n"
        f"```lean4\n{context.of(given['frozen_declaration'], max_chars)}\n```\n\n"
        f"Frozen theorem declaration (provide ONLY the tactic proof body after `:= by`):\n"
        f"```lean4\n{given['frozen_declaration']}\n```"
    )
    return [{"role": "system", "content": LEAN_SYSTEM}, {"role": "user", "content": user}]


_LEAN_FORBIDDEN = re.compile(
    r"\b(?:sorry|sorryAx|admit|axioms?|native_decide|bv_decide|run_\w+|\w*_elab|elab\w*|dbg_trace|unsafe|extern|implemented_by"
    r"|initialize|macro|macro_rules|syntax|declare_syntax_cat|set_option|opaque|partial|noncomputable|attribute|notation"
    r"|infix|infixl|infixr|prefix|postfix|mutual|export|local|scoped|import|namespace|end|section|variable|universe"
    r"|theorem|lemma|def|abbrev|structure|inductive|class|instance|example|constant|private|protected)\b"
    r"|#[a-zA-Z]|@\[|\bopen\b(?![^\n]*\bin\b)|[\t\x00]"
)
_LEAN_COMMENT = re.compile(r"/-(?:(?!/-|-/).)*-/", re.S)


def lean_body(raw_body: str) -> str | None:
    """A tactic block without comments, indented for its place, or None if it could be more than a proof.

    What is checked here is also what is compiled, so a comment that this function reads otherwise than Lean hides nothing.
    """
    text = raw_body
    while (shorter := _LEAN_COMMENT.sub(" ", text)) != text:
        text = shorter
    text = textwrap.dedent(re.sub(r"--[^\n]*", "", text)).strip("\r\n")
    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    if not lines or len(text) > 16384 or "/-" in text or "-/" in text or _LEAN_FORBIDDEN.search(text):
        return None
    margin = len(lines[0]) - len(lines[0].lstrip())
    if any(len(line) - len(line.lstrip()) < margin for line in lines):
        return None
    return "\n".join("  " + line for line in lines)


class LeanVerifier:
    """Checks answers with `lake env lean` against a private build of the frozen library. The repository is only read."""

    def __init__(self, lake: Path | str, protocol_dir: Path = PROTOCOL_DIR, timeout: float = 60.0) -> None:
        self.lake = Path(lake).resolve(strict=True)
        self.protocol_dir = protocol_dir
        self.timeout = timeout
        self._lock = threading.Lock()
        self._folder: tempfile.TemporaryDirectory | None = None

    def _lake(self, folder: Path, *arguments: str, timeout: float) -> subprocess.CompletedProcess[str]:
        environment = os.environ | {"PATH": f"{self.lake.parent}{os.pathsep}{os.environ.get('PATH', '')}"}
        return subprocess.run(
            [str(self.lake), *arguments], cwd=folder, env=environment, stdin=subprocess.DEVNULL, capture_output=True, text=True,
            timeout=timeout,
        )

    def _library(self) -> Path:
        with self._lock:
            if self._folder is None:
                holder = tempfile.TemporaryDirectory(prefix="svmini-lean-")
                folder = Path(holder.name) / "protocol"
                shutil.copytree(self.protocol_dir, folder)
                version = self._lake(folder, "env", "lean", "--version", timeout=60)
                if f"version {LEAN_VERSION}" not in version.stdout:
                    raise RuntimeError(f"Lean {LEAN_VERSION} is needed, found: {(version.stdout + version.stderr).strip()[:200]}")
                built = self._lake(folder, "build", timeout=900)
                if built.returncode:
                    raise RuntimeError(f"the frozen Lean library does not build: {(built.stdout + built.stderr)[-500:]}")
                self._folder = holder
        return Path(self._folder.name) / "protocol"

    def verify(self, task: Mapping, answer: str) -> tuple[str, str]:
        """Status and message. The theorem is always the frozen one, whatever the answer says."""
        body = lean_body(answer)
        if body is None:
            return Status.INVALID_TERM.value, "refused before Lean: not a plain tactic block"
        library, name = self._library(), task["input"]["theorem_name"]
        source = (
            f"import Impl\n\nnamespace SVMini.Bench\nopen SVMini.Impl\n\n{task['input']['frozen_declaration'].strip()}\n{body}\n\n"
            f"#print axioms SVMini.Bench.{name}\nend SVMini.Bench\n"
        )
        with tempfile.TemporaryDirectory(prefix="svmini-lean-") as folder:
            file = Path(folder) / "Candidate.lean"
            file.write_text(source, encoding="utf-8")
            try:
                done = self._lake(library, "env", "lean", "-DwarningAsError=true", "--json", str(file), timeout=self.timeout)
            except subprocess.TimeoutExpired:
                return Status.TIMEOUT.value, ""
        return self._read(done, f"SVMini.Bench.{name}", set(task["expected"]["allowed_axioms"]))

    @staticmethod
    def _read(done: subprocess.CompletedProcess[str], name: str, allowed: set[str]) -> tuple[str, str]:
        try:
            messages = [json.loads(line) for line in done.stdout.splitlines() if line.strip()]
        except json.JSONDecodeError:
            return Status.NO_SUMMARY.value, truncate_feedback(done.stdout)
        errors = [str(message.get("data")) for message in messages if message.get("severity") != "information"]
        if done.returncode or errors or done.stderr.strip():
            return Status.REFUSED.value, truncate_feedback("\n".join(errors) or done.stderr or f"exit code {done.returncode}")
        reports = [str(message.get("data")) for message in messages]
        if reports == [f"'{name}' does not depend on any axioms"]:
            return ACCEPTED, ""
        found = re.fullmatch(rf"'{re.escape(name)}' depends on axioms: \[([^\]]+)\]", reports[0]) if len(reports) == 1 else None
        if found is None:
            return Status.NO_SUMMARY.value, truncate_feedback("\n".join(reports))
        extra = {axiom.strip() for axiom in found[1].split(",")} - allowed
        return (Status.WITH_AXIOMS.value, ", ".join(sorted(extra))) if extra else (ACCEPTED, "")


def _verify_lean(verifier: LeanVerifier, row: Mapping, terms: Sequence[str]) -> list[tuple[str, str]]:
    seen = {term: verifier.verify(row, term) for term in dict.fromkeys(terms)}
    return [seen[term] for term in terms]


def evaluate_lean_50(
    frozen: FrozenBenchmark,
    backend: GeneratorBackend,
    config: EvalConfig,
    out_dir: Path | str,
    *,
    count_tokens: Callable[[str], int],
    verifier: LeanVerifier | None = None,
    protocol_dir: Path = PROTOCOL_DIR,
    resume: bool = False,
) -> Json:
    """Four samples for each theorem: pass@1 is the first one, pass@4 any. Without a verifier they are saved `unverified`."""
    config = config.for_lean()
    context = LeanContext(protocol_dir)
    run = Run(frozen, backend, config, out_dir, count_tokens, resume)

    def messages(row: Json, size: int) -> list[Message]:
        return lean_messages(row, context, max_chars=LEAN_CONTEXT_CHARS * size // CONTEXT_SIZES[0])

    with run.log as log:
        run.generate("attempt1", frozen.rows, lambda row: run.fitted(lambda size: messages(row, size)))
        known = log.stages["attempt1_verdicts"]
        if verifier is not None:
            missing = [row for row in frozen.rows if row["id"] not in known]

            def verify(row: Json) -> None:
                terms = [candidate.term for candidate in run.candidates("attempt1", row)]
                log.append("attempt1_verdicts", row["id"], verdicts=_verify_lean(verifier, row, terms))

            with ThreadPoolExecutor(min(config.workers, os.cpu_count() or 1)) as pool:
                list(pool.map(verify, missing))
        verdicts = {
            row["id"]: [tuple(verdict) for verdict in known[row["id"]]["verdicts"]] if row["id"] in known
            else [(UNVERIFIED, "")] * LEAN_ATTEMPTS
            for row in frozen.rows
        }
        return run.finish({"attempt1": verdicts, "attempt2": {}})


def verify_saved_lean(out_dir: Path, frozen: FrozenBenchmark, verifier: LeanVerifier, workers: int = 2) -> int:
    """Grade the `unverified` answers of an earlier run in place, for a machine that has Lean but not the model."""
    rows = {row["id"]: row for row in frozen.rows}
    records = read_jsonl(predictions_path(out_dir, frozen.name))
    waiting = [record for record in records if any(sample["status"] == UNVERIFIED for sample in samples_of(record))]
    if not waiting:
        return 0
    summary = summary_path(out_dir, frozen.name)
    run = json.loads(summary.read_text(encoding="utf-8"))["run"] if summary.is_file() else run_of(records[0])
    saved = checkpoint_path(out_dir, frozen.name)
    log = Checkpoint(saved, run, resume=True) if saved.is_file() else None

    def verify(record: Json) -> None:
        verdicts = _verify_lean(verifier, rows[record["id"]], [sample["term"] for sample in record["samples"]])
        for sample, (status, feedback) in zip(record["samples"], verdicts, strict=True):
            sample |= {"status": status, "feedback": feedback}
        record |= {"attempt1_status": verdicts[0][0], "attempt1_feedback": verdicts[0][1]}
        record["passed_attempt1"], record["passed_final"] = outcome(record)
        if log is not None:
            log.append("attempt1_verdicts", record["id"], verdicts=verdicts)

    with log or nullcontext(), ThreadPoolExecutor(max(1, workers)) as pool:
        list(pool.map(verify, waiting))
    write_results(out_dir, frozen, run, records, {})
    return len(waiting)


def accepted_answers(records: Iterable[Mapping]) -> Iterator[tuple[str, str]]:
    """(task, term) for every answer that is recorded as accepted, for a second look by the checker."""
    for record in records:
        terms = [sample["term"] for sample in samples_of(record) if sample["status"] == ACCEPTED]
        if record["attempt2_status"] == ACCEPTED:
            terms.append(record["attempt2_term"])
        for term in dict.fromkeys(terms):
            yield record["id"], term
