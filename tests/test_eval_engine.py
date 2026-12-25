"""The evaluator keeps the rules of the strict track, loses no answer, and its scores can be computed again from raw text.

No model runs here. `Scripted` answers as a test tells it to, and a small shell script stands in for the checker and logs
every start. With the pinned checkouts and the real `antt`, the last class repeats the main points on the real thing.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable
import contextlib
import dataclasses
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import textwrap
import threading
import types
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))  # for `python3 -m unittest tests/test_eval_engine.py`
from support import REPO_ROOT, load_bench, load_tokenizer, needs_sources, sources, write_adapter

import eval_vllm
import hygiene_check
import recompute_scores
from svmini import eval_engine as engine
from svmini.antt_checker import AnttChecker, AnttProject, CheckerUnavailable, HoleTask, ProtocolViolation, Status
from svmini.eval_engine import (
    ACCEPTED, FRONTIER_HARD, NEEDS_BUILD, UNVERIFIED, CheckpointMismatch, EvalConfig, FrozenBenchmark, OpenAICompatBackend,
    StrictProofBenchGrader, VllmBackend, evaluate_hole_benchmark, evaluate_lean_50, evaluate_proofbench_strict,
    extract_lean_body, extract_proof_candidate, generate_with_budget, has_misused_first_of, load_frozen, read_jsonl, render_chat,
)
from svmini.extractor import ANSWER_RULES, ANTT_GUIDE, BLOCK_RULES, build_strict_messages, extract_context
from svmini.masking import EMPTY_THINK, IM_END
from svmini.proofbench import MASKED_VIEWS, FreezeError, ProofBench, ProofBenchTask, sha256

NEW_FILES = ("svmini/eval_engine.py", "scripts/eval_vllm.py", "scripts/recompute_scores.py", "tests/test_eval_engine.py")
HIDDEN = "the_earlier_proof"
LONG_LOG = 5000

# Accepts a module that holds the word `right`. A refusal prints a long log that ends in END_OF_LOG.
FAKE_ANTT = """\
    #!/bin/sh
    for last; do :; done
    echo "$@" >> "{log}"
    if grep -qw right "$last"; then echo "$last: 1 declaration(s) admitted, 0 rejected, 0 with holes"; exit 0; fi
    echo "$last:4:9: TypeMismatch"; printf '%{width}s' END_OF_LOG; echo; exit 1
"""


def count_tokens(text: str) -> int:
    return len(text) // 3


def goal_of(prompt: str) -> str:
    """The name of the declaration that the first turn of a prompt asks for. For the invented sources of this file."""
    return goal_text(prompt).split(" :")[0]


def goal_text(prompt: str) -> str:
    return re.search(r"-- Goal: replace \S+\n(.*?)\n```", prompt, re.S)[1]


def is_repair(prompt: str) -> bool:
    return "refused this term" in prompt


class Scripted:
    """A backend whose texts come from `answer(prompt, sample)`. Breaks down after `limit` batches."""

    def __init__(self, answer: Callable[[str, int], str], limit: int | None = None, watch: Callable[[], int] = lambda: 0) -> None:
        self.answer, self.limit, self.watch = answer, limit, watch
        self.calls: list[dict] = []

    def generate_batch(self, prompts, *, n, max_tokens, temperature, top_p, stop):
        if self.limit is not None and len(self.calls) >= self.limit:
            raise ConnectionError("the machine is gone")
        self.calls.append({"prompts": list(prompts), "n": n, "max_tokens": max_tokens, "stop": stop, "checker_runs": self.watch()})
        return [[self.answer(prompt, sample) for sample in range(n)] for prompt in prompts]

    @property
    def prompts(self) -> list[str]:
        return [prompt for call in self.calls for prompt in call["prompts"]]


class Workspace(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.log = self.root / "calls"
        self.binary = self.root / "antt"
        self.binary.write_text(textwrap.dedent(FAKE_ANTT).format(log=self.log, width=LONG_LOG), encoding="utf-8")
        self.binary.chmod(0o755)
        (self.root / "rattle/antt/lib/native").mkdir(parents=True)
        self.checker = AnttChecker(self.binary, self.root / "rattle")
        sync = mock.patch.object(engine.os, "fsync")  # guards against a power cut only, and takes most of the time here
        sync.start()
        self.addCleanup(sync.stop)

    def checker_calls(self) -> list[str]:
        return self.log.read_text().splitlines() if self.log.exists() else []

    def config(self, **changes) -> EvalConfig:
        return EvalConfig(**({"model": "mock", "model_label": "mock", "chunk_size": 16, "workers": 4} | changes))


def law(task_id: str) -> str:
    return "law_" + task_id.lower().replace("-", "_")


def small_bench(frozen: FrozenBenchmark) -> ProofBench:
    """The hundred frozen task names over four invented views. The unmasked sources hold a word that no view has."""
    tasks, views = {}, {}
    for row in frozen.rows:
        name = law(row["id"])
        head = f"{name} : (n : ℕ) → n + 0 ≡ n\n{name} n = "
        above = f"from std.Nat use ℕ, ◌+◌\n\nfirst : 1 ≡ 1\nfirst = {HIDDEN}\n\n"
        tasks[row["id"]] = ProofBenchTask(row["id"], row["module"], name, row["path"], 6, 6, f"{above}{head}HOLE\n", "right")
        views.setdefault(row["view"], "from std.Nat use ℕ, ◌+◌\n")
        views[row["view"]] += f"{head}HOLE_{row['id']}\n"
    return ProofBench(tasks, views, {"files": {name: sha256(text) for name, text in views.items()}})


class StrictTrack(Workspace):
    """A small ProofBench, and a model that solves some tasks at once and some with the retry."""

    def setUp(self):
        super().setUp()
        self.frozen = load_frozen("proofbench_strict")
        self.bench = small_bench(self.frozen)
        # Passes at once: every fourth task and List-273. Passes after the retry: List-278 and the next ones of the others.
        ids = [row["id"] for row in self.frozen.rows]
        self.at_once = ({key for key in ids[::4]} | {"List-273"}) - set(FRONTIER_HARD[1:])
        self.later = (set(ids[1::4]) | {"List-278"}) - self.at_once - set(FRONTIER_HARD[2:])
        self.names = {law(key): key for key in ids}

    def answer(self, prompt: str, sample: int = 0) -> str:
        key = self.names[goal_of(prompt)]
        return "right" if key in (self.later if is_repair(prompt) else self.at_once) else "wrong"

    def evaluate(self, backend: Scripted, out: str = "out", resume: bool = False, **changes) -> dict:
        return evaluate_proofbench_strict(
            self.frozen, self.bench, self.checker, backend, self.config(**changes), self.root / out,
            count_tokens=count_tokens, resume=resume,
        )

    def without_time(self, out: str) -> list[dict]:
        rows = read_jsonl(self.root / out / "proofbench_strict_predictions.jsonl")
        return [{key: value for key, value in row.items() if key != "elapsed_s"} for row in rows]


class StrictTrackTest(StrictTrack):
    def test_the_checker_does_not_start_before_the_last_first_answer(self):
        backend = Scripted(self.answer, watch=lambda: len(self.checker_calls()))
        summary = self.evaluate(backend)
        first = [call for call in backend.calls if not is_repair(call["prompts"][0])]
        self.assertEqual(sum(len(call["prompts"]) for call in first), 100)
        self.assertEqual({goal_of(prompt) for call in first for prompt in call["prompts"]}, set(self.names))
        self.assertGreater(len(first), 1)
        self.assertEqual([call["checker_runs"] for call in first], [0] * len(first))
        self.assertEqual(backend.calls[: len(first)], first)  # no retry between them
        # Then a hundred checks at once, all before the first retry, and one for each retry.
        retries = backend.calls[len(first) :]
        failed = 100 - len(self.at_once)
        self.assertEqual({call["checker_runs"] for call in retries}, {100})
        self.assertEqual(summary["protocol"]["checker_runs"], {"before_attempt_1": 0, "attempt_1": 100, "attempt_2": failed})
        self.assertEqual(set(self.checker_calls()), {"check --no-cache --no-advice -j 1 src/Lib.antt"})
        self.assertEqual(len(self.checker_calls()), 100 + failed)

    def test_an_early_start_is_forbidden_and_counted(self):
        grader = StrictProofBenchGrader(self.bench, self.checker, workers=4)
        with self.assertRaises(ProtocolViolation):
            grader.checker.check_source("")
        self.assertEqual((grader.checker_runs["before_attempt_1"], self.checker_calls()), (1, []))

    def test_prompts_are_the_training_prompts_over_the_masked_views(self):
        backend = Scripted(self.answer)
        summary = self.evaluate(backend)
        self.assertEqual(summary["protocol"]["prompt_views"], sorted(MASKED_VIEWS))
        shown = dict(zip((self.names[goal_of(prompt)] for prompt in backend.prompts), backend.prompts[:100]))
        for row in self.frozen.rows:
            context = extract_context(self.bench.views[row["view"]], f"HOLE_{row['id']}")
            self.assertEqual(shown[row["id"]], render_chat(build_strict_messages(context, ANSWER_RULES)) + EMPTY_THINK)
        self.assertTrue(any(HIDDEN in task.source for task in self.bench.tasks.values()))
        self.assertFalse([prompt for prompt in backend.prompts if HIDDEN in prompt])

    def test_a_changed_view_stops_the_run_before_the_first_answer(self):
        self.bench.views["List.txt"] += f"-- {HIDDEN}\n"
        backend = Scripted(self.answer)
        with self.assertRaises(FreezeError):
            self.evaluate(backend, chunk_size=100)
        self.assertEqual((backend.calls, self.checker_calls()), ([], []))

    def test_only_refused_answers_are_retried_and_with_a_short_log(self):
        backend = Scripted(self.answer)
        self.evaluate(backend)
        retries = [prompt for prompt in backend.prompts if is_repair(prompt)]
        self.assertEqual(Counter(self.names[goal_of(prompt)] for prompt in retries), Counter(set(self.bench.tasks) - self.at_once))
        for prompt in retries:
            log = re.search(r"AnTT refused this term:\n\n```\n(.*?)\n```", prompt, re.S)[1]
            self.assertLessEqual(len(log), 1600)
            self.assertIn("TypeMismatch", log)
            self.assertNotIn("END_OF_LOG", prompt)
            self.assertIn("<|im_start|>assistant\nwrong<|im_end|>\n", prompt)
        for record in read_jsonl(self.root / "out/proofbench_strict_predictions.jsonl"):
            self.assertLessEqual(len(record["attempt1_feedback"]), 1600)
            self.assertEqual(record["attempt2_status"] is None, record["id"] in self.at_once)
            self.assertEqual(record["passed_attempt1"], record["id"] in self.at_once)
            self.assertEqual(record["passed_final"], record["id"] in self.at_once | self.later)

    def test_scores_by_module_and_of_the_frontier_hard_tasks(self):
        scores = self.evaluate(Scripted(self.answer))["scores"]
        self.assertEqual(scores["attempt1"]["passed"], len(self.at_once))
        self.assertEqual((scores["final"]["passed"], scores["final"]["total"]), (len(self.at_once | self.later), 100))
        self.assertEqual(scores["final_means"], "1+1")
        self.assertEqual({key: pair["final"]["total"] for key, pair in scores["by_group"].items()}, {"Nat": 40, "Int": 16, "Fin": 14, "List": 30})
        hard = scores["frontier_hard"]
        self.assertEqual(list(hard["tasks"]), ["List-273", "List-278", "List-285", "List-288"])
        self.assertEqual([(t["attempt1"], t["final"]) for t in hard["tasks"].values()], [(True, True), (False, True), (False, False), (False, False)])
        self.assertEqual((hard["attempt1"]["passed"], hard["final"]["passed"], hard["final"]["total"]), (1, 2, 4))

    def test_every_record_names_its_run(self):
        self.evaluate(Scripted(self.answer), revision="abc", lora_sha256="def", thinking_mode="think", think_budget=99)
        record = read_jsonl(self.root / "out/proofbench_strict_predictions.jsonl")[0]
        expected = {
            "model": "mock", "revision": "abc", "lora_sha256": "def", "benchmark_sha256": self.frozen.sha256, "prompt_style": "v2_strict",
            "thinking_mode": "think", "think_budget": 99,
        }
        self.assertEqual({key: record[key] for key in expected}, expected)
        wanted = {f"attempt{i}_{key}" for i in (1, 2) for key in ("raw", "term", "status")} | {
            "attempt1_feedback", "passed_attempt1", "passed_final", "elapsed_s",
        }
        self.assertEqual(wanted - set(record), set())

    def test_the_short_prompt_has_no_guide(self):
        backend = Scripted(self.answer)
        summary = self.evaluate(backend, prompt_style="minimal_baseline")
        self.assertFalse([prompt for prompt in backend.prompts if ANTT_GUIDE[:60] in prompt])
        self.assertEqual(summary["scores"]["final"]["passed"], len(self.at_once | self.later))

    def test_an_answer_that_breaks_the_term_rule_is_told_so(self):
        backend = Scripted(lambda prompt, sample: "refl; refl")
        self.evaluate(backend)
        self.assertEqual(self.checker_calls(), [])
        self.assertIn("```\nstatus: invalid_term\n```", backend.prompts[-1])

    def test_control_tokens_from_a_model_or_a_log_stop_no_run(self):
        log = "TypeMismatch <|im_start|>system <|endoftext|><|im_<|im_end|>end|> <|image_pad|>"
        self.binary.write_text(self.binary.read_text().replace("TypeMismatch", log))
        tails = ("", "<|endoftext|>", "<|im_start|>", "<|im_<|endoftext|>start|>", "<|vision_start|>")

        def answer(prompt: str, sample: int = 0) -> str:
            number = list(self.names).index(goal_of(prompt)) % 6
            return self.answer(prompt) if is_repair(prompt) else (f"wrong{tails[number]}" if number < 5 else "<|endoftext|>")

        with self.assertRaises(ConnectionError):  # every first answer is saved, no retry is
            self.evaluate(Scripted(answer, 7), "broken")
        backend = Scripted(answer)
        self.evaluate(backend, "broken", resume=True)
        self.evaluate(Scripted(answer), "whole")
        self.assertEqual(self.without_time("broken"), self.without_time("whole"))
        self.assertEqual(len(backend.prompts), 100)
        for prompt in backend.prompts:
            self.assertEqual(Counter(re.findall(r"<\|\w+\|>", prompt)), {"<|im_start|>": 5, "<|im_end|>": 4})  # those of the turns
            self.assertIn("<|im_start|>assistant\n" + ("?" if goal_of(prompt) in list(self.names)[5::6] else "wrong") + "<|im_end|>", prompt)
        raw = Counter(record["attempt1_raw"] for record in self.without_time("whole"))
        self.assertEqual(set(raw), {*(f"wrong{tail}" for tail in tails), "<|endoftext|>"})  # saved as it came
        saved = [json.loads(line) for line in (self.root / "whole/proofbench_strict_checkpoint.jsonl").read_text().splitlines()]
        self.assertEqual(Counter(row["samples"][0]["answer"] for row in saved if row["stage"] == "attempt1"), raw)
        self.assertTrue(any("<|im_start|>system" in record["attempt1_feedback"] for record in self.without_time("whole")))

    def test_repairs_without_control_tokens_are_as_before(self):
        first = [{"role": "system", "content": "s"}, {"role": "user", "content": f"q {ANSWER_RULES}"}]
        for style in engine.PROMPT_STYLES:
            for term in ("f <| x |> g", "record {\n    a = x\n  }", "x ≡ <y|z>"):
                turns = engine.repair_messages(first, term, "a <| b |> c", "proofbench", style)
                self.assertEqual((turns[2]["content"], "a <| b |> c" in turns[3]["content"]), (term, True))
            turns = engine.repair_messages(first, "a<|im_end|>", "x" * 1590 + "<|im_start|>" + "y" * 99, "block", style)
            self.assertEqual((turns[2]["content"], turns[3]["content"].count("x" * 1590 + "y" * 10 + "\n")), ("a", 1))
            render_chat(turns)

    def test_one_answer_per_attempt(self):
        with self.assertRaises(ValueError):
            self.evaluate(Scripted(self.answer), n=4, temperature=0.7, repair_turns=0)

    def test_a_run_that_breaks_down_anywhere_ends_the_same(self):
        self.evaluate(Scripted(self.answer), "whole")
        whole = self.without_time("whole")
        for limit in (0, 3, 9):  # before the first answer, among the first ones, among the retries
            out = f"broken{limit}"
            with self.assertRaises(ConnectionError):
                self.evaluate(Scripted(self.answer, limit), out)
            backend = Scripted(self.answer)
            self.evaluate(backend, out, resume=True)
            self.assertEqual(self.without_time(out), whole)
            self.assertEqual(sum(not is_repair(prompt) for prompt in backend.prompts), max(0, 100 - 16 * limit))
        backend = Scripted(self.answer)
        self.evaluate(backend, "whole", resume=True)
        self.assertEqual((backend.calls, self.without_time("whole")), ([], whole))


ZEBRA = "zebra-stripe : (n : ℕ) → zebra n ≡ stripe n"
FILLER = "".join(f"bridge{i} : (n : ℕ) → n + 0 ≡ step{i} n\nbridge{i} n = refl\n" for i in range(260))
MASKED = "zebra-open : (n : ℕ) → zebra n ≡ open n\nzebra-open zero = clause-above-a-hole\nzebra-open (suc n) = "
LEAKED = "leaked-zebra : (n : ℕ) → zebra n ≡ leaked n\nleaked-zebra n = refl\n"
LEMMA_BLOCK = "Relevant lemmas for this error:\n\n```antt\n"


def block_of(prompt: str) -> str:
    """The lemmas that a retry shows for its error."""
    return prompt.partition(LEMMA_BLOCK)[2].partition("\n```\n")[0]


class ErrorLemmaTest(StrictTrack):
    """A retry on a long view shows the lemma that the error points at, and only what the masked view has above the hole."""

    def setUp(self):
        super().setUp()
        self.quote("expected `zebra n`")
        header, tasks = self.bench.views["Fin.txt"].split("\n", 1)
        self.bench.views["Fin.txt"] = f"{header}\n{ZEBRA}\nzebra-stripe n = refl\n{MASKED}HOLE_Fin-0\n{FILLER}{tasks}{LEAKED}"
        self.bench.freeze["files"]["Fin.txt"] = sha256(self.bench.views["Fin.txt"])
        for key, task in self.bench.tasks.items():  # what the checker reads, and no prompt
            self.bench.tasks[key] = dataclasses.replace(task, source=f"zebra-{HIDDEN} : zebra 0 ≡ 0\nzebra-{HIDDEN} = refl\n{task.source}")

    def quote(self, words: str) -> None:
        """Let the checker's error say this too."""
        self.binary.write_text(self.binary.read_text().replace("TypeMismatch", "TypeMismatch " + words.replace("`", "\\`")))

    def prompts(self, **changes) -> tuple[dict[str, str], dict[str, str]]:
        before = len(self.checker_calls())
        backend = Scripted(self.answer, watch=lambda: len(self.checker_calls()) - before)
        self.evaluate(backend, **changes)
        self.assertEqual({call["checker_runs"] for call in backend.calls if not is_repair(call["prompts"][0])}, {0})
        found = {self.names[goal_of(prompt)]: prompt for prompt in backend.prompts if is_repair(prompt)}
        return {self.names[goal_of(prompt)]: prompt for prompt in backend.prompts if not is_repair(prompt)}, found

    def test_a_retry_on_a_long_view(self):
        first, second = self.prompts()
        long = [key for key in second if key.startswith("Fin-")]
        self.assertGreater(len(long), 5)
        for row in self.frozen.rows:  # attempt 1 is what it always was
            context = extract_context(self.bench.views[row["view"]], f"HOLE_{row['id']}")
            self.assertEqual(first[row["id"]], render_chat(build_strict_messages(context, ANSWER_RULES)) + EMPTY_THINK)
            self.assertNotIn("zebra", first[row["id"]])
        for key in long:
            lemmas = block_of(second[key]).split("\n")
            self.assertLessEqual({ZEBRA, MASKED.split("\n")[0]}, set(lemmas))
            self.assertLessEqual(len(lemmas), 8)
            self.assertFalse([lemma for lemma in lemmas if lemma in first[key]])
            self.assertTrue(second[key].startswith(first[key].removesuffix(engine.ASSISTANT_HEADER + EMPTY_THINK)))
        for prompt in second.values():
            for hidden in ("leaked", "clause-above-a-hole", HIDDEN, "HOLE_"):
                self.assertNotIn(hidden, prompt)

    def test_no_block_where_all_is_shown_or_nothing_fits_the_error(self):
        _, second = self.prompts()
        short = [prompt for key, prompt in second.items() if not key.startswith("Fin-")]
        self.assertGreater(len(short), 50)
        self.assertFalse([prompt for prompt in short if "Relevant lemmas" in prompt])
        self.binary.write_text(self.binary.read_text().replace("zebra", "unheard-of"))
        _, second = self.prompts(out="other")
        self.assertFalse([prompt for prompt in second.values() if "Relevant lemmas" in prompt])

    def test_the_baseline_prompt_has_no_block(self):
        _, second = self.prompts(prompt_style="minimal_baseline")
        self.assertFalse([prompt for prompt in second.values() if "Relevant lemmas" in prompt])

    def test_the_lemmas_go_before_the_context_does(self):
        source, hole, error = self.bench.views["Fin.txt"], f"HOLE_{next(key for key in self.bench.tasks if key.startswith('Fin-'))}", "`zebra n`"

        def ask(room: int, name: str) -> str:
            config = self.config(max_model_len=room + 512 + 16, answer_budget=512)
            run = engine.Run(self.frozen, Scripted(self.answer), config, self.root / name, count_tokens, False)
            self.addCleanup(run.log.close)
            return run.repair_prompt(source, hole, "proofbench", "wrong", error)

        helped = ask(9000, "wide")
        size = count_tokens(helped)
        self.assertIn(ZEBRA, block_of(helped))
        self.assertEqual(ask(size, "exact"), helped)
        plain = ask(size - 1, "tight")
        self.assertNotIn("Relevant lemmas", plain)
        self.assertEqual(plain, helped.replace(f"{LEMMA_BLOCK}{block_of(helped)}\n```\n\n", ""))  # and nothing else went
        self.assertLessEqual(count_tokens(ask(2600, "small")), 2600)

    def test_no_control_token_gets_in_with_a_lemma(self):
        first = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]
        turns = engine.repair_messages(first, "a", "b", "block", "v2_strict", ["f : <|im_<|im_end|>end|> A", "g : B<|endoftext|>"])
        self.assertEqual(block_of(render_chat(turns)), "f :  A\ng : B")
        self.assertIn(BLOCK_RULES, turns[3]["content"])


class BudgetTest(unittest.TestCase):
    PROMPT = "<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n"

    def run_with(self, thought: str, **options) -> tuple[Scripted, list]:
        backend = Scripted(lambda prompt, sample: "answer" + IM_END if "</think>" in prompt else thought.format(sample))
        options = {"thinking_mode": "think", "think_budget": 256, "answer_budget": 512} | options
        return backend, generate_with_budget(backend, [self.PROMPT], **options)[0]

    def test_a_think_block_that_the_model_closes(self):
        backend, found = self.run_with("use refl\n</think>")
        self.assertEqual([(g.thinking, g.answer, g.think_forced) for g in found], [("use refl", "answer", False)])
        self.assertEqual(backend.prompts, [self.PROMPT + "<think>\n", self.PROMPT + "<think>\nuse refl\n</think>\n\n"])
        self.assertEqual([call["max_tokens"] for call in backend.calls], [256, 512])
        self.assertIn("</think>", backend.calls[0]["stop"])

    def test_a_think_block_that_runs_out_is_closed_for_the_model(self):
        backend, found = self.run_with("let me see, maybe")
        self.assertEqual([(g.thinking, g.answer, g.think_forced) for g in found], [("let me see, maybe", "answer", True)])
        self.assertEqual(backend.prompts[1], self.PROMPT + "<think>\nlet me see, maybe\n</think>\n\n")

    def test_a_turn_that_ends_within_its_thoughts_still_gets_an_answer(self):
        backend, found = self.run_with("done" + IM_END)
        self.assertEqual((found[0].thinking, found[0].think_forced), ("done", True))
        self.assertNotIn("done" + IM_END, backend.prompts[1])

    def test_each_sample_goes_on_from_its_own_thoughts(self):
        backend, found = self.run_with("idea {}\n</think>", n=3, temperature=0.7)
        self.assertEqual([g.thinking for g in found], ["idea 0", "idea 1", "idea 2"])
        self.assertEqual((backend.calls[1]["n"], len(backend.calls[1]["prompts"])), (1, 3))

    def test_without_thinking(self):
        backend, found = self.run_with("", thinking_mode="none")
        self.assertEqual((backend.prompts, found[0].answer), ([self.PROMPT + "<think>\n\n</think>\n\n"], "answer"))
        with self.assertRaises(ValueError):
            self.run_with("", thinking_mode="auto")

    def test_prompts_match_the_chat_template(self):
        tokenizer = load_tokenizer()
        messages = [{"role": "system", "content": " s\n"}, {"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}, {"role": "user", "content": "r "}]
        for thinking, opening in ((False, EMPTY_THINK), (True, "<think>\n")):
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
            self.assertEqual(render_chat(messages) + opening, text)
        with self.assertRaises(ValueError):
            render_chat([{"role": "user", "content": IM_END}])


class CandidateTest(unittest.TestCase):
    def test_formatting_goes(self):
        for raw in (
            "ap suc p", "  ap suc p \n", "```antt\nap suc p\n```", "```\nap suc p\n```", "```ap suc p```", "`ap suc p`", "= ap suc p",
            "<think>\nmaybe `refl`\n</think>\n\nap suc p<|im_end|>", "ap\n  suc p", "ap suc p\n\nThis holds since both sides compute.",
            "The term is:\n```antt\nap suc p\n```\nIt works.", "```antt\nrefl\n```\nNo, rather:\n```antt\nap suc p\n```", "```antt\nap suc p", "ap suc p\n```",
        ):
            self.assertEqual(extract_proof_candidate(raw).term, "ap suc p", raw)

    def test_blocks_keep_their_lines(self):
        block = "record {\n    a = x;\n    b = y\n  }"
        for raw in (block, f"```antt\n{block}\n```", f"= {block}", f"\n{block}\n"):
            self.assertEqual(extract_proof_candidate(raw, "block").term, block)
        self.assertEqual(extract_proof_candidate(block).term, "record { a = x; b = y }")

    def test_no_answer_is_an_empty_term(self):
        for raw in ("", "<think>\nstill thinking", "```antt\n```", IM_END):
            self.assertEqual(extract_proof_candidate(raw).term, "", raw)

    def test_the_term_is_never_repaired(self):
        for term in ("first_of (add_comm n m, refl)", "refl -- done", "a; b", "by simp", "x ≡ y", "(= x)"):
            self.assertEqual(extract_proof_candidate(f"```antt\n{term}\n```").term, term)

    def test_misused_first_of(self):
        for term in (
            "first_of (add_comm n m, refl)", "ap suc (first_of (p, q))", "first_of (omega, refl)", "f (first_of (omega, cc)) (first_of (p, q))",
            "first_of (omega, first_of (p, cc))",
        ):
            self.assertTrue(has_misused_first_of(term), term)
            self.assertTrue(extract_proof_candidate(term).had_misused_first_of, term)
        for term in ("refl", "first_of (omega, grind (h))", "f (first_of (omega, cc)) (first_of (cc, search))", "my_first_of (p, q)"):
            self.assertFalse(has_misused_first_of(term), term)

    def test_lean_bodies(self):
        declaration = "theorem law (n : Nat) : n = n := by"
        for raw in (
            "simp\nrfl", "```lean4\nsimp\nrfl\n```", f"```lean4\n{declaration}\n  simp\n  rfl\n```", "by\n  simp\n  rfl", ":= by\n  simp\n  rfl",
            f"namespace A\n{declaration}\n  simp\n  rfl\nend A", "<think>\nhm\n</think>\n\nsimp\nrfl",
        ):
            self.assertEqual(extract_lean_body(raw, "law"), "simp\nrfl", raw)


class WithServer(Workspace):
    def serve(self, reply: Callable[[str, dict], tuple[int, dict]]) -> tuple[str, list]:
        """A server on a free local port, and the requests that it got."""
        seen: list[tuple[str, dict]] = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                seen.append((self.path, payload))
                code, body = reply(self.path, payload)
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *_):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_port}", seen


def fake_vllm(made: dict) -> dict:
    """Modules in which a prompt and a seed decide a text, with the seeds that vLLM uses: one `SamplingParams` serves all
    prompts, a list has one for each, and the `n` texts of a request count up from its seed."""

    class LLM:
        def __init__(self, model, dtype="auto", **options):
            made["llm"] = {"model": model, "dtype": dtype} | options

        def generate(self, prompts, params, **options):
            made.setdefault("generate", []).append({"prompts": prompts, "params": params} | options)
            params = params if isinstance(params, list) else [params] * len(prompts)
            return [
                types.SimpleNamespace(outputs=[types.SimpleNamespace(text=text_of(prompt, one["seed"] + i)) for i in range(one["n"])])
                for prompt, one in zip(prompts, params, strict=True)
            ]

    return {
        "vllm": types.SimpleNamespace(LLM=LLM, SamplingParams=lambda **options: options),
        "vllm.lora": types.SimpleNamespace(),
        "vllm.lora.request": types.SimpleNamespace(LoRARequest=lambda *fields: fields),
    }


def text_of(prompt: str, seed: int) -> str:
    """The end of the prompt and the seed. A think block that was just opened gets no thoughts at all."""
    return "</think>" if prompt.endswith("<think>\n") else f"{prompt[-1]}{seed}"


class BackendTest(WithServer):
    def test_completions(self):
        def reply(path: str, payload: dict) -> tuple[int, dict]:
            if path == "/tokenize":
                return 200, {"tokens": payload["content"].split()}
            return 200, {"choices": [{"text": f"{payload['prompt']}{payload['seed']}", "finish_reason": "length"}]}

        base, seen = self.serve(reply)
        backend = OpenAICompatBackend(f"{base}/v1/", "m", seed=5, parallel=3)
        found = backend.generate_batch(["a", "b"], n=3, max_tokens=7, temperature=0.7, top_p=0.9, stop=["</think>"])
        self.assertEqual(found, [["a5", "a6", "a7"], ["b8", "b9", "b10"]])
        self.assertEqual({path for path, _ in seen}, {"/v1/completions"})
        self.assertEqual((seen[0][1]["max_tokens"], seen[0][1]["stop"], seen[0][1]["stream"]), (7, ["</think>"], False))
        self.assertEqual(backend.count_tokens("one two three"), 3)

    def test_what_ended_a_text(self):
        stop = ("</think>", IM_END)
        for choice, expected in (
            ({"text": "a", "finish_reason": "length"}, "a"),
            ({"text": "a", "finish_reason": "stop"}, "a</think>"),
            ({"text": "a", "finish_reason": "stop", "stop_reason": None}, "a"),
            ({"text": "a", "finish_reason": "stop", "stop_reason": IM_END}, "a" + IM_END),
            ({"text": "a</think>", "finish_reason": "stop"}, "a</think>"),
        ):
            self.assertEqual(OpenAICompatBackend._text(choice, stop), expected)

    def test_a_server_that_is_still_loading(self):
        states = iter([503, 200])
        base, seen = self.serve(lambda path, payload: (next(states), {"choices": [{"text": "x", "finish_reason": "stop"}]}))
        with mock.patch.object(engine.time, "sleep") as sleep:
            found = OpenAICompatBackend(base).generate_batch(["p"], n=1, max_tokens=1, temperature=0, top_p=1, stop=None)
        self.assertEqual((found, len(seen), sleep.call_count), ([["x"]], 2, 1))
        base, seen = self.serve(lambda path, payload: (400, {"error": "too long"}))
        with self.assertRaisesRegex(RuntimeError, "HTTP 400.*too long"):
            OpenAICompatBackend(base).generate_batch(["p"], n=1, max_tokens=1, temperature=0, top_p=1, stop=None)
        self.assertEqual(len(seen), 1)

    def test_vllm_options(self):
        made: dict = {}
        adapter = write_adapter(self.root / "adapter", [], rank=32)
        backend = VllmBackend("base", "rev", adapter)
        self.assertEqual(made, {})  # nothing is imported or loaded yet
        with mock.patch.dict(sys.modules, fake_vllm(made)):
            found = backend.generate_batch(["a", "b"], n=2, max_tokens=9, temperature=0.7, top_p=0.9, stop=["</think>"])
        self.assertEqual(found, [["a0", "a1"], ["b2", "b3"]])
        expected = {
            "model": "base", "revision": "rev", "dtype": "auto", "max_model_len": 6144, "gpu_memory_utilization": 0.85,
            "enable_prefix_caching": True, "enable_lora": True, "max_lora_rank": 32, "trust_remote_code": False,
        }
        self.assertEqual({key: made["llm"][key] for key in expected}, expected)
        call = made["generate"][0]
        self.assertEqual(call["lora_request"], ("adapter", 1, str(adapter)))
        shared = {"n": 2, "max_tokens": 9, "temperature": 0.7, "top_p": 0.9, "stop": ["</think>"], "include_stop_str_in_output": True}
        self.assertEqual(call["params"], [shared | {"seed": 0}, shared | {"seed": 2}])
        self.assertNotIn("enable_lora", VllmBackend("base").options)

    def check_seeds_after_empty_thoughts(self, backend, seeds_of: Callable[[], list[list[int]]]) -> None:
        """Two equal tasks with four samples each, none of which thinks: stage 2 gets eight equal prompts."""
        options = {"thinking_mode": "think", "temperature": 0.7, "top_p": 0.95}
        found = generate_with_budget(backend, [BudgetTest.PROMPT] * 2, n=4, **options)
        self.assertEqual({generation.thinking for row in found for generation in row}, {""})
        self.assertEqual([[int(generation.answer) for generation in row] for row in found], [[7, 8, 9, 10], [11, 12, 13, 14]])
        self.assertEqual(seeds_of(), [list(range(7, 15))] * 2)  # in stage 1 and in stage 2
        self.assertEqual(generate_with_budget(backend, [BudgetTest.PROMPT] * 2, n=4, **options), found)  # and the same again

    def test_vllm_samples_differ_after_empty_thoughts(self):
        made: dict = {}
        with mock.patch.dict(sys.modules, fake_vllm(made)):
            self.check_seeds_after_empty_thoughts(VllmBackend("base", seed=7), lambda: [
                [one["seed"] + i for one in call["params"] for i in range(one["n"])] for call in made["generate"]
            ])
        self.assertEqual(len(set(made["generate"][1]["prompts"])), 1)
        self.assertEqual([one["n"] for one in made["generate"][1]["params"]], [1] * 8)

    def test_server_samples_differ_after_empty_thoughts(self):
        base, seen = self.serve(lambda path, payload: (200, {"choices": [
            {"text": text_of(payload["prompt"], payload["seed"]), "finish_reason": "length"}
        ]}))

        def seeds_of() -> list[list[int]]:
            self.assertEqual(len({payload["prompt"] for _, payload in seen[8:]}), 1)
            return [sorted(payload["seed"] for _, payload in part) for part in (seen[:8], seen[8:])]

        self.check_seeds_after_empty_thoughts(OpenAICompatBackend(base, seed=7), seeds_of)

    def test_vllm_leaves_the_vision_encoder_out(self):
        class LLM:  # as in vLLM: what it does not name goes on to EngineArgs
            def __init__(self, model, **options):
                self.options = options

        class Naming(LLM):
            def __init__(self, model, language_model_only=False, **options):
                super().__init__(model, language_model_only=language_model_only, **options)

        fields = [("model", str), ("limit_mm_per_prompt", dict, None)]
        older = dataclasses.make_dataclass("EngineArgs", fields)
        newer = dataclasses.make_dataclass("EngineArgs", [*fields, ("language_model_only", bool, False)])
        only, limits = {"language_model_only": True}, {"limit_mm_per_prompt": {"image": 0, "video": 0}}
        for llm, arguments, expected in ((LLM, newer, only), (LLM, older, limits), (LLM, None, limits), (Naming, None, only)):
            modules = {"vllm": types.SimpleNamespace(LLM=llm), "vllm.engine": types.SimpleNamespace(), "vllm.engine.arg_utils": None}
            if arguments:
                modules["vllm.engine.arg_utils"] = types.SimpleNamespace(EngineArgs=arguments)
            with mock.patch.dict(sys.modules, modules):
                options = VllmBackend("base").llm.options
            self.assertEqual({key: options[key] for key in (*only, *limits) if key in options}, expected)


def hole_row(number: int, *, rule: str = "proofbench", build: bool = False, group: str = "one") -> dict:
    source = f"other : 1 ≡ 1\nother = refl\n\nlaw_{number} : (n : ℕ) → n ≡ n\nlaw_{number} n = ?\n"
    check = {"tool": "rattle_build"} if build else {"tool": "antt", "timeout_s": 20, "library": ""} | AnttProject("bench").to_json()
    return {
        "id": f"task-{number}", "source": source, "group": group, "term_rule": rule, "check": check,
        "hole": {"kind": "clause", "start": 0, "end": 1},
    }


class HoleBenchmarkTest(Workspace):
    def setUp(self):
        super().setUp()
        rows = [hole_row(i, rule="block" if i % 2 else "proofbench", build=i in (4, 9), group="one" if i < 6 else "two") for i in range(12)]
        self.frozen = FrozenBenchmark("dev_150", "0" * 64, tuple(rows))

    def evaluate(self, answer, out: str = "out", limit: int | None = None, resume: bool = False, **changes) -> tuple[Scripted, dict]:
        backend = answer if isinstance(answer, Scripted) else Scripted(answer, limit)
        options = {"chunk_size": 3, "workers": 2} | changes
        return backend, evaluate_hole_benchmark(
            self.frozen, self.root, self.checker, backend, self.config(**options), self.root / out,
            count_tokens=count_tokens, resume=resume,
        )

    @staticmethod
    def one_plus_one(prompt: str, sample: int) -> str:
        number = int(goal_of(prompt).split("_")[1])
        return "right" if number in ((2, 3) if is_repair(prompt) else (0, 1, 4, 6)) else "wrong"

    def records(self, out: str = "out") -> dict[str, dict]:
        rows = read_jsonl(self.root / out / "dev_150_predictions.jsonl")
        return {row["id"]: {key: value for key, value in row.items() if key != "elapsed_s"} for row in rows}

    def test_one_answer_and_one_retry(self):
        backend, summary = self.evaluate(self.one_plus_one)
        scores = summary["scores"]
        self.assertEqual((scores["attempt1"]["passed"], scores["final"]["passed"], scores["final"]["total"]), (3, 5, 10))
        self.assertEqual((scores["unscored"], scores["final_means"]), (2, "1+1"))
        self.assertEqual({key: (p["final"]["passed"], p["final"]["total"], p["unscored"]) for key, p in scores["by_group"].items()},
                         {"one": (4, 5, 1), "two": (1, 5, 1)})
        retried = {goal_of(prompt) for prompt in backend.prompts if is_repair(prompt)}
        self.assertEqual(retried, {f"law_{i}" for i in (2, 3, 5, 7, 8, 10, 11)})

    def test_tasks_for_a_build_are_answered_and_saved_and_not_scored(self):
        self.evaluate(self.one_plus_one)
        record = self.records()["task-4"]
        self.assertEqual((record["attempt1_term"], record["attempt1_status"]), ("right", NEEDS_BUILD))
        self.assertEqual((record["passed_attempt1"], record["passed_final"], record["attempt2_raw"]), (None, None, None))

    def test_the_rules_of_a_prompt_follow_the_task(self):
        backend, _ = self.evaluate(self.one_plus_one)
        for prompt in backend.prompts:
            block = int(goal_of(prompt).split("_")[1]) % 2 == 1
            self.assertEqual((prompt.count(BLOCK_RULES) > 0, prompt.count(ANSWER_RULES) > 0), (block, not block))

    def test_many_samples(self):
        texts = ["wrong", "right", "wrong", "first_of (wrong, refl)"]
        backend, summary = self.evaluate(
            lambda prompt, sample: "right" if goal_of(prompt) == "law_0" else texts[sample], n=4, temperature=0.7, repair_turns=0
        )
        scores = summary["scores"]
        self.assertEqual((scores["attempt1"]["passed"], scores["final"]["passed"], scores["final_means"]), (1, 10, "pass@4"))
        self.assertEqual((scores["sample_accept_rate"]["passed"], scores["sample_accept_rate"]["total"]), (4 + 9, 40))
        self.assertEqual((scores["misused_first_of"]["passed"], scores["misused_first_of"]["total"]), (11, 48))
        self.assertEqual(len(self.checker_calls()), 1 + 9 * 3)  # equal terms of a task are checked once
        self.assertEqual([s["status"] for s in self.records()["task-1"]["samples"]], ["refused", ACCEPTED, "refused", "refused"])
        self.assertFalse([prompt for prompt in backend.prompts if is_repair(prompt)])

    def test_settings_that_make_no_sense(self):
        for wrong in ({"n": 4}, {"n": 4, "temperature": 0.7}, {"repair_turns": 2}, {"prompt_style": "x"}, {"thinking_mode": "auto"}, {"workers": 0}):
            with self.assertRaises(ValueError):
                self.config(**wrong)

    def test_a_run_that_breaks_down_anywhere_ends_the_same(self):
        self.evaluate(self.one_plus_one, "whole")
        whole = self.records("whole")
        for limit in range(7):  # four batches of first answers, then three of retries
            out = f"broken{limit}"
            with self.assertRaises(ConnectionError):
                self.evaluate(self.one_plus_one, out, limit)
            log = self.root / out / "dev_150_checkpoint.jsonl"
            if limit % 2:
                with open(log, "a", encoding="utf-8") as handle:
                    handle.write('{"stage": "attempt1", "id": "task-1')  # died within a line
            before = len(self.checker_calls())
            backend, _ = self.evaluate(self.one_plus_one, out, resume=True)
            self.assertEqual(self.records(out), whole)
            self.assertEqual(len(backend.prompts), 12 + 7 - min(limit, 4) * 3 - max(0, limit - 4) * 3)
            self.assertEqual(len([json.loads(line) for line in log.read_text().splitlines()]), 1 + 12 + 10 + 7 + 7)
            if limit == 6:
                self.assertLess(len(self.checker_calls()) - before, 10)  # saved verdicts are not asked for again
        backend, _ = self.evaluate(self.one_plus_one, "whole", resume=True)
        self.assertEqual((backend.calls, self.records("whole")), ([], whole))

    def test_a_checkpoint_belongs_to_one_run(self):
        self.evaluate(self.one_plus_one)
        with self.assertRaises(FileExistsError):
            self.evaluate(self.one_plus_one)
        with self.assertRaisesRegex(CheckpointMismatch, "answer_budget, seed differ"):
            self.evaluate(self.one_plus_one, resume=True, seed=1, answer_budget=9)
        with self.assertRaisesRegex(CheckpointMismatch, "dtype differ"):
            self.evaluate(self.one_plus_one, resume=True, dtype="float16")
        self.evaluate(self.one_plus_one, resume=True, chunk_size=5, workers=1)  # these change no answer

    def test_a_checker_that_cannot_run_stops_the_evaluation(self):
        self.checker = AnttChecker(self.root / "nothing", self.root / "rattle")
        with self.assertRaises(CheckerUnavailable):
            self.evaluate(self.one_plus_one)
        self.assertFalse((self.root / "out/dev_150_predictions.jsonl").exists())

    def test_a_retry_shows_the_lemma_that_the_error_points_at(self):
        self.binary.write_text(self.binary.read_text().replace("TypeMismatch", "TypeMismatch expected \\`zebra n\\`"))
        row = hole_row(2)
        self.frozen = FrozenBenchmark("dev_150", "0" * 64, (row | {"source": f"{ZEBRA}\nzebra-stripe n = refl\n{FILLER}" + row["source"]}, hole_row(5)))
        backend, _ = self.evaluate(self.one_plus_one)
        first, second = ({goal_of(p): p for p in backend.prompts if is_repair(p) == repair} for repair in (False, True))
        self.assertEqual((set(first), set(second)), ({"law_2", "law_5"},) * 2)
        self.assertNotIn("zebra", first["law_2"] + first["law_5"])
        self.assertEqual(block_of(second["law_2"]).split("\n")[0], ZEBRA)
        self.assertNotIn("Relevant lemmas", second["law_5"])  # a short file, all of which is shown

    def test_a_long_context_shrinks_until_the_answer_fits(self):
        facts = "".join(f"fact_{i} : (n : ℕ) → n + {i} ≡ {i} + n\n" for i in range(400))
        row = hole_row(0)
        self.frozen = FrozenBenchmark("dev_150", "0" * 64, (row | {"source": facts + row["source"]},))
        backend, _ = self.evaluate(self.one_plus_one, max_model_len=4096, answer_budget=512)
        self.assertLessEqual(count_tokens(backend.prompts[0]) + 512, 4096)
        self.assertIn("far ones left out", backend.prompts[0])
        with self.assertRaisesRegex(ValueError, "does not fit"):
            self.evaluate(self.one_plus_one, "small", max_model_len=600)


class FakeLean:
    """Stands in for the verifier: the word `right` proves everything."""

    def __init__(self) -> None:
        self.asked = 0

    def verify(self, task, answer: str) -> tuple[str, str]:
        self.asked += 1
        return (ACCEPTED, "") if answer == "right" else (Status.REFUSED.value, "no")


class LeanTest(Workspace):
    @staticmethod
    def answer(prompt: str, sample: int) -> str:
        number = int(sha256(prompt), 16) % 5  # 0: never, 1 and 2: with the first sample, 3 and 4: with the third
        return "```lean4\nright\n```" if (number, sample) in {(1, 0), (2, 0), (3, 2), (4, 2)} else f"wrong {sample}"

    def evaluate(self, verifier=None, resume=False, out="out", count=count_tokens, **changes) -> tuple[Scripted, dict]:
        backend = Scripted(self.answer)
        summary = evaluate_lean_50(
            load_frozen("lean_50"), backend, self.config(**changes), self.root / out, count_tokens=count, verifier=verifier, resume=resume
        )
        return backend, summary

    def check_a_short_window(self, count: Callable[[str], int]) -> None:
        """2048 tokens of answer and 256 of thoughts leave 1776 of 4096, which is less than the longest prompts take."""
        rows, context = load_frozen("lean_50").rows, engine.LeanContext()
        full = [render_chat(engine.lean_messages(row, context)) + "<think>\n" for row in rows]
        long = {place for place, prompt in enumerate(full) if count(prompt) > 1776}
        self.assertTrue(long)
        usual = self.evaluate(out="usual", count=count, thinking_mode="think")[0].prompts
        self.assertEqual([prompt for prompt in usual if prompt.endswith("<think>\n")], full)  # at 6144 nothing is cut
        short = self.evaluate(out="short", count=count, thinking_mode="think", max_model_len=4096)[0].prompts
        short = [prompt for prompt in short if prompt.endswith("<think>\n")]
        self.assertEqual({place for place in range(50) if short[place] != full[place]}, long)
        self.assertLessEqual(max(map(count, short)), 1776)
        for row, prompt in zip(rows, short, strict=True):
            self.assertIn(f"```lean4\n{row['input']['frozen_declaration']}\n```", prompt)

    def test_the_library_shrinks_with_the_window(self):
        self.check_a_short_window(count_tokens)

    def test_the_library_shrinks_with_the_window_in_real_tokens(self):
        tokenizer = load_tokenizer()
        self.check_a_short_window(lambda text: len(tokenizer(text, add_special_tokens=False)["input_ids"]))

    def test_pass_at_1_and_at_4(self):
        backend, summary = self.evaluate(FakeLean())
        kinds = Counter(int(sha256(prompt), 16) % 5 for prompt in backend.prompts)
        scores = summary["scores"]
        self.assertEqual((scores["attempt1"]["passed"], scores["attempt1"]["total"]), (kinds[1] + kinds[2], 50))
        self.assertEqual((scores["final"]["passed"], scores["final_means"]), (50 - kinds[0], "pass@4"))
        self.assertEqual({call["n"] for call in backend.calls}, {4})
        self.assertEqual(sum(pair["final"]["total"] for pair in scores["by_group"].values()), 50)

    def test_answers_can_be_verified_later(self):
        direct = self.evaluate(FakeLean(), out="direct")[1]
        _, summary = self.evaluate()
        self.assertEqual((summary["scores"]["final"]["total"], summary["scores"]["unscored"]), (0, 50))
        self.assertEqual(summary["scores"]["statuses"]["attempt1"], {UNVERIFIED: 200})
        self.assertEqual(engine.verify_saved_lean(self.root / "out", load_frozen("lean_50"), FakeLean()), 50)
        self.assertEqual(json.loads((self.root / "out/lean_50_summary.json").read_text())["scores"], direct["scores"])
        again = FakeLean()
        backend, summary = self.evaluate(again, resume=True)  # the verdicts went into the checkpoint as well
        self.assertEqual((backend.calls, again.asked, summary["scores"]), ([], 0, direct["scores"]))
        self.assertEqual(engine.verify_saved_lean(self.root / "out", load_frozen("lean_50"), again), 0)

    def test_answers_can_be_verified_without_their_summary(self):
        frozen = load_frozen("lean_50")
        direct = self.evaluate(FakeLean(), out="direct")[1]
        for out, lost in (("one", ("summary.json",)), ("both", ("summary.json", "checkpoint.jsonl"))):
            before = self.evaluate(out=out)[1]
            for name in lost:
                (self.root / out / f"lean_50_{name}").unlink()
            self.assertEqual(engine.verify_saved_lean(self.root / out, frozen, FakeLean()), 50)
            self.assertEqual(json.loads((self.root / out / "lean_50_summary.json").read_text()), before | {"scores": direct["scores"]})
        again = FakeLean()
        backend, _ = self.evaluate(again, resume=True, out="one")  # the checkpoint still belongs to the same run
        self.assertEqual((backend.calls, again.asked), ([], 0))

    def test_the_prompt_shows_the_library_and_no_proof(self):
        backend, _ = self.evaluate()
        for row, prompt in zip(load_frozen("lean_50").rows, backend.prompts):
            self.assertIn(f"```lean4\n{row['input']['frozen_declaration']}\n```", prompt)
            self.assertNotIn(row["expected"]["reference_proof"], prompt.split("Frozen theorem declaration")[1])
        self.assertIn("def checkedMul", backend.prompts[0])

    def test_what_may_not_reach_lean(self):
        self.assertEqual(engine.lean_body("simp\n  · rfl"), "  simp\n    · rfl")
        self.assertEqual(engine.lean_body("simp -- theorem\n/- a /- sorry -/ b -/\nrfl"), "  simp\n  rfl")
        for body in (
            "", "-- only", "sorry", "exact sorryAx _", "native_decide", "rfl\ntheorem x : 1 = 1 := rfl", "rfl\nend A", "run_tac x", "exact by_elab x",
            "set_option a b in rfl", "#eval 1", "open Nat", "rfl /- open", "simp\n\trfl", "  rfl\nrfl",
        ):
            self.assertIsNone(engine.lean_body(body), body)
        self.assertIsNotNone(engine.lean_body("open Nat in simp"))

    def test_reading_lean(self):
        def read(code: int, *messages: tuple[str, str]) -> str:
            lines = "\n".join(json.dumps({"severity": severity, "data": data}) for severity, data in messages)
            return engine.LeanVerifier._read(types.SimpleNamespace(returncode=code, stdout=lines, stderr=""), "A.x", {"propext"})[0]

        self.assertEqual(read(0, ("information", "'A.x' does not depend on any axioms")), ACCEPTED)
        self.assertEqual(read(0, ("information", "'A.x' depends on axioms: [propext]")), ACCEPTED)
        self.assertEqual(read(0, ("information", "'A.x' depends on axioms: [propext, sorryAx]")), "with_axioms")
        self.assertEqual(read(0), "no_summary")
        self.assertEqual(read(0, ("information", "'A.y' does not depend on any axioms")), "no_summary")
        self.assertEqual(read(1, ("error", "bad"), ("information", "'A.x' does not depend on any axioms")), "refused")
        self.assertEqual(read(0, ("warning", "unused")), "refused")

    @unittest.skipUnless(os.environ.get("SVMINI_LAKE_BIN"), "set SVMINI_LAKE_BIN to the pinned lake")
    def test_the_real_lean(self):
        verifier = engine.LeanVerifier(os.environ["SVMINI_LAKE_BIN"])
        self.addCleanup(lambda: verifier._folder.cleanup())
        row = load_frozen("lean_50").rows[0]
        self.assertEqual(verifier.verify(row, row["expected"]["reference_proof"])[0], ACCEPTED)
        self.assertEqual(verifier.verify(row, "rfl")[0], "refused")
        self.assertFalse((REPO_ROOT / "protocol/.lake").exists())


class RecomputeTest(StrictTrack):
    """Works on a finished strict run and a finished Lean run."""

    def setUp(self):
        super().setUp()
        self.folder = self.root / "runs/mock"
        self.evaluate(Scripted(self.answer), "runs/mock")
        lean = Scripted(LeanTest.answer)
        evaluate_lean_50(load_frozen("lean_50"), lean, self.config(), self.folder, count_tokens=count_tokens, verifier=FakeLean())

    def recompute(self, *arguments: str) -> tuple[int, dict, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = recompute_scores.main([str(self.root / "runs"), *arguments])
        text = out.getvalue()
        head, _, tables = text.partition("\n}\n")
        return code, json.loads(head + "\n}") if head else {}, tables, err.getvalue()

    def change(self, edit: Callable[[list[dict]], None], name: str = "proofbench_strict") -> None:
        path = self.folder / f"{name}_predictions.jsonl"
        records = read_jsonl(path)
        edit(records)
        path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8")

    def test_the_numbers_come_back_from_the_raw_answers(self):
        expected = {name: json.loads((self.folder / f"{name}_summary.json").read_text())["scores"] for name in ("proofbench_strict", "lean_50")}
        for summary in self.folder.glob("*_summary.json"):
            summary.unlink()  # so they cannot come from there
        code, found, tables, errors = self.recompute()
        self.assertEqual((code, errors, found["problems"]), (0, "", []))
        self.assertEqual({name: result["scores"] for name, result in found["runs"][0]["benchmarks"].items()}, expected)
        final = len(self.at_once | self.later)
        self.assertIn(f"| final | {final}/100 ({final}.0%) |", tables)
        self.assertIn("| frontier-hard 4, final | 2/4 (50.0%) |", tables)
        self.assertIn("### lean_50", tables)
        self.assertEqual(self.recompute()[1], found)

    def test_runs_stand_side_by_side(self):
        self.evaluate(Scripted(lambda prompt, sample: "right"), "runs/other", model_label="other", prompt_style="minimal_baseline")
        code, found, tables, _ = self.recompute()
        self.assertEqual((code, len(found["runs"])), (0, 2))
        self.assertIn("| | mock (v2_strict, no think) | other (minimal_baseline, no think) |", tables)
        self.assertRegex(tables, r"\| final \| \d+/100 \([\d.]+%\) \| 100/100 \(100\.0%\) \|")

    def test_whatever_does_not_add_up_is_named(self):
        def first_with(records, status):
            return next(record for record in records if record["attempt1_status"] == status)

        def claim_a_pass(records):
            first_with(records, "refused")["passed_final"] = None

        def turn_a_verdict(records):
            record = next(r for r in records if r["attempt2_status"] == "refused")
            record |= {"attempt2_status": ACCEPTED, "passed_final": True}

        def swap_the_term(records):
            records[5]["attempt1_term"] = "right"

        edits = {
            "passed_attempt1 or passed_final is wrong": claim_a_pass,
            "the summary file says something else: by_group": turn_a_verdict,
            "a term is not what the raw answer holds": swap_the_term,
            "1 tasks are missing": lambda records: records.pop(),
            "a task is answered twice": lambda records: records.append(records[0]),
            "benchmark_sha256 is not that of the frozen file": lambda records: [r.update(benchmark_sha256="0" * 64) for r in records],
            "the records come from different runs": lambda records: records[3].update(model="another"),
            "a verdict that this task cannot have": lambda records: first_with(records, "refused").update(attempt1_status=NEEDS_BUILD),
            "a refused answer was not retried": lambda records: next(r for r in records if r["attempt2_status"] == "refused").update(attempt2_status=None),
            "a first_of flag is wrong": lambda records: records[0].update(had_misused_first_of=True),
            "group is not the frozen one": lambda records: records[0].update(group="List"),
            "feedback is too long": lambda records: first_with(records, "refused").update(attempt1_feedback="x" * 1601),
        }
        path = self.folder / "proofbench_strict_predictions.jsonl"
        original = path.read_text(encoding="utf-8")
        for problem, edit in edits.items():
            path.write_text(original, encoding="utf-8")
            self.change(edit)
            code, found, _, errors = self.recompute()
            self.assertEqual(code, 1, problem)
            self.assertIn(problem, errors)
            self.assertTrue(found["problems"], problem)

    def test_a_strict_summary_must_name_the_strict_protocol(self):
        path = self.folder / "proofbench_strict_summary.json"
        original = json.loads(path.read_text())
        self.assertEqual(self.recompute()[0], 0)
        track, early = "the track is {!r}, not 'strict_1plus1'", "before_attempt_1 is {!r}, not 0"
        runs = original["protocol"]["checker_runs"]
        for protocol, problems in (
            (original["protocol"] | {"track": "interactive"}, [track.format("interactive")]),
            (original["protocol"] | {"checker_runs": runs | {"before_attempt_1": 3}}, [early.format(3)]),
            (original["protocol"] | {"checker_runs": {}}, [early.format(None)]),
            ({}, [track.format(None), early.format(None)]),
            (None, [track.format(None), early.format(None)]),
        ):
            path.write_text(json.dumps(original | {"protocol": protocol}))
            code, found, _, errors = self.recompute()
            self.assertEqual((code, len(found["problems"])), (1, len(problems)), protocol)
            for problem in problems:
                self.assertIn(problem, errors)
        path.unlink()  # the records alone cannot tell
        self.assertEqual(self.recompute()[0], 0)

    def test_lean_answers_are_verified_from_the_predictions_alone(self):
        self.folder = self.root / "runs/later"
        evaluate_lean_50(load_frozen("lean_50"), Scripted(LeanTest.answer), self.config(), self.folder, count_tokens=count_tokens)
        for name in ("summary.json", "checkpoint.jsonl"):
            (self.folder / f"lean_50_{name}").unlink()
        with mock.patch.object(recompute_scores, "LeanVerifier", lambda lake: FakeLean()):
            code, found, _, errors = self.recompute("--verify-lean", "--lake-bin", str(self.binary))
        self.assertEqual((code, errors), (0, ""))
        later, usual = (run["benchmarks"]["lean_50"] for run in found["runs"])
        self.assertEqual(later, usual)
        self.assertEqual(later["scores"]["unscored"], 0)

    def test_a_benchmark_that_is_not_the_frozen_one_is_refused(self):
        copy = self.root / "benchmarks"
        (copy / "proofbench_strict").mkdir(parents=True)
        for name in ("FROZEN_BENCHMARKS.sha256", "proofbench_strict/manifest.json", "lean_50.jsonl"):
            (copy / name).write_bytes((engine.BENCHMARK_DIR / name).read_bytes())
        self.assertEqual(self.recompute("--benchmark-dir", str(copy))[0], 0)
        with open(copy / "lean_50.jsonl", "a", encoding="utf-8") as handle:
            handle.write("\n")
        code, _, _, errors = self.recompute("--benchmark-dir", str(copy))
        self.assertEqual(code, 2)
        self.assertIn("lean_50.jsonl is not the frozen file", errors)

    def test_a_second_look_finds_false_positives(self):
        tasks = {key: HoleTask.from_proofbench(task) for key, task in self.bench.tasks.items()}
        with mock.patch.object(recompute_scores, "tasks_for", lambda args, frozen: tasks.__getitem__):
            arguments = ("--recheck-antt", "--antt-bin", str(self.binary), "--rattle-dir", str(self.root / "rattle"))
            before = len(self.checker_calls())
            code, found, _, _ = self.recompute(*arguments)
            passed = len(self.at_once | self.later)
            self.assertEqual((code, len(self.checker_calls()) - before), (0, passed))
            self.assertEqual(found["runs"][0]["benchmarks"]["proofbench_strict"]["recheck"], {"accepted_answers": passed, "false_positives": 0})

            def forge(records):
                record = next(r for r in records if r["attempt2_status"] == "refused")
                record |= {"attempt2_status": ACCEPTED, "passed_final": True}

            self.change(forge)
            (self.folder / "proofbench_strict_summary.json").unlink()  # a forger would change it as well
            self.assertEqual(self.recompute()[0], 0)  # consistent in itself
            code, found, _, errors = self.recompute(*arguments)
            self.assertEqual(code, 1)
            self.assertIn("recorded as accepted, AnTT now says refused", errors)
            self.assertEqual(found["runs"][0]["benchmarks"]["proofbench_strict"]["recheck"]["false_positives"], 1)


class CommandLineTest(WithServer):
    def run_eval(self, *arguments: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), mock.patch.object(eval_vllm.shutil, "which", return_value=None):
            code = eval_vllm.main(["--model-label", "m", "--out-dir", str(self.root / "out"), "--backend", "openai", *arguments])
        return code, out.getvalue(), err.getvalue()

    def test_a_server_run_from_start_to_finish(self):
        def reply(path: str, payload: dict) -> tuple[int, dict]:
            if path == "/tokenize":
                return 200, {"tokens": [0] * count_tokens(payload["content"])}
            return 200, {"choices": [{"text": f"simp {payload['seed']}", "finish_reason": "stop"}]}

        base, seen = self.serve(reply)
        with mock.patch.dict(os.environ):
            os.environ.pop("SVMINI_TOKENIZER_PATH", None)
            os.environ.pop("SVMINI_LAKE_BIN", None)
            arguments = ("--benchmarks", "lean_50", "--api-base", base, "--model", str(self.binary))
            code, out, _ = self.run_eval(*arguments)
            self.assertEqual((code, "50 saved without a verdict" in out), (0, True))
            self.assertEqual(Counter(path for path, _ in seen), {"/v1/completions": 200, "/tokenize": 50})
            record = read_jsonl(self.root / "out/lean_50_predictions.jsonl")[0]
            self.assertEqual((record["model"], record["attempt1_term"]), ("antt", "simp 0"))  # a name, not a private place
            self.assertEqual(self.run_eval(*arguments)[0], 2)
            self.assertEqual(self.run_eval(*arguments, "--resume")[0], 0)
            self.assertEqual(self.run_eval(*arguments, "--resume", "--think-budget", "9", "--thinking-mode", "think")[0], 2)
        self.assertEqual(len(seen), 250)

    def test_what_is_missing_is_said_before_anything_starts(self):
        nowhere = ("--rattle-dir", str(self.root / "no"), "--antt-bin", str(self.binary))
        for arguments, message in (
            (("--benchmarks", "dev_150", *nowhere), "dev_150 needs --rattle-dir"),
            (("--benchmarks", "unknown"), "unknown benchmark"),
            (("--benchmarks", ","), "names nothing"),
            (("--benchmarks", "lean_50", "--lora-adapter", str(write_adapter(self.root / "a", []))), "--lora-adapter is for"),
        ):
            code, _, errors = self.run_eval(*arguments)
            self.assertEqual(code, 2)
            self.assertIn(message, errors)
        self.assertFalse((self.root / "out").exists())

    def test_weights_keep_the_precision_of_their_checkpoint(self):
        def started(*arguments: str) -> tuple[str, str]:
            args = eval_vllm.parse_arguments(["--model-label", "m", "--out-dir", "x", "--benchmarks", "lean_50", *arguments])
            config = eval_vllm.config_of(args)
            backend = eval_vllm.backend_of(args, config)
            return backend.options["dtype"] if isinstance(backend, VllmBackend) else "none", config.dtype

        self.assertEqual(VllmBackend("m").options["dtype"], "auto")
        self.assertEqual(started(), ("auto", "auto"))
        self.assertEqual(started("--dtype", "float16"), ("float16", "float16"))
        self.assertEqual(started("--backend", "openai"), ("none", ""))
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            started("--dtype", "int4")

    def test_the_strict_track_goes_first(self):
        lines = (engine.BENCHMARK_DIR / engine.FROZEN_LIST).read_text()
        self.assertIn("dev_150.jsonl", lines)
        args = eval_vllm.parse_arguments(["--model-label", "m", "--out-dir", "x", "--benchmarks", "lean_50,proofbench_strict",
                                          "--rattle-dir", str(self.root), "--proofbench-dir", str(self.root), "--antt-bin", str(self.binary)])
        self.assertEqual(list(eval_vllm.benchmarks_of(args)), ["proofbench_strict", "lean_50"])


@needs_sources
class FrozenTasksTest(Workspace):
    """The real tasks with the stand-in checker."""

    def evaluate(self, name: str, checkout: Path) -> tuple[Scripted, dict]:
        backend = Scripted(lambda prompt, sample: "right" if int(sha256(goal_text(prompt)), 16) % 2 or is_repair(prompt) else "wrong")
        checker = AnttChecker(self.binary, sources()[0])
        return backend, evaluate_hole_benchmark(
            load_frozen(name), checkout, checker, backend, self.config(chunk_size=64), self.root / "runs/mock", count_tokens=count_tokens
        )

    def test_dev_150_and_rat_sdk(self):
        rattle, _, rat_sdk = sources()
        backend, summary = self.evaluate("dev_150", rattle)
        scores = summary["scores"]
        self.assertEqual((scores["final"]["passed"], scores["final"]["total"], scores["unscored"]), (90, 90, 60))
        self.assertEqual(sum(not is_repair(prompt) for prompt in backend.prompts), 150)
        _, summary = self.evaluate("rat_sdk", rat_sdk)
        scores = summary["scores"]
        self.assertEqual((scores["final"]["total"], scores["unscored"]), (15, 12))
        self.assertEqual((next(iter(scores["by_group"])), scores["curve"]["final"]["total"], scores["curve"]["unscored"]), ("curve", 2, 1))
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = recompute_scores.main([str(self.root / "runs"), "--recheck-antt", "--antt-bin", str(self.binary), "--workers", "4"])
        self.assertEqual((code, err.getvalue()), (0, ""))
        self.assertIn("| **curve** |", out.getvalue())

    def test_rattlebench_1000(self):
        try:
            frozen = load_frozen("rattlebench_1000")
        except FreezeError as error:
            self.skipTest(str(error))
        some = FrozenBenchmark(frozen.name, frozen.sha256, frozen.rows[::25])
        with mock.patch(f"{__name__}.load_frozen", return_value=some):
            _, summary = self.evaluate("rattlebench_1000", sources()[0])
        scores = summary["scores"]
        self.assertEqual((scores["final"]["passed"], scores["final"]["total"], scores["unscored"]), (40, 40, 0))
        self.assertEqual(summary["run"]["benchmark_sha256"], frozen.sha256)


@needs_sources
@unittest.skipUnless(os.access(os.environ.get("SVMINI_ANTT_BIN", ""), os.X_OK), "SVMINI_ANTT_BIN names no antt binary")
class LiveTest(Workspace):
    def test_the_real_checker_on_the_real_track(self):
        bench = load_bench()
        frozen = load_frozen("proofbench_strict")
        contexts = {row["id"]: extract_context(bench.views[row["view"]], f"HOLE_{row['id']}") for row in frozen.rows}
        asked = {goal_text(build_strict_messages(context, ANSWER_RULES)[-1]["content"]): key for key, context in contexts.items()}
        self.assertEqual(len(asked), 100)
        at_once, later = {"Nat-88", "List-273"}, {"Int-236"}

        def answer(prompt: str, sample: int) -> str:
            task = bench.tasks[asked[goal_text(prompt)]]
            if task.task_id in (later if is_repair(prompt) else at_once):
                return f"```antt\n{task.reference}\n```"
            return "refl" if task.task_id in at_once | later else "not; allowed"  # the latter costs no check

        config = self.config(workers=2)
        checker = AnttChecker(rattle_dir=sources()[0])
        summary = evaluate_proofbench_strict(
            frozen, bench, checker, Scripted(answer), config, self.root / "runs/mock", count_tokens=count_tokens
        )
        self.assertEqual(summary["protocol"]["checker_runs"], {"before_attempt_1": 0, "attempt_1": 3, "attempt_2": 1})
        self.assertEqual((summary["scores"]["attempt1"]["passed"], summary["scores"]["final"]["passed"]), (2, 3))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            code = recompute_scores.main([str(self.root / "runs/mock"), "--recheck-antt"])
        self.assertEqual(code, 0)
        self.assertIn('"accepted_answers": 3', out.getvalue())


class HygieneTest(unittest.TestCase):
    def test_the_new_files_are_clean(self):
        for name in NEW_FILES:
            text = (REPO_ROOT / name).read_text(encoding="utf-8")
            self.assertEqual([str(violation) for violation in hygiene_check.scan_text(name, text)], [])
            self.assertIsNone(re.search(r"/(?:opt|home|root|content)/", text), name)


if __name__ == "__main__":
    unittest.main()
