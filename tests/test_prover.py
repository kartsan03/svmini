"""The proof search closes holes only with the checker's word, stays inside its budget, and never looks below a hole."""
from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
import contextlib
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import textwrap
import threading
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))  # for `python3 -m unittest tests/test_prover.py`

from support import REPO_ROOT, needs_sources  # noqa: F401  (also puts the repository on the path)

import eval_track2_search as track2
from svmini.antt_checker import AnttChecker, AnttProject, HoleReport, HoleTask, Status, valid_block_term
from svmini.eval_engine import CheckpointMismatch
from svmini.extractor import ExtractorOptions, estimate_tokens, extract_context
from svmini.lemma_ranker import LemmaRanker, error_symbols, focused_context, select_lemmas
from svmini.masking import CONTROL_TOKENS
from svmini.proofbench import ProofBench, ProofBenchTask
from svmini.prover import (
    CallableBackend, HoleSearchProver, LlamaServerBackend, SearchConfig, TerminalProgress, TextBackend, fill, find_holes,
    main_prove, name_holes, typechecks,
)

PLAIN = AnttProject("bench")  # mounts nothing, so it needs no checkout
PREFIX = "law : (n : ℕ) → f n ≡ h n\nlaw n = "
TASK = HoleTask("law", PREFIX, project=PLAIN, valid_term=valid_block_term)
WHOLE, LEFT, RIGHT = "f n ≡ h n", "g n ≡ k n", "k n ≡ h n"

# ---- stand-ins

ATOM = r"(\((?:[^()]|\((?:[^()]|\([^()]*\))*\))*\)|[^\s()]+)"


class MockChecker(AnttChecker):
    """Everything of the real checker but the binary. `rules` says for each goal what proves it.

    A key is a term, with `{}` for each part that has a goal of its own, and the value lists these goals. So a composed proof
    is accepted only if every part of it fits its place. A clause goes on in the indented lines below it. A clause that is one
    of `ENDS` ends the whole run in that way.
    """

    ENDS = {
        "slow": (None, ""),
        "cheat": (0, "{0}: 1 declaration(s) admitted, 0 rejected, 0 with holes, 1 axiom\n"),  # said on the summary line alone
        "cheat-loudly": (1, (  # as the binary really puts it: exit code 1, but nothing rejected
            "{0}: 1 declaration(s) admitted, 0 rejected, 0 with holes, 1 axiom\n"
            "{0}: what was checked declares or rests on 1 axiom, which nothing proves:\n{0}: axiom: bench.ax\n"
            "{0}:7:7: AxiomNotAccepted: this check does not accept the axiom `bench.ax`, on which `law` rests.\n"
        )),
        "bad-call": (2, "error: unexpected argument\n"),
        "too-big": (3, "ResourceLimit: gave up\n"),
        "crash": (101, "thread 'main' panicked\n"),
    }

    def __init__(
        self, rules: Mapping[str, Mapping[str, Sequence[str]]], rattle_dir: Path | None = None, error: str = "expected another type"
    ) -> None:
        super().__init__(None, rattle_dir)
        self.rules, self.error = rules, error
        self.runs: list[tuple[str, str]] = []  # the flags and the module of every start of the binary

    def guarded(self, before_run: Callable[[], None]) -> MockChecker:
        checker = MockChecker(self.rules, self.rattle_dir, self.error)
        checker.runs, checker.before_run = self.runs, before_run
        return checker

    def _judge(self, term: str, goal: str, at: int) -> Iterator[tuple[str, int, str, str]]:
        while term.startswith("(") and re.fullmatch(ATOM, term):
            term, at = term[1:-1], at + 1
        if re.fullmatch(r"\?\w*", term):
            yield "goal", at, term, goal
            return
        for shape, parts in self.rules.get(goal, {}).items():
            pattern = ATOM.join(re.escape(piece).replace("\\ ", r"\s+") for piece in shape.split("{}"))
            found = re.fullmatch(pattern, term)
            if found:
                for i, part in enumerate(parts, 1):
                    yield from self._judge(found[i], part, at + found.start(i))
                return
        yield "error", at, term, goal

    def _run(self, arguments: Sequence[str], folder: Path, timeout: float) -> tuple[int | None, str]:
        if self.before_run is not None:
            self.before_run()
        module = arguments[-1]
        text = (folder / module).read_text(encoding="utf-8")
        self.runs.append((" ".join(arguments[:-1]), text))
        goals, output, admitted, rejected, open_ = {}, "", 0, 0, 0
        # One line for each clause, in which everything keeps its place.
        for line in re.finditer(r"^.+$", re.sub(r"\n(?=[ \t])", " ", text), re.M):
            if found := re.match(r"(\w+) : (?:.*→ )?(.+)$", line.group()):
                goals[found[1]] = found[2]
            found = re.match(r"(\w+)( .*?)? = (.+)$", line.group())
            if not found or found[1] not in goals:
                continue
            term = found[3]
            if term == "refl":  # the finished proofs above a hole; no test lets the model say it
                admitted += 1
                continue
            if term in self.ENDS:
                code, output = self.ENDS[term]
                return code, output.format(module)
            seen = list(self._judge(term, goals[found[1]], line.start() + found.start(3)))
            for kind, at, part, goal in seen:
                place = f"{module}:{text.count(chr(10), 0, at) + 1}:{at - text.rfind(chr(10), 0, at)}"
                if kind == "error":
                    output += f"{place}: TypeMismatch: `{part}` does not prove `{goal}`: {self.error}\n"
                elif found[2]:  # AnTT shows no goal for a bare `name = ?`
                    output += f"{place}: goal {part} in `{found[1]}`\n    n : ℕ\n  ⊢ {goal}\n"
            kinds = {kind for kind, *_ in seen}
            rejected += "error" in kinds
            open_ += "error" not in kinds and "goal" in kinds
            admitted += not kinds
        code = 1 if rejected or (open_ and "--allow-holes" not in arguments) else 0
        return code, f"{output}{module}: {admitted} declaration(s) admitted, {rejected} rejected, {open_} with holes\n"


class Script:
    """A model that answers by goal and by kind of question: `direct`, `split` or `repair`. Each answer is given once."""

    def __init__(self, answers: Mapping[tuple[str, str], Sequence[str]], otherwise: Callable[[int], str] = lambda i: "nope") -> None:
        self.left = {key: list(value) for key, value in answers.items()}
        self.otherwise = otherwise
        self.asked: list[tuple[str, str]] = []
        self.prompts: list[list[dict[str, str]]] = []
        self.given = 0

    def __call__(self, messages: list[dict[str, str]], n: int) -> list[str]:
        question = messages[1]["content"]
        goal = question.rpartition("⊢")[2].split("\n")[0].strip()
        kind = "repair" if len(messages) > 2 else "split" if "Split this goal" in question else "direct"
        self.asked.append((goal, kind))
        self.prompts.append(messages)
        answers = []
        for _ in range(n):
            left = self.left.get((goal, kind))
            self.given += 1
            answers.append(left.pop(0) if left else self.otherwise(self.given))
        return answers


SPLIT_RULES = {
    WHOLE: {"ap f {} ∙ {}": (LEFT, RIGHT), "trans {} {}": ("f n ≡ z", "z ≡ h n"), "by-lemma n": ()},
    LEFT: {"left n": ()}, RIGHT: {"right n": ()}, "f n ≡ z": {"zed n": ()},
}


def search(rules, answers, task: HoleTask = TASK, error: str = "expected another type", otherwise=lambda i: "nope", **config):
    checker, script = MockChecker(rules, error=error), Script(answers, otherwise)
    result = HoleSearchProver(CallableBackend(script), checker, SearchConfig(**config)).solve(task)
    return result, checker, script


def reasons(result) -> list[str]:
    return [row["reason"] for row in result.trace if row["event"] == "rejected"]


# ---- the ranker

CRITICAL = {
    "suc-mul": ("suc-mul : (n m : ℕ) → suc n * m ≡ n * m + m", "suc (a + b) * c ≡ (a + b) * c + c"),
    "take-append-drop": (
        "take-append-drop : {A : Type 0} (n : ℕ) (xs : List A) → take n xs ++ drop n xs ≡ xs", "take k (rev ys) ++ drop k (rev ys) ≡ rev ys",
    ),
    "div-eq_of_lt-le": (
        "div-eq_of_lt-le : (a b q : ℕ) → q * b ≤ a → a < suc q * b → div a b ≡ q", "div (x + r) b ≡ x",
    ),
    "long_division": ("long_division : (a b : ℕ) → 0 < b → a ≡ div a b * b + mod a b", "x ≡ div x (suc y) * suc y + mod x (suc y)"),
    "is_quotient": ("is_quotient : (a b q r : ℕ) → a ≡ q * b + r → r < b → IsQuotient a b q", "IsQuotient (x * suc y + z) (suc y) x"),
}


def big_file(fillers: int = 400) -> str:
    """The critical lemmas first, and then far more unrelated ones than any prompt has room for."""
    parts = ["from std.Path use refl, ◌≡◌\n"]
    parts += [f"{signature}\n{name} = refl\n" for name, (signature, _) in CRITICAL.items()]
    for i in range(fillers):
        parts.append(f"colour_{i} : (p{i} : Shade_{i}) (q : Paint) → blend_{i} p{i} q ⊓ tint_{i} q ≡ hue_{i % 7} q p{i}\ncolour_{i} p q = refl\n")
    return "\n".join(parts) + "\n"


def target_for(goal: str) -> str:
    return f"wanted : (a b c k r x y z : ℕ) (ys : List ℕ) → {goal}\nwanted a b c k r x y z ys = "


class RankerTest(unittest.TestCase):
    def test_critical_lemmas_surface_in_a_file_of_ten_thousand_tokens(self):
        text = big_file()
        self.assertGreater(len(text) / 2.6, 10_000)  # a token has at most 2.6 characters
        for name, (_, goal) in CRITICAL.items():
            with self.subTest(name):
                block = f"src/Lib.antt:9:9: goal ? in `wanted`\n    x : ℕ\n  ⊢ {goal}"
                for shown in (block, ""):  # with the checker's goal, and with the signature alone
                    chosen = select_lemmas(text + target_for(goal) + "?\n", shown, max_tokens=1536)
                    self.assertIn(name, [entry.lemma.name for entry in chosen[:5]])
                    self.assertLessEqual(sum(estimate_tokens(entry.lemma.signature + "\n") for entry in chosen), 1536)

    def test_nothing_at_or_below_the_hole_is_seen(self):
        goal = CRITICAL["suc-mul"][1]
        above = big_file(30) + target_for(goal)
        below = f"\n\nleaked-lemma : (a b c : ℕ) → {goal}\nleaked-lemma = refl\n\nuses : wanted ≡ wanted\nuses = suc-mul suc-mul\n"
        alone, followed = LemmaRanker.from_source(above + "?").rank(), LemmaRanker.from_source(above + "?" + below).rank()
        self.assertEqual(alone, followed)
        self.assertEqual(alone, LemmaRanker(above).rank())  # a function of the text above, and so the same every time
        names = {entry.lemma.name for entry in followed}
        self.assertIn("suc-mul", names)
        self.assertFalse(names & {"leaked-lemma", "uses", "wanted"})
        last = above.count("\n") + 1
        self.assertTrue(all(entry.lemma.line < last for entry in followed))

    def test_the_first_of_two_holes_does_not_see_the_second(self):
        first = target_for("a ≡ a") + "?h1\n\n"
        second = "later : (a : ℕ) → a ≡ a\nlater a = ?h2\n"
        self.assertEqual([entry.lemma.name for entry in LemmaRanker.from_source(first + second, "?h1").rank()], [])
        self.assertEqual([entry.lemma.name for entry in LemmaRanker.from_source(first + second, "?h2").rank()], ["wanted"])

    def test_limits(self):
        ranker = LemmaRanker(big_file(50) + target_for("a ≡ b"))
        self.assertEqual(len(ranker.select(top_k=7, max_tokens=10**6)), 7)
        self.assertEqual(ranker.select(max_tokens=0), [])
        self.assertLessEqual(sum(len(e.lemma.signature) + 1 for e in ranker.select(max_tokens=300, count_tokens=len)), 300)

    def test_the_context_of_a_prompt(self):
        small = big_file(2) + target_for("a ≡ b")
        options = ExtractorOptions(max_tokens=2048)
        self.assertEqual(focused_context(small, "", options), extract_context(small + "?here", "?here", ExtractorOptions(max_tokens=10**9)))
        prefix = big_file() + target_for(CRITICAL["long_division"][1])
        context = focused_context(prefix, "", options)
        shown = context.render()
        self.assertLessEqual(estimate_tokens(shown), 2048)
        self.assertIn(CRITICAL["long_division"][0], shown)
        places = [int(number) for number in re.findall(r"^colour_(\d+) :", context.declarations, re.M)]
        self.assertTrue(places)
        self.assertEqual(places, sorted(places))  # in the order of the file


    def test_what_an_error_is_about(self):
        error = (
            "src/Lib.antt:9:9: Scope: in `law`: `suc_mul` is not in scope: add `from std.Path use sym` (module `std.Path` has it)\n"
            "  expected type `take n xs ◌++◌ ys`, but this has type `?0 ∸ Tr"  # cut in the middle of a name
        )
        warning = "\nsrc/Lib.antt:1:1: warning: nothing in this file uses `ap`\nsrc/Lib.antt: 3 declaration(s) admitted"
        self.assertEqual(error_symbols(error + warning), ["law", "suc_mul", "take", "n", "xs", "++", "ys", "∸", "Tr"])
        self.assertEqual(error_symbols("status: refused"), [])

    def test_lemmas_for_an_error(self):
        ranker = LemmaRanker(big_file(50) + target_for("a ≡ b"))
        signature = CRITICAL["suc-mul"][0]
        for error in ("`suc_mul` is not in scope", "expected `suc a * b`, but this has type `a`"):  # no such name; its operators
            self.assertEqual(ranker.for_error(error)[0], signature, error)
        self.assertNotIn(signature, ranker.for_error("`suc_mul` is not in scope", shown=f"-- In scope\n  {signature}\n"))
        self.assertEqual(ranker.for_error("in `wanted`: expected `a ≡ b`"), [])  # nothing that tells one lemma from another
        many = "`Paint`" + "".join(f" `Shade_{i}`" for i in range(50))
        self.assertEqual(len(ranker.for_error(many)), 8)
        few = ranker.for_error(many, max_tokens=120)
        self.assertTrue(0 < len(few) < 8 and sum(estimate_tokens(row + "\n") for row in few) <= 120)

    def test_a_lemma_of_another_block_shows_its_parameters(self):
        block = "mod M {A : Type 0} (x : A) where\n  zig-zag : (n : ℕ) → zig x n ≡ zag n\n  zig-zag n = refl\n\n"
        ranker = LemmaRanker(big_file(5) + block + target_for("a ≡ b"))
        self.assertEqual(ranker.for_error("`zig`"), ["zig-zag  : {A : Type 0} (x : A) → (n : ℕ) → zig x n ≡ zag n"])


# ---- terms


class TermTest(unittest.TestCase):
    def test_find(self):
        text = 'a = ? -- ?no\nb = f ?h1 "?no" {- ?no -} ?1\n'
        self.assertEqual([span.name for span in find_holes(text)], ["?", "?h1"])  # AnTT reads `?1` as `_`
        self.assertEqual([text[span.start : span.end] for span in find_holes(text, numbered=True)], ["?", "?h1", "?1"])

    def test_every_hole_gets_an_identifier_of_its_own(self):
        self.assertEqual(name_holes("ap f ?1 ∙ ?2"), ("ap f ?h1 ∙ ?h2", ("?h1", "?h2")))
        self.assertEqual(name_holes("? ∙ ?"), ("?h1 ∙ ?h2", ("?h1", "?h2")))
        self.assertEqual(name_holes("f ?h1", taken=["?h1"]), ("f ?h2", ("?h2",)))
        self.assertEqual(name_holes("refl"), ("refl", ()))

    def test_fill(self):
        self.assertEqual(fill("ap f ?h1 ∙ ?h2", "?h1", "g n"), "ap f (g n) ∙ ?h2")
        self.assertEqual(fill("ap f ?h1 ∙ ?h2", "?h2", "refl"), "ap f ?h1 ∙ refl")
        self.assertEqual(fill("f (?h1)", "?h1", "g n"), "f (g n)")
        self.assertEqual(fill("?", "?", "g n"), "g n")
        self.assertEqual(fill("f ?h1", "?h1", "(a) ∙ (b)"), "f ((a) ∙ (b))")


# ---- one hole


class SearchTest(unittest.TestCase):
    def test_one_answer_closes_the_hole(self):
        result, checker, script = search(SPLIT_RULES, {(WHOLE, "direct"): ["<think>\n\n</think>\n\n```\nby-lemma n\n```"]})
        self.assertEqual((result.solved, result.proof, result.reason), (True, "by-lemma n", "verified"))
        self.assertEqual((result.antt_checks_used, len(checker.runs), result.model_calls), (2, 2, 1))
        self.assertEqual((result.solved_via_decomposition, result.max_depth_reached), (False, 0))
        look, grade = (flags for flags, _ in checker.runs)
        self.assertIn("--allow-holes", look)
        self.assertIn("--no-cache", grade)
        self.assertNotIn("--allow-holes", grade)
        self.assertIn(f"⊢ {WHOLE}", script.prompts[0][1]["content"])

    def test_a_refused_term_is_repaired_with_the_checkers_error(self):
        result, checker, script = search(
            SPLIT_RULES, {(WHOLE, "direct"): ["by-lemma m"], (WHOLE, "repair"): ["by-lemma n"]}, error="█" * 5000,
        )
        self.assertEqual((result.solved, result.proof), (True, "by-lemma n"))
        self.assertEqual(script.asked[-1], (WHOLE, "repair"))
        self.assertEqual([kind for _, kind in script.asked].count("repair"), 1)  # its answer was checked before the next question
        conversation = script.prompts[-1]
        self.assertEqual([message["role"] for message in conversation], ["system", "user", "assistant", "user"])
        self.assertEqual(conversation[2]["content"], "by-lemma m")
        refused = next(row for row in result.trace if row["event"] == "refused")
        self.assertEqual(len(refused["error"]), 1600)
        self.assertIn(refused["error"], conversation[3]["content"])
        self.assertIn("TypeMismatch: `by-lemma m` does not prove", refused["error"])
        self.assertLess(conversation[3]["content"].count("█"), 1600)

    ZEBRA = "zebra-stripe : (n : ℕ) → zebra n ≡ stripe n"
    NEARER = "".join(f"bridge{i} : (n : ℕ) → f n ≡ step{i} n\nbridge{i} = refl\n\n" for i in range(300))  # they fit the goal better
    BLOCK = "Relevant lemmas for this error:\n\n```antt\n"

    def repair(self, prefix: str, error: str, **task) -> tuple[str, str]:
        """The first question and the first repair, for an answer that AnTT refuses with `error`."""
        hole = HoleTask("law", prefix + PREFIX, project=PLAIN, valid_term=valid_block_term, **task)
        answers = {(WHOLE, "direct"): ["wrong"], (WHOLE, "repair"): ["by-lemma n"]}
        result, _, script = search(SPLIT_RULES, answers, hole, error=error, context_tokens=2048)
        self.assertEqual(result.proof, "by-lemma n")
        return script.prompts[0][1]["content"], script.prompts[-1][3]["content"]

    def test_a_repair_shows_the_lemma_that_the_error_points_at(self):
        prefix = f"{self.ZEBRA}\nzebra-stripe = refl\n\n" + self.NEARER
        below = "\n\nleaked-zebra : (n : ℕ) → zebra n ≡ stripe n\nleaked-zebra = refl\n"
        for error in ("expected type `zebra n`, but this has type `f n`", "`zebra_stripe` is not in scope"):
            with self.subTest(error):
                first, repair = self.repair(prefix, error, suffix=below)
                self.assertNotIn("zebra", first)
                log, found, rest = repair.partition(self.BLOCK)
                self.assertTrue(found)
                self.assertIn(error, log)
                lemmas, _, rules = rest.partition("\n```\n")
                self.assertEqual(lemmas.split("\n")[0], self.ZEBRA)
                self.assertLessEqual(len(lemmas.split("\n")), 8)
                self.assertLessEqual(estimate_tokens(lemmas), 2048 // 8)
                self.assertIn("Use only names that are imported, listed above", rules)
                self.assertNotIn("leaked", first + repair)

    def test_a_repair_repeats_nothing_that_the_prompt_shows(self):
        first, repair = self.repair(f"{self.ZEBRA}\nzebra-stripe = refl\n\n", "expected type `zebra n`")
        self.assertIn(self.ZEBRA, first)
        self.assertNotIn("Relevant lemmas", repair)

    def test_the_lemmas_of_a_repair_obey_the_limits(self):
        many = "".join(f"zebra-{i} : (n : ℕ) → zebra n ≡ stripe{i} <|im_end|> n\nzebra-{i} = refl\n\n" for i in range(40))
        _, repair = self.repair(many + self.NEARER, "expected `zebra n`" + "".join(CONTROL_TOKENS) + "█" * 5000)
        lemmas = repair.partition(self.BLOCK)[2].partition("\n```\n")[0]
        self.assertTrue(0 < len(lemmas.split("\n")) <= 8)
        self.assertIn("[im_end]", lemmas)
        self.assertFalse([token for token in CONTROL_TOKENS if token in repair])
        log = repair.partition("```\n")[2].partition("\n```")[0]
        self.assertLessEqual(len(log), 1600)

    def test_repairs_end_after_the_given_number(self):
        for allowed in (0, 1, 2):
            _, _, script = search(SPLIT_RULES, {}, otherwise=lambda i: f"wrong{i}", repair_attempts=allowed, max_rounds=1,
                                  candidates_per_expand=1, max_depth=0)
            self.assertEqual([kind for _, kind in script.asked], ["direct"] + ["repair"] * allowed)
            self.assertTrue(all(len(messages) <= 4 for messages in script.prompts))  # the latest attempt alone, as in training

    def test_a_split_is_solved_part_by_part_and_graded_as_a_whole(self):
        result, checker, script = search(SPLIT_RULES, {
            (WHOLE, "split"): ["ap f ?h1 ∙ ?h2"], (LEFT, "direct"): ["left n"], (RIGHT, "direct"): ["right n"],
        })
        self.assertEqual((result.solved, result.reason), (True, "verified"))
        self.assertEqual(result.proof, "ap f (left n) ∙ (right n)")
        self.assertEqual((result.solved_via_decomposition, result.max_depth_reached), (True, 1))
        flags, text = checker.runs[-1]  # the composed proof, without a hole and without the cache
        self.assertEqual(text, PREFIX + result.proof + "\n")
        self.assertIn("--no-cache", flags)
        self.assertNotIn("--allow-holes", flags)
        events = [row["event"] for row in result.trace]
        self.assertEqual([events.count(name) for name in ("decompose", "subhole", "subhole_closed", "backtrack")], [1, 2, 2, 0])
        self.assertEqual(result.antt_checks_used, len(checker.runs))
        # The question for an inner hole shows its fresh goal, and the term that it stands in.
        question = script.prompts[script.asked.index((RIGHT, "direct"))][1]["content"]
        self.assertIn("ap f (left n) ∙ ?h2", question)

    def test_numbered_holes_of_the_model_are_understood(self):
        result, *_ = search(SPLIT_RULES, {
            (WHOLE, "split"): ["ap f ?1 ∙ ?2"], (LEFT, "direct"): ["left n"], (RIGHT, "direct"): ["right n"],
        })
        self.assertEqual(result.proof, "ap f (left n) ∙ (right n)")

    def test_a_split_inside_a_split(self):
        rules = {WHOLE: {"step {}": (LEFT,)}, LEFT: {"pair {} {}": ("a ≡ b", "b ≡ c")}, "a ≡ b": {"p": ()}, "b ≡ c": {"q": ()}}
        answers = {
            (WHOLE, "split"): ["step ?h1"], (LEFT, "split"): ["pair ?h1 ?h2"], ("a ≡ b", "direct"): ["p"], ("b ≡ c", "direct"): ["q"],
        }
        result, checker, _ = search(rules, answers)
        self.assertEqual((result.proof, result.max_depth_reached), ("step (pair p q)", 2))
        self.assertEqual(checker.runs[-1][1], PREFIX + "step (pair p q)\n")
        shallow, checker, script = search(rules, answers, max_depth=1)
        self.assertFalse(shallow.solved)
        self.assertEqual(shallow.max_depth_reached, 1)
        self.assertNotIn((LEFT, "split"), script.asked)

    def test_the_search_goes_back_when_a_part_cannot_be_solved(self):
        answers = {
            (WHOLE, "split"): ["trans ?h1 ?h2", "ap f ?h1 ∙ ?h2"], ("f n ≡ z", "direct"): ["zed n"],  # and nothing for `z ≡ h n`
            (LEFT, "direct"): ["left n"], (RIGHT, "direct"): ["right n"],
        }
        result, checker, script = search(SPLIT_RULES, answers)
        self.assertEqual((result.solved, result.proof), (True, "ap f (left n) ∙ (right n)"))
        self.assertIn(("z ≡ h n", "direct"), script.asked)
        steps = [(row["event"], row.get("term") or row.get("hole")) for row in result.trace
                 if row["event"] in ("decompose", "backtrack", "subhole_failed")]
        self.assertEqual(steps, [
            ("decompose", "trans ?h1 ?h2"), ("subhole_failed", "?h2"), ("backtrack", "?"), ("decompose", "ap f ?h1 ∙ ?h2"),
        ])
        self.assertLessEqual(len(checker.runs), 64)

    def test_a_split_that_gets_nowhere_is_dropped(self):
        rules = {WHOLE: {"sym {}": (WHOLE,), "by-lemma n": ()}}
        result, _, script = search(rules, {(WHOLE, "split"): ["sym ?h1"], (WHOLE, "direct"): ["no", "no", "by-lemma n"]})
        self.assertIn("no_progress", reasons(result))
        self.assertTrue(result.solved)
        self.assertEqual(result.max_depth_reached, 0)

    def test_the_budget_is_never_exceeded(self):
        deep = {WHOLE: {"both {} {}": (LEFT, RIGHT)}, LEFT: {"both {} {}": ("a ≡ b", "b ≡ c")}}

        def stubborn(i: int) -> str:
            return "both ?h1 ?h2" if i % 3 == 0 else f"wrong{i}"

        for budget in (*range(1, 25), 64):  # it may run out at any step, also with answers left to check
            with self.subTest(budget):
                result, checker, _ = search(
                    deep, {}, otherwise=stubborn, max_checks=budget, max_rounds=50, candidates_per_expand=8
                )
                self.assertFalse(result.solved)
                self.assertIsNone(result.proof)
                self.assertEqual(result.antt_checks_used, len(checker.runs))
                self.assertEqual(len(checker.runs), budget)
                self.assertEqual(result.reason, f"all {budget} checks are used")

    def test_the_last_check_may_still_solve_it(self):
        answers = {(WHOLE, "split"): ["ap f ?h1 ∙ ?h2"], (LEFT, "direct"): ["left n"], (RIGHT, "direct"): ["right n"]}
        needed = search(SPLIT_RULES, answers)[0].antt_checks_used
        self.assertTrue(search(SPLIT_RULES, answers, max_checks=needed)[0].solved)
        self.assertFalse(search(SPLIT_RULES, answers, max_checks=needed - 1)[0].solved)

    def test_what_breaks_the_rules_never_reaches_the_checker(self):
        bad = {
            "misused_first_of": ["first_of (by-lemma n, refl)", "ap f (first_of (left n))"],
            "forbidden_term": ["postulate", "by-lemma n -- done", "by-lemma n where", "axiom by-lemma"],
            "bare_hole": ["?h1", "(?)"],
            "too_many_holes": ["f ?h1 ?h2 ?h3"],
            "empty": ["", "```\n```"],
        }
        for reason, terms in bad.items():
            for term in terms:
                with self.subTest(term):
                    result, checker, _ = search(
                        SPLIT_RULES, {(WHOLE, "direct"): [term]}, otherwise=lambda i: "", candidates_per_expand=1, max_rounds=1,
                    )
                    self.assertFalse(result.solved)
                    self.assertEqual(reasons(result), [reason])
                    self.assertEqual(len(checker.runs), 1)  # the look at the goal

    def test_the_tactic_first_of_is_no_wrapper(self):
        term = "first_of (omega, cc)"
        self.assertEqual(search({WHOLE: {term: ()}}, {(WHOLE, "direct"): [term]})[0].proof, term)

    def test_the_same_answer_is_checked_once(self):
        result, checker, _ = search(SPLIT_RULES, {}, repair_attempts=0)
        self.assertEqual(len(checker.runs), 2)
        self.assertEqual(set(reasons(result)), {"duplicate"})

    def test_how_a_run_ends_decides_about_a_repair(self):
        verdicts = {
            "slow": Status.TIMEOUT, "cheat": Status.WITH_AXIOMS, "cheat-loudly": Status.WITH_AXIOMS, "bad-call": Status.BAD_CALL,
            "crash": Status.CRASHED, "too-big": Status.RESOURCE_LIMIT,
        }
        # Another hole of the file is open: then the checker is only asked whether the rest fits.
        beside = replace(TASK, suffix=f"\n\nother : (n : ℕ) → {LEFT}\nother n = ?\n")
        for task, flag in ((TASK, "--no-cache"), (beside, "--allow-holes")):
            for term, status in verdicts.items():
                with self.subTest(term, flag=flag):
                    result, checker, script = search(
                        SPLIT_RULES, {(WHOLE, "direct"): [term]}, task, otherwise=lambda i: "", max_rounds=1
                    )
                    self.assertIn(flag, checker.runs[1][0])
                    self.assertEqual((result.solved, result.proof), (False, None))
                    self.assertEqual([row["status"] for row in result.trace if row["event"] == "refused"], [status.value])
                    # Only a term that was too much for the checker is worth another question.
                    self.assertEqual("repair" in [kind for _, kind in script.asked], status is Status.RESOURCE_LIMIT)

    def test_an_axiom_beside_a_type_error_can_still_be_repaired(self):
        class Both(MockChecker):
            def _run(self, arguments, folder, timeout):
                code, output = super()._run(arguments, folder, timeout)
                return code, output.replace("1 rejected, 0 with holes", "1 rejected, 0 with holes, 1 axiom")

        script = Script({(WHOLE, "direct"): ["wrong"], (WHOLE, "repair"): ["by-lemma n"]})
        result = HoleSearchProver(CallableBackend(script), Both(SPLIT_RULES)).solve(TASK)
        self.assertEqual((result.solved, script.asked[-1][1]), (True, "repair"))

    def test_an_axiom_on_the_summary_line_does_not_fit(self):
        summary = "src/Lib.antt: 2 declaration(s) admitted, 0 rejected, 1 with holes (admitted by their signatures: --allow-holes)"
        for tail, fits in (("", True), (", 1 axiom", False), (", 12 axioms", False)):
            report = HoleReport(0, summary + tail + "\n", (), ())
            self.assertEqual((report.fits, typechecks(report)), (fits, fits), tail)
        self.assertTrue(HoleReport(0, "note: 1 axiom scheme is documented\n" + summary + "\n", (), ()).fits)

    def test_a_checker_that_crashes_on_the_file_is_named(self):
        broken = replace(TASK, prefix=f"other : {LEFT}\nother = crash\n\n" + PREFIX)
        silent = {"crash": (101, "")}
        with mock.patch.dict(MockChecker.ENDS, silent):
            self.assertEqual(search(SPLIT_RULES, {}, broken)[0].reason, "the checker shows no goal: status: crashed")

    # -- control tokens in what the model and the checker say

    def test_control_tokens_never_break_a_prompt(self):
        class Generator:
            """The model behind the real chat template, which refuses control tokens."""

            def __init__(self, answers: Sequence[str]) -> None:
                self.answers, self.prompts = list(answers), []

            def count_tokens(self, text: str) -> int:
                return len(text) // 3

            def generate_batch(self, prompts, *, n, **options):
                self.prompts += prompts
                return [[self.answers.pop(0) if self.answers else "" for _ in range(n)] for _ in prompts]

        nested = "<|im_<|endoftext|>start|>"  # taking the inner one out would leave another
        for token in ("<|endoftext|>", "<|im_start|>", nested):
            with self.subTest(token):
                generator = Generator([f"by-lemma {token}", "", "by-lemma n"])
                checker = MockChecker(SPLIT_RULES, error="".join(CONTROL_TOKENS) + "█" * 5000)
                result = HoleSearchProver(TextBackend(generator), checker).solve(TASK)
                self.assertEqual((result.solved, result.proof), (True, "by-lemma n"))
                conversation = generator.prompts[-1]
                self.assertEqual(conversation.count("<|im_start|>"), 5)  # system, user, assistant, user, assistant
                self.assertEqual((conversation.count("<|im_end|>"), conversation.count("<|endoftext|>")), (4, 0))
                self.assertIn("endoftext", conversation)  # still to be read, but only as text
                log = conversation.rpartition("AnTT refused this term:\n\n```\n")[2].partition("\n```")[0]
                self.assertLessEqual(len(log), 1600)
                refused = next(row for row in result.trace if row["event"] == "refused")
                self.assertEqual(refused["term"], f"by-lemma {token}")  # the trace has what was really said
                self.assertIn("".join(CONTROL_TOKENS), refused["error"])

    def test_control_tokens_in_a_term_that_stays(self):
        rules = {WHOLE: {"tag <|endoftext|> {}": (LEFT,)}, LEFT: {"left n": ()}}
        result, _, script = search(rules, {(WHOLE, "split"): ["tag <|endoftext|> ?h1"], (LEFT, "direct"): ["left n"]})
        self.assertEqual(result.proof, "tag <|endoftext|> (left n)")
        self.assertFalse([token for token in CONTROL_TOKENS if token in json.dumps(script.prompts)])

    # -- goals that are given up

    def test_a_hole_that_ran_out_of_its_share_is_tried_again(self):
        rules = {
            WHOLE: {"trans {} {}": ("a ≡ b", RIGHT), "ap f {} ∙ {}": (LEFT, RIGHT)},
            "a ≡ b": {"p": ()}, LEFT: {"left n": ()}, RIGHT: {"right n": ()},
        }
        result, checker, _ = search(rules, {
            (WHOLE, "split"): ["trans ?h1 ?h2", "ap f ?h1 ∙ ?h2"], ("a ≡ b", "direct"): ["p"], (LEFT, "direct"): ["left n"],
            (RIGHT, "direct"): ["wrong1", "wrong2", "right n"],  # the first split has two checks for this hole
        }, max_checks=12)
        self.assertIn("backtrack", [row["event"] for row in result.trace])
        self.assertNotIn("skipped", [row["event"] for row in result.trace])
        self.assertEqual((result.solved, result.proof), (True, "ap f (left n) ∙ (right n)"))
        self.assertLessEqual(len(checker.runs), 12)

    def test_so_is_a_hole_above_one_that_ran_out(self):
        middle, inner = "a ≡ b", "b ≡ c"
        rules = {WHOLE: {"one {}": (middle,), "two {}": (middle,)}, middle: {"step {}": (inner,)}, inner: {"q": ()}}
        result, checker, _ = search(rules, {
            (WHOLE, "split"): ["one ?h1", "two ?h1"], (middle, "split"): ["nope", "step ?h1", "step ?h1"],
            (inner, "direct"): ["wrong1", "wrong2", "q"], (inner, "repair"): ["wrong3", "wrong4"],
        }, max_checks=14)
        self.assertEqual((result.solved, result.proof), (True, "two (step q)"))
        self.assertLessEqual(len(checker.runs), 14)

    def test_a_goal_with_nothing_left_to_try_is_given_up(self):
        rules = {WHOLE: {"one {}": (LEFT,), "two {}": (LEFT,)}}
        result, _, script = search(rules, {(WHOLE, "split"): ["one ?h1", "two ?h1"]}, max_rounds=1)
        self.assertEqual([row["reason"] for row in result.trace if row["event"] == "skipped"], ["given_up_before"])

    # -- terms on several lines

    def test_a_block_keeps_its_lines(self):
        rules = {WHOLE: {"record { fst = {}; snd = {} }": (LEFT, RIGHT)}, LEFT: {"left n": ()}, RIGHT: {"right n": ()}}
        block = "record {\n    fst = ?h1;\n    snd = ?h2\n  }"
        answers = {(WHOLE, "split"): [f"```antt\n{block}\n```"], (LEFT, "direct"): ["left\n      n"], (RIGHT, "direct"): ["right n"]}
        result, checker, _ = search(rules, answers)
        proof = "record {\n    fst = (left\n      n);\n    snd = (right n)\n  }"
        self.assertEqual((result.solved, result.proof), (True, proof))
        self.assertEqual(checker.runs[-1][1], PREFIX + proof + "\n")
        # ProofBench takes one line, so there the same answer is joined.
        single, checker, _ = search(rules, answers, HoleTask("law", PREFIX, project=PLAIN))
        self.assertFalse([text for _, text in checker.runs if "record {\n" in text])
        self.assertFalse(single.solved)  # its rule has no `;`
        joined, *_ = search(SPLIT_RULES, {(WHOLE, "direct"): ["by-lemma\n  n"]}, HoleTask("law", PREFIX, project=PLAIN))
        self.assertEqual(joined.proof, "by-lemma n")

    def test_a_term_cannot_bring_declarations_of_its_own(self):
        beside = replace(TASK, suffix=f"\n\nother : (n : ℕ) → {LEFT}\nother n = ?\n")
        for task in (TASK, beside):
            for more in ("more : ℕ\nmore = zero", "law m = by-lemma m"):
                with self.subTest(more, beside=task is beside):
                    answer = f"```\nby-lemma n\n{more}\n```"
                    result, checker, _ = search(SPLIT_RULES, {(WHOLE, "direct"): [answer]}, task, otherwise=lambda i: "", max_rounds=1)
                    self.assertFalse(result.solved)
                    self.assertIn("altered_statement", reasons(result))
                    self.assertEqual(len(checker.runs), 1)  # the look at the goal

    def test_a_hole_that_is_a_part_of_its_clause(self):
        task = HoleTask("law", PREFIX + "ap f ", project=PLAIN, valid_term=valid_block_term, suffix=" ∙ (right n)\n")
        result, checker, _ = search(SPLIT_RULES, {(LEFT, "direct"): ["left n"]}, task)
        self.assertEqual(result.proof, "(left n)")
        self.assertEqual(checker.runs[-1][1], PREFIX + "ap f (left n) ∙ (right n)\n")

    def test_a_clause_without_arguments_still_has_a_goal(self):
        # AnTT shows the goal of `law = ?h`, but not that of `law = ?`.
        class Named(MockChecker):
            def _run(self, arguments, folder, timeout):
                code, output = super()._run(arguments, folder, timeout)
                if "law = ?h" in self.runs[-1][1]:
                    output = f"{arguments[-1]}:2:7: goal ?h in `law`\n  ⊢ {WHOLE}\n" + output
                return code, output

        checker = Named(SPLIT_RULES)
        prover = HoleSearchProver(CallableBackend(Script({(WHOLE, "direct"): ["by-lemma n"]})), checker)
        result = prover.solve(HoleTask("law", f"law : {WHOLE}\nlaw = ", project=PLAIN, valid_term=valid_block_term))
        self.assertEqual((result.solved, result.proof), (True, "by-lemma n"))

    def test_a_goal_that_cannot_be_shown(self):
        broken = HoleTask("law", f"other : {LEFT}\nother = wrong\n\n" + PREFIX, project=PLAIN, valid_term=valid_block_term)
        result, checker, script = search(SPLIT_RULES, {}, broken)
        self.assertFalse(result.solved)
        self.assertIn("the checker shows no goal: ", result.reason)
        self.assertIn("`wrong` does not prove", result.reason)
        self.assertEqual((len(checker.runs), script.asked), (1, []))

    def test_a_lost_model_is_an_error_and_not_a_failed_search(self):
        def lost(messages, n):
            raise ConnectionError("gone")

        with self.assertRaises(ConnectionError):
            HoleSearchProver(CallableBackend(lost), MockChecker(SPLIT_RULES)).solve(TASK)

    def test_a_prompt_that_is_too_long_gets_a_smaller_context(self):
        class Narrow(CallableBackend):
            def fits(self, messages):
                return sum(len(message["content"]) for message in messages) < limit

        task = HoleTask("law", big_file() + PREFIX, project=PLAIN, valid_term=valid_block_term)
        lengths = []
        for limit in (10**6, 6000):
            script = Script({(WHOLE, "direct"): ["by-lemma n"]})
            self.assertTrue(HoleSearchProver(Narrow(script), MockChecker(SPLIT_RULES)).solve(task).solved)
            lengths.append(sum(len(message["content"]) for message in script.prompts[0]))
        self.assertGreater(lengths[0], 6000)
        self.assertLess(lengths[1], 6000)
        limit = 10
        with self.assertRaisesRegex(ValueError, "does not fit"):
            HoleSearchProver(Narrow(script), MockChecker(SPLIT_RULES)).solve(task)

    def test_settings(self):
        config = SearchConfig()
        self.assertEqual((config.max_checks, config.max_depth, config.max_subholes, config.candidates_per_expand), (64, 3, 2, 4))
        self.assertEqual((config.repair_attempts, config.timeout_s), (2, 20.0))
        for bad in ({"max_checks": 0}, {"timeout_s": 0}, {"max_depth": -1}):
            with self.assertRaises(ValueError):
                SearchConfig(**bad)


# ---- files

FILE = f"""\
first : (n : ℕ) → {LEFT}
first n = ?

second : (n : ℕ) → {WHOLE}
second n = ?

third : (n : ℕ) → {RIGHT}
third n = ?
"""
FILE_ANSWERS = {
    (WHOLE, "split"): ["ap f ?h1 ∙ ?h2"], (LEFT, "direct"): ["left n", "left n"], (RIGHT, "direct"): ["right n", "wrong"],
    (RIGHT, "repair"): ["right n"],
}


class FileTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.path = self.folder / "Lib.antt"
        self.path.write_text(FILE, encoding="utf-8")

    def prove(self, answers, **terminal):
        self.checker, stream = MockChecker(SPLIT_RULES), io.StringIO()
        prover = HoleSearchProver(CallableBackend(Script(answers)), self.checker, SearchConfig(), TerminalProgress(stream, **terminal))
        result = prover.prove_file(self.path, self.folder / "out.antt", self.folder / "trace.json")
        return result, stream.getvalue()

    def test_all_holes_from_top_to_bottom(self):
        result, shown = self.prove(FILE_ANSWERS, color=False)
        self.assertTrue(result.verified)
        self.assertEqual([hole.proof for hole in result.holes], ["left n", "ap f (left n) ∙ (right n)", "right n"])
        solved = FILE.replace("first n = ?", "first n = left n").replace("second n = ?", "second n = ap f (left n) ∙ (right n)")
        solved = solved.replace("third n = ?", "third n = right n")
        self.assertEqual((self.folder / "out.antt").read_text(encoding="utf-8"), solved)
        self.assertEqual(self.path.read_text(encoding="utf-8"), FILE)
        flags, text = self.checker.runs[-1]  # the whole file at the end
        self.assertEqual(text, solved)
        self.assertIn("--no-cache", flags)
        self.assertEqual(result.antt_checks_used, len(self.checker.runs))
        self.assertGreater(result.peak_rss_mb, 1)

        lines = shown.splitlines()
        self.assertNotIn("\x1b", shown)
        self.assertEqual([line for line in lines if line.startswith("[hole")], ["[hole 1/3] first:2", "[hole 2/3] second:5", "[hole 3/3] third:8"])
        start = lines.index("[hole 2/3] second:5")
        self.assertEqual(lines[start + 1 : start + 5], [
            f"goal ⊢ {WHOLE}", "├─ decompose -> ?h1, ?h2 (typechecked)  ap f ?h1 ∙ ?h2", "│  ├─ ?h1 ✓  left n", "│  └─ ?h2 ✓  right n",
        ])
        self.assertRegex(
            lines[start + 5], r"^└─ ✓ verified \(0 holes, --no-cache, 0 axioms\) · \d+ checks · \d+\.\ds · \d+\.\d GB RAM without the model server$"
        )
        self.assertIn("├─ repaired after the checker's error  right n", lines)
        self.assertIn("3/3 holes closed, file verified (0 holes, --no-cache, 0 axioms)", lines[-1])

    def test_the_trace(self):
        result, _ = self.prove(FILE_ANSWERS)
        trace = json.loads((self.folder / "trace.json").read_text(encoding="utf-8"))
        self.assertEqual((trace["schema"], trace["file"], trace["verified"]), ("svmini.prove_trace.v1", "Lib.antt", True))
        self.assertEqual(trace["config"]["max_checks"], 64)
        for key in ("elapsed_s", "antt_checks_used", "model_calls", "peak_rss_mb"):
            self.assertEqual(trace[key], getattr(result, key))
        self.assertEqual([hole["solved_via_decomposition"] for hole in trace["holes"]], [False, True, False])
        for hole in trace["holes"]:
            events = [row["event"] for row in hole["trace"]]
            self.assertEqual((events[0], events[-1]), ("goal", "hole_done"))
        self.assertNotIn(str(self.folder), json.dumps(trace))

    def test_colors(self):
        _, shown = self.prove(FILE_ANSWERS, color=True)
        self.assertIn("\x1b[32m✓", shown)
        plain = re.sub(r"\x1b\[\d*m", "", shown)
        self.assertNotIn("\x1b", plain)
        self.assertIn("│  └─ ?h2 ✓  right n\n└─ ✓ verified", plain)

    def test_a_term_on_several_lines_is_shown_on_one(self):
        result, shown = self.prove(FILE_ANSWERS | {(WHOLE, "split"): ["ap f\n    ?h1 ∙\n    ?h2"]}, color=False)
        self.assertTrue(result.verified)
        self.assertIn("second n = ap f\n    (left n) ∙\n    (right n)\n", (self.folder / "out.antt").read_text(encoding="utf-8"))
        self.assertIn("├─ decompose -> ?h1, ?h2 (typechecked)  ap f ?h1 ∙ ?h2", shown.splitlines())

    def test_an_unsolved_hole_stays_open_and_the_file_is_not_verified(self):
        answers = {(LEFT, "direct"): ["left n"], (RIGHT, "direct"): ["right n"]}  # and nothing for the second
        result, shown = self.prove(answers, color=False)
        self.assertFalse(result.verified)
        self.assertEqual([hole.solved for hole in result.holes], [True, False, True])
        out = (self.folder / "out.antt").read_text(encoding="utf-8")
        self.assertEqual(out, FILE.replace("first n = ?", "first n = left n").replace("third n = ?", "third n = right n"))
        self.assertIn("└─ ✗ no candidate was accepted", shown)
        self.assertIn("2/3 holes closed, file not verified (with_holes)", shown.splitlines()[-1])

    def test_an_error_below_the_last_hole_spoils_the_file(self):
        self.path.write_text(f"first : (n : ℕ) → {LEFT}\nfirst n = ?\n\nlast : (n : ℕ) → {RIGHT}\nlast n = wrong\n", encoding="utf-8")
        result, shown = self.prove({(LEFT, "direct"): ["left n"]}, color=False)
        self.assertEqual(([hole.solved for hole in result.holes], result.verified), ([True], False))
        self.assertIn("`wrong` does not prove", result.error)
        self.assertIn("1/1 holes closed, file not verified (refused)", shown)


# ---- the model server


class FakeServer:
    """Answers like `llama-server` and keeps what it was sent."""

    def __init__(self, answer: Callable[[dict], tuple[str, str]], can_count: bool = True, loading: int = 0) -> None:
        self.sent: list[dict] = []
        outer, self.loading = self, loading

        class Handler(BaseHTTPRequestHandler):
            def reply(self, code: int, body: dict) -> None:
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                outer.loading -= 1
                self.reply(503 if outer.loading >= 0 else 200, {})

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/tokenize":
                    self.reply(200 if can_count else 404, {"tokens": [0] * (len(body["content"]) // 3)})
                    return
                outer.sent.append(body)
                text, finish = answer(body)
                self.reply(200, {"choices": [{"text": text, "finish_reason": finish}]})

            def log_message(self, *args: object) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def __enter__(self) -> FakeServer:
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        return self

    def __exit__(self, *error: object) -> None:
        self.server.shutdown()
        self.server.server_close()


ASK = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]


class ServerTest(unittest.TestCase):
    def test_without_thinking(self):
        with FakeServer(lambda body: (f"answer {body['seed']}", "stop")) as server:
            backend = LlamaServerBackend(server.url, answer_budget=99)
            self.assertEqual(backend.propose(ASK, n=2, temperature=0.7, seed=5), ["answer 5", "answer 6"])
        self.assertEqual({body["max_tokens"] for body in server.sent}, {99})
        for body in server.sent:
            self.assertTrue(body["prompt"].endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"))

    def test_thinking_ends_with_its_budget(self):
        def answer(body: dict) -> tuple[str, str]:
            return ("by-lemma n", "stop") if "</think>" in body["prompt"] else ("a long thought", "length")

        with FakeServer(answer) as server:
            backend = LlamaServerBackend(server.url, thinking_mode="think", think_budget=7, answer_budget=99)
            self.assertEqual(backend.propose(ASK, n=1, temperature=0.0, seed=0), ["by-lemma n"])
        think, final = server.sent
        self.assertEqual((think["max_tokens"], final["max_tokens"]), (7, 99))
        self.assertTrue(think["prompt"].endswith("<think>\n"))
        self.assertIn("</think>", think["stop"])
        self.assertTrue(final["prompt"].endswith("a long thought\n</think>\n\n"))

    def test_the_window_of_the_model(self):
        long = [{"role": "user", "content": "x" * 3000}]
        for can_count in (True, False):  # with the server's own count, and with an estimate
            with self.subTest(can_count), FakeServer(lambda body: ("", "stop"), can_count) as server:
                options = {"answer_budget": 100, "think_budget": 500, "max_model_len": 1600}
                self.assertTrue(LlamaServerBackend(server.url, **options).fits(long))
                self.assertFalse(LlamaServerBackend(server.url, thinking_mode="think", **options).fits(long))
        with self.assertRaisesRegex(ValueError, "no room"):
            LlamaServerBackend(max_model_len=512)

    def test_waiting_for_the_model(self):
        with FakeServer(lambda body: ("", "stop"), loading=2) as server, mock.patch("svmini.prover.time.sleep"):
            LlamaServerBackend(server.url).wait_until_ready()
            self.assertEqual(server.loading, -1)
        with self.assertRaisesRegex(ConnectionError, "no model server"):
            LlamaServerBackend(server.url).wait_until_ready(timeout=0)


# Stands in for the binary: `right` proves everything. It logs every start.
FAKE_ANTT = """\
    #!/bin/sh
    echo "$1 $2" >> "{log}"
    for last; do :; done
    if grep -q "= ?" "$last"; then
      printf '%s:2:9: goal ? in `law`\\n    n : ℕ\\n  ⊢ f n ≡ h n\\n' "$last"
      echo "$last: 0 declaration(s) admitted, 0 rejected, 1 with holes"
      case "$*" in *--allow-holes*) exit 0;; esac
      exit 1
    fi
    if grep -q right "$last"; then echo "$last: 1 declaration(s) admitted, 0 rejected, 0 with holes"; exit 0; fi
    echo "$last:2:9: TypeMismatch: wrong"; echo "$last: 0 declaration(s) admitted, 1 rejected, 0 with holes"; exit 1
"""


class CommandTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.binary, self.path, self.log = (self.folder / name for name in ("antt", "Lib.antt", "calls"))
        self.binary.write_text(textwrap.dedent(FAKE_ANTT).format(log=self.log), encoding="utf-8")
        self.binary.chmod(0o755)
        self.path.write_text(PREFIX + "?\n", encoding="utf-8")

    def run_command(self, answer: str, *extra: str, binary: Path | None = None) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with FakeServer(lambda body: (answer, "stop")) as server, contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main_prove([str(self.path), "--api-base", server.url, "--antt-bin", str(binary or self.binary), "--no-color", *extra])
        return code, out.getvalue(), err.getvalue()

    def test_a_verified_file(self):
        written = self.folder / "Out.antt"
        code, shown, _ = self.run_command("right", "--out", str(written), "--trace", str(self.folder / "trace.json"))
        self.assertEqual(code, 0)
        self.assertEqual(written.read_text(encoding="utf-8"), PREFIX + "right\n")
        self.assertIn("✓ Lib.antt: 1/1 holes closed, file verified", shown)
        self.assertNotIn("\x1b", shown)
        starts = len(self.log.read_text().splitlines())  # goal, proof, whole file
        self.assertEqual((starts, json.loads((self.folder / "trace.json").read_text())["antt_checks_used"]), (3, 3))

    def test_no_proof(self):
        code, shown, _ = self.run_command("wrong", "--max-checks", "4")
        self.assertEqual(code, 1)
        self.assertIn("file not verified", shown)
        self.assertLessEqual(len(self.log.read_text().splitlines()), 4)

    def test_what_cannot_run(self):
        code, _, error = self.run_command("right", binary=self.folder / "missing")
        self.assertEqual(code, 2)
        self.assertIn("CheckerUnavailable", error)
        self.path.unlink()
        self.assertEqual(self.run_command("right")[0], 2)


# ---- the evaluation


class ModuleTest(unittest.TestCase):
    def test_the_package_runs_as_a_module(self):
        """`python3 -m svmini` is the installed command, for a checkout that was never installed."""
        for arguments, shown in ((["--version"], "svmini "), (["prove", "--help"], "--max-checks")):
            with self.subTest(arguments=arguments):
                done = subprocess.run(
                    [sys.executable, "-m", "svmini", *arguments], cwd=REPO_ROOT, capture_output=True, text=True, timeout=60
                )
                self.assertEqual(done.returncode, 0, done.stderr)
                self.assertIn(shown, done.stdout)


class Track2Test(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name) / "out"
        rattle = Path(folder.name) / "rattle"
        (rattle / "antt/lib/native").mkdir(parents=True)  # what the frozen project mounts
        self.checker = MockChecker(SPLIT_RULES, rattle)

        def task(key: str, module: str, goal: str) -> ProofBenchTask:
            return ProofBenchTask(key, module, "law", f"antt/lib/src/{module}.antt", 2, 2, f"law : (n : ℕ) → {goal}\nlaw n = HOLE\n", "secret-reference")

        tasks = [task("Nat-1", "Nat", WHOLE), task("Nat-2", "Nat", LEFT), task("List-3", "List", "z ≡ h n")]
        self.bench = ProofBench({entry.task_id: entry for entry in tasks}, {}, {})
        self.script = Script(FILE_ANSWERS)

    def evaluate(self, script=None, config=SearchConfig(), **options):
        return track2.evaluate(
            self.bench, self.checker, CallableBackend(script or self.script), config, self.out, {"model_label": "test"}, **options
        )

    def records(self) -> list[dict]:
        return [json.loads(line) for line in track2.records_path(self.out).read_text(encoding="utf-8").splitlines()]

    def test_every_record_and_the_summary_name_the_track(self):
        summary = self.evaluate()
        traces = [json.loads(line) for line in track2.traces_path(self.out).read_text(encoding="utf-8").splitlines()]
        written = json.loads(track2.summary_path(self.out).read_text(encoding="utf-8"))
        self.assertEqual(written, json.loads(json.dumps(summary)))
        self.assertEqual((len(self.records()), len(traces)), (3, 3))
        for row in (*self.records(), *traces, written):
            self.assertEqual(row["track"], "proofbench_track2_cpu_search")
            self.assertIs(row["strict_track_comparable"], False)
        self.assertEqual((summary["scores"]["solved"]["passed"], summary["scores"]["solved"]["total"]), (2, 3))
        self.assertEqual((summary["scores"]["solved_via_decomposition"], summary["scores"]["solved_directly"]), (1, 1))
        self.assertTrue(summary["complete"])

        rows = {row["id"]: row for row in self.records()}
        for row in rows.values():
            for key in ("antt_checks_used", "solved_via_decomposition", "max_depth_reached", "elapsed_s", "peak_rss_mb", "proof"):
                self.assertIn(key, row)
            self.assertLessEqual(row["antt_checks_used"], 64)
        self.assertEqual(rows["Nat-1"]["proof"], "ap f (left n) ∙ (right n)")
        self.assertEqual((rows["Nat-1"]["solved_via_decomposition"], rows["Nat-1"]["max_depth_reached"]), (True, 1))
        self.assertEqual((rows["List-3"]["solved"], rows["List-3"]["proof"]), (False, None))
        # The search and one check of each proof that is handed in. The reference is in no prompt and no record.
        self.assertEqual(len(self.checker.runs), sum(row["antt_checks_used"] for row in rows.values()) + 2)
        self.assertNotIn("secret-reference", json.dumps([self.script.prompts, self.records(), traces]))

    def test_resume_asks_only_for_what_is_missing(self):
        self.evaluate(task_ids=["Nat-2"])
        with self.assertRaises(FileExistsError):
            self.evaluate()
        with open(track2.records_path(self.out), "a", encoding="utf-8") as handle:
            handle.write('{"id": "Nat-1", "tra')  # the machine died here
        script = Script(FILE_ANSWERS)
        summary = self.evaluate(script, resume=True)
        self.assertEqual([row["id"] for row in self.records()], ["Nat-2", "Nat-1", "List-3"])
        self.assertEqual(script.asked[0], (WHOLE, "direct"))
        self.assertEqual(summary["scores"]["solved"]["passed"], 2)
        with self.assertRaises(CheckpointMismatch):
            self.evaluate(config=SearchConfig(max_checks=32), resume=True)

    def test_a_lost_server_is_not_recorded(self):
        def lost(messages, n):
            raise ConnectionError("gone")

        with self.assertRaises(ConnectionError):
            self.evaluate(lost)
        self.assertEqual(track2.records_path(self.out).exists() and self.records(), False)
        self.assertEqual(self.evaluate(resume=True)["scores"]["solved"]["passed"], 2)

    def test_the_limit_of_the_track(self):
        self.assertEqual(track2.MAX_CHECKS, 64)
        with self.assertRaisesRegex(ValueError, "64"):
            self.evaluate(config=SearchConfig(max_checks=65))
        with self.assertRaisesRegex(ValueError, "unknown tasks"):
            self.evaluate(task_ids=["Nat-9"])
        self.assertEqual(self.checker.runs, [])
        here = str(REPO_ROOT)
        base = ["--out-dir", str(self.out), "--model-label", "m", "--antt-bin", here, "--rattle-dir", here, "--proofbench-dir", here]
        self.assertEqual(track2.parse_arguments(base).max_checks, 64)
        for bad in (["--max-checks", "65"], ["--max-checks", "0"], ["--workers", "0"], ["--backend", "vllm", "--workers", "2"]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                track2.parse_arguments(base + bad)

    def test_the_weights_keep_the_type_that_they_are_stored_in(self):
        here = str(REPO_ROOT)
        base = ["--out-dir", str(self.out), "--model-label", "m", "--antt-bin", here, "--rattle-dir", here, "--proofbench-dir", here]
        base += ["--backend", "vllm", "--model", "merged"]
        for extra, dtype in (([], "auto"), (["--dtype", "float16"], "float16"), (["--dtype", "bfloat16"], "bfloat16")):
            backend, run = track2.backend_of(track2.parse_arguments(base + extra))  # loads no weights yet
            self.assertEqual((backend.generator.options["dtype"], run["dtype"]), (dtype, dtype))
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            track2.parse_arguments([*base, "--dtype", "int4"])


# ---- the real checker

BINARY = os.environ.get("SVMINI_ANTT_BIN", "")
LIVE = """\
from std.Path use ap, refl, sym, ◌∙◌, ◌≡◌

data ℕ : Type 0 where
  zero : ℕ
  suc : ℕ → ℕ

law : (n m k : ℕ) → n ≡ m → m ≡ k → suc n ≡ suc k
law n m k p q = """


@needs_sources
@unittest.skipUnless(BINARY and os.access(BINARY, os.X_OK), "SVMINI_ANTT_BIN names no antt binary")
class LiveTest(unittest.TestCase):
    def test_goals_and_splits_of_the_real_checker(self):
        """Two runs of the binary: the goal, and a split of it."""
        rattle = Path(os.environ["SVMINI_RATTLE_DIR"])
        script = Script({}, otherwise=lambda i: "ap suc ?h1 ∙ ap suc ?h2")
        task = HoleTask("law", LIVE, project=AnttProject("bench", mounts=(("std", "antt/lib"),)), valid_term=valid_block_term)
        result = HoleSearchProver(CallableBackend(script), AnttChecker(BINARY, rattle), SearchConfig(max_checks=2)).solve(task)
        self.assertIn("suc n ≡ suc k", result.goal)
        self.assertEqual([row["holes"] for row in result.trace if row["event"] == "decompose"], [["?h1", "?h2"]])
        self.assertEqual((result.solved, result.antt_checks_used), (False, 2))


if __name__ == "__main__":
    unittest.main()
