"""The extractor shows what a proof needs, and nothing that must stay hidden."""
from __future__ import annotations

from dataclasses import replace
from statistics import median
import unittest

from support import load_bench, needs_sources, sources

from svmini.extractor import (
    ANTT_GUIDE, BLOCK_RULES, HOLE_NAMES, MAX_FEEDBACK_CHARS, ExtractorOptions, blank_comments, build_interactive_messages,
    build_strict_messages, build_strict_repair_messages, cut_at_hole, extract_context, format_strict_repair_message,
    has_hole, parse, states_a_fact,
)

FILE = """\
-- A file with every kind of item.
from Prim.Native.Nat use ℕ, suc,
  ◌+◌, ◌≤◌
use std.List as L
pub mod Child
infixl 6 ◌⊕◌

{- a comment {- in a comment -}
hidden : ℕ -}
pub data Tree {ℓ} (A : Type ℓ) : Type ℓ where
  leaf : Tree A
  node : Tree A → A → Tree A → Tree A

record Pair (A B : Type 0) : Type 0 where
  first : A
  second : B

abbrev pub Small : ℕ → Type 0
Small n = n ≤ 5

abbrev long : ℕ → ℕ
long 0 = 1
long 1 = 2
long (suc (suc n)) = 77

unfoldable pub size {ℓ} : {A : Type ℓ} → Tree A → ℕ
size leaf = 0
size (node l _ r) = suc (size l + size r)

one_law : (n : ℕ) → n ≤ n
one_law n = proof_of_one n

mod _ {A : Type 0} (x : A) where
  two_law : (n m : ℕ)
    → n ≤ m → n ≤ suc m
  two_law n m h =
    proof_of_two h

  open_law : (n : ℕ) → n ≤ suc n
  open_law 0 = clause_above_a_hole
  open_law (suc n) = HOLE_Nat-7

  target_law {ℓ} : (n m : ℕ) → n ≤ m → n + 0 ≤ m
  unfolding size
  target_law 0 m h = first_clause h
  target_law (suc n) m h = HOLE_Nat-9

  after_law : (n : ℕ) → n ≤ n
  after_law n = proof_below n
"""

RECORD = """\
from Rattle.checks.crate.given use equal-given

abbrev pub equal {𝓁} : equal-given {𝓁, _}
equal = record {
  loop-i = λ now. (now.i ≤ 32) × Same now.a now.b;
  loop-i-measure = ?;
}
"""


class ParserTest(unittest.TestCase):
    def test_kinds_and_names(self):
        items = [(item.kind, item.name) for item in parse(FILE).items]
        self.assertEqual(
            items,
            [
                ("import", ""), ("import", ""), ("child", "Child"), ("fixity", ""), ("data", "Tree"), ("record", "Pair"),
                ("definition", "Small"), ("definition", "long"), ("definition", "size"), ("definition", "one_law"),
                ("block", "_"),
            ],
        )
        block = parse(FILE).items[-1]
        self.assertEqual([item.name for item in block.children], ["two_law", "open_law", "target_law", "after_law"])
        self.assertEqual(len(block.children[2].clauses), 2)
        self.assertEqual(len(block.children[2].unfolding), 1)

    def test_comments_keep_their_place(self):
        blank = blank_comments(FILE)
        self.assertEqual(len(blank), len(FILE))
        self.assertNotIn("hidden", blank)
        self.assertEqual(blank_comments("a--b -- c"), "a--b     ")

    def test_closed_signature_takes_the_blocks_parameters(self):
        file = parse(FILE)
        item = next(item for item in file.walk() if item.name == "two_law")
        self.assertIn("{A : Type 0} (x : A) → (n m : ℕ)", file.closed_signature(item))

    def test_header_covers_the_rest_of_the_file(self):
        file = parse("mod proofs ⦃t : Target⦄ where\n\nf : ℕ\nf = 1\n")
        self.assertEqual([item.kind for item in file.items], ["header", "definition"])
        self.assertEqual(file.closed_signature(file.items[1]).split(), "f : ⦃t : Target⦄ → ℕ".split())

    def test_holes(self):
        for text in ("?", "f ?goal", "(HOLE)", "HOLE_Nat-88", "{! refl !}"):
            self.assertTrue(has_hole(text), text)
        for text in ("get_elem? a i", "-- ?", "WHOLE", "a?b"):
            self.assertFalse(has_hole(text), text)

    def test_facts(self):
        self.assertTrue(states_a_fact("f : (n : ℕ) → n ≤ n"))
        self.assertTrue(states_a_fact("f : (n : ℕ) → (n ≤ n) × (0 ≤ n)"))
        self.assertFalse(states_a_fact("f : (n : ℕ) → n ≤ 5 → ℕ"))


class ContextTest(unittest.TestCase):
    def setUp(self):
        self.context = extract_context(FILE, "HOLE_Nat-9")
        self.text = self.context.render()

    def test_imports_types_and_signatures_are_kept(self):
        for part in (
            "from Prim.Native.Nat use ℕ, suc,\n  ◌+◌, ◌≤◌", "use std.List as L", "infixl 6 ◌⊕◌", "node : Tree A → A → Tree A → Tree A",
            "second : B", "abbrev pub Small : ℕ → Type 0\nSmall n = n ≤ 5", "unfoldable pub size {ℓ} : {A : Type ℓ} → Tree A → ℕ",
            "mod _ {A : Type 0} (x : A) where", "open_law : (n : ℕ) → n ≤ suc n",
        ):
            self.assertIn(part, self.text)

    def test_bodies_of_definitions_are_dropped(self):
        self.assertNotIn("size (node", self.text)
        self.assertNotIn("77", self.text)  # an `abbrev` of three clauses gives its signature alone
        self.assertIn("abbrev long : ℕ → ℕ", self.text)

    def test_nothing_masked_and_nothing_below_the_target(self):
        for part in ("clause_above_a_hole", "HOLE", "after_law", "proof_below", "hidden"):
            self.assertNotIn(part, self.text)

    def test_the_goal_shows_all_clauses_up_to_the_hole(self):
        self.assertEqual(
            self.context.target,
            "mod _ {A : Type 0} (x : A) where\n"
            "  target_law {ℓ} : (n m : ℕ) → n ≤ m → n + 0 ≤ m\n  unfolding size\n"
            "  target_law 0 m h = first_clause h\n  target_law (suc n) m h = ?",
        )

    def test_examples_are_finished_proofs_above_the_target(self):
        self.assertEqual(len(self.context.examples), 2)
        self.assertIn("proof_of_one", self.context.examples[0])
        self.assertIn("proof_of_two", self.context.examples[1])

    def test_at_most_five_examples_and_the_nearest_ones(self):
        laws = "".join(f"law{i} : {i} ≤ {i}\nlaw{i} = proof{i}\n\n" for i in range(9))
        context = extract_context(laws + "goal : 1 ≤ 2\ngoal = ?\n")
        self.assertEqual([example.split()[-1] for example in context.examples], [f"proof{i}" for i in range(4, 9)])

    def test_budget_drops_far_signatures_first_and_keeps_types(self):
        laws = "".join(f"law{i} : (n : ℕ) → n + {i} ≤ n + {i}\nlaw{i} n = proof{i} n\n\n" for i in range(400))
        text = "data T : Type 0 where\n  t : T\n\n" + laws + "goal : 1 ≤ 2\ngoal = ?\n"
        context = extract_context(text, options=ExtractorOptions(max_tokens=900, count_tokens=lambda part: len(part) // 2))
        self.assertLessEqual(len(context.render()) // 2, 900)
        self.assertGreater(context.omitted, 100)
        self.assertIn("data T", context.declarations)
        self.assertIn("law399 :", context.declarations)
        self.assertNotIn("law0 :", context.declarations)
        self.assertGreaterEqual(len(context.examples), 3)

    def test_a_record_field(self):
        context = extract_context(RECORD)
        self.assertTrue(context.target.startswith("abbrev pub equal"))
        self.assertIn("loop-i = λ now.", context.target)
        self.assertTrue(context.target.endswith("loop-i-measure = ?\n}"))

    def test_the_hole_must_be_clear(self):
        with self.assertRaises(ValueError):
            extract_context(FILE)  # two holes and no word on which
        with self.assertRaises(ValueError):
            cut_at_hole("a = b\n")
        with self.assertRaises(ValueError):
            extract_context("f : ?\n")


class PromptTest(unittest.TestCase):
    def setUp(self):
        self.context = extract_context(FILE, "HOLE_Nat-9")

    def test_strict_prompt_states_the_rules_and_holds_no_checker_output(self):
        text = "\n".join(message["content"] for message in build_strict_messages(self.context))
        for part in (ANTT_GUIDE, "One line", "No comments, no semicolons", "Never `first_of (...)`", "axiom", "steps, mod"):
            self.assertIn(part, text)
        for part in ("declaration(s) admitted", "goal ?", "expected type", "⊢"):
            self.assertNotIn(part, text)

    def test_guide_covers_the_tactics(self):
        for word in ("rw", "simp", "omega", "grind", "grind_qf", "cc", "search", "subst", "ap", "sym", "∙", "elim", "record", "Native", "Unary"):
            self.assertIn(word, ANTT_GUIDE)

    def test_repair_message_cuts_the_log(self):
        log = "".join(chr(0x4E00 + i) for i in range(5000))
        message = format_strict_repair_message(log)
        self.assertIn(log[:MAX_FEEDBACK_CHARS], message)
        self.assertNotIn(log[MAX_FEEDBACK_CHARS], message)
        self.assertEqual(MAX_FEEDBACK_CHARS, 1600)
        self.assertIn("src/Lib.antt:3:1: short", format_strict_repair_message("src/Lib.antt:3:1: short"))
        first = build_strict_messages(self.context)
        self.assertEqual([m["role"] for m in build_strict_repair_messages(first, "refl", log)], ["system", "user", "assistant", "user"])

    def test_interactive_prompt_holds_the_checkers_words(self):
        output = "src/Lib.antt:40:26: goal ? in `target_law`\n    n : ℕ\n  ⊢ suc n + 0 ≤ m\n"
        text = build_interactive_messages(self.context, output)[1]["content"]
        self.assertIn(output, text)
        with self.assertRaises(ValueError):
            build_interactive_messages(self.context, "src/Lib.antt: 3 declaration(s) admitted")

    def test_a_named_hole_is_the_one_that_is_asked_for(self):
        opened = replace(self.context, target=self.context.target[:-1] + "le-trans ?h1 ?h2", hole="?h2")
        text = build_interactive_messages(opened, "goal ?h2 in `target_law`\n  ⊢ suc n ≤ m")[1]["content"]
        self.assertIn("-- Goal: replace ?h2\n", text)
        self.assertIn("the AnTT term that replaces `?h2`", text)
        self.assertNotIn("`?`", text)

    def test_a_split_is_asked_with_the_names_that_antt_reads_as_holes(self):
        text = build_interactive_messages(self.context, "goal ? in `target_law`\n  ⊢ suc n ≤ m", split=True)[1]["content"]
        self.assertTrue(all(f"`{name}`" in text for name in HOLE_NAMES))
        self.assertTrue(all(has_hole(f"law = {name}") and not name[1:].isdigit() for name in HOLE_NAMES))

    def test_a_rattle_proof_may_stand_on_several_lines(self):
        text = build_strict_messages(self.context, BLOCK_RULES)[1]["content"]
        self.assertIn("several lines", text)
        self.assertNotIn("One line", text)


@needs_sources
class RealFilesTest(unittest.TestCase):
    def test_every_proofbench_view(self):
        bench = load_bench()
        self.assertEqual(len(bench.tasks), 100)
        for task in bench.tasks.values():
            view = bench.views[task.view]
            context = extract_context(view, f"HOLE_{task.task_id}")
            text = "\n".join(message["content"] for message in build_strict_messages(context))
            self.assertNotIn("HOLE", text, task.task_id)
            self.assertTrue(context.target.endswith("= ?"), task.task_id)
            self.assertIn(task.law.strip("«»"), context.target)
            if len(task.reference) >= 12:
                self.assertNotIn(task.reference, text, task.task_id)
            # No clause of a masked law is shown, even if only its last one is masked.
            below = view[view.index(f"HOLE_{task.task_id}") + len(f"HOLE_{task.task_id}") :]
            self.assertFalse([line for line in below.splitlines() if len(line) > 60 and line in text], task.task_id)

    def test_large_files_shrink_by_half_or_more(self):
        ratios = {
            task.task_id: len(extract_context(task.source).render()) / len(task.source)
            for task in load_bench().tasks.values() if len(task.source) > 9000
        }
        large = {key: ratio for key, ratio in ratios.items() if len(load_bench().tasks[key].source) > 13000}
        self.assertGreater(len(large), 20)
        self.assertLessEqual(max(large.values()), 0.5, max(large, key=large.get))
        self.assertLessEqual(median(ratios.values()), 0.4)

    def test_rattle_proof_with_generated_goals(self):
        text = (sources()[2] / "proofs/curve/proofs/Lib.antt").read_text(encoding="utf-8")
        position = text.index("omega only (one, two, three)")
        context = extract_context(text[:position] + "?" + text[position + 28 :])
        self.assertEqual(context.target_name, "long_division")
        self.assertIn("mod proofs ⦃this_target : ThisTarget⦄ where", context.imports)
        self.assertNotIn("is_quotient", context.render())


if __name__ == "__main__":
    unittest.main()
