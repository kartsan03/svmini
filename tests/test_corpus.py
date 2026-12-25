"""The training corpus: splits, broken proofs, the replay, the shares, and one small build with the real checker."""
from __future__ import annotations

from collections import Counter
import contextlib
import io
import json
import os
from pathlib import Path
import random
import tempfile
import unittest

from support import REPO_ROOT, load_tokenizer, needs_sources, sources, tokenizer_path

import build_s1_corpus
from svmini.antt_checker import AnttChecker, AnttProject, Status, valid_block_term
from svmini.corpus import (
    LEGACY_NAME, MUTANT_KINDS, SHARE_TOLERANCE, SHARES, BuildError, Mutant, RecordingChecker, Repair, SourceFile, allocation,
    break_and_repair, check_files, check_shares, compound_parts, decompose, goals_of_file, make_skeleton, mixed, mutants, plain_text,
    repair_conversation, replay_record, replay_rows, sanitize_legacy, skeletons, supervised_answers, tasks_of,
)
from svmini.eval_engine import repair_messages
from svmini.extractor import HOLE_NAMES, build_strict_messages, format_strict_repair_message, retrieve_error_lemmas
from svmini.leakage import ForbiddenIndex, audit_training_records, read_jsonl
from svmini.masking import MaskingError, tokenize_conversation, verify_conversation_mask

needs_antt = unittest.skipUnless(os.environ.get("SVMINI_ANTT_BIN"), "set SVMINI_ANTT_BIN to the antt binary")
needs_v1 = unittest.skipUnless(os.environ.get("SVMINI_V1_CONVERSATIONS_PATH"), "set SVMINI_V1_CONVERSATIONS_PATH")

# term, its first split, the subterms that close the split
SPLITS = [
    (
        "sym (add-comm a b) ∙ ap suc (mul-comm a b)", "?h1 ∙ ?h2",
        ["sym (add-comm a b)", "ap suc (mul-comm a b)"],
    ),
    ("ap (λ x. x + 1) (mul-comm a b)", "ap (λ x. x + 1) ?h1", ["mul-comm a b"]),
    ("subst (λ n. n ≤ m) (add-comm a b) (le-add a b)", "subst (λ n. n ≤ m) ?h1 ?h2", ["add-comm a b", "le-add a b"]),
    (
        "elim x [ inl h ↦ le-suc (f h) | inr k ↦ g (h k) ]", "elim x [ inl h ↦ ?h1 | inr k ↦ ?h2 ]",
        ["le-suc (f h)", "g (h k)"],
    ),
    ("(le-trans p q, λ h. absurd (n h))", "(?h1, ?h2)", ["le-trans p q", "λ h. absurd (n h)"]),
    (
        "record { fst = le-trans p q; snd = sym (add-comm a b) }", "record { fst = ?h1; snd = ?h2 }",
        ["le-trans p q", "sym (add-comm a b)"],
    ),
    (
        "let e : a ≡ b = add-comm x y in subst P e (f x)", "let e : a ≡ b = ?h1 in ?h2",
        ["add-comm x y", "subst P e (f x)"],
    ),
    ("λ i. p i ∙ ap (λ x. f x) (q i j)", "λ i. p i ∙ ?h1", ["ap (λ x. f x) (q i j)"]),
]


class SplitTest(unittest.TestCase):
    def test_first_split_of_every_form(self):
        for term, expected, answers in SPLITS:
            with self.subTest(term):
                first = skeletons(term)[0]
                self.assertEqual(first.term, expected)
                self.assertEqual([part.answer for part in first.parts], answers)

    def test_every_split_puts_the_term_back_together(self):
        for term, _, _ in SPLITS:
            for skeleton in skeletons(term):
                with self.subTest(skeleton.term):
                    self.assertIn(len(skeleton.holes), (1, 2))
                    self.assertEqual([name for name in HOLE_NAMES if name in skeleton.term], list(skeleton.holes))
                    text = skeleton.term
                    for name, part in zip(skeleton.holes, skeleton.parts):
                        text = text.replace(name, term[part.start : part.end])
                        self.assertIn(part.answer, term)
                    self.assertEqual(text, term)
                    self.assertTrue(valid_block_term(skeleton.filled()), skeleton.filled())

    def test_inner_parts_come_after_outer_ones(self):
        forms = [part.form for part in compound_parts(SPLITS[0][0])]
        self.assertEqual(forms, ["path", "path", "sym", "ap"])

    def test_what_is_no_subproof_stays_closed(self):
        # Rules of a tactic, a motive, a type with a binder, a tactic alone, an untyped `let`, unbalanced brackets.
        for term in ("rw (← mul-comm a b, add-comm c d)", "omega only (add-comm a b)", "f x", "omega", "(sym (add-comm a b)"):
            self.assertEqual(skeletons(term), [], term)
        self.assertEqual([p.answer for p in compound_parts("subst (λ n. n ≤ m) p (le-add a b)")], ["le-add a b"])
        self.assertEqual([p.answer for p in compound_parts("let e = add-comm x y in f (g x y z)")], ["f (g x y z)", "g x y z"])

    def test_overlapping_parts_are_refused(self):
        outer, _, inner, _ = compound_parts(SPLITS[0][0])
        with self.assertRaises(ValueError):
            make_skeleton(SPLITS[0][0], [outer, inner])


class MutantTest(unittest.TestCase):
    def kinds(self, term: str) -> dict[str, list[str]]:
        found: dict[str, list[str]] = {}
        for mutant in mutants(term):
            found.setdefault(mutant.kind, []).append(mutant.term)
        return found

    def test_the_kinds(self):
        found = self.kinds("sym (add-comm a b) ∙ ap suc (mul-comm a b)")
        self.assertEqual(set(found), set(MUTANT_KINDS))
        self.assertEqual(found["too_weak"], ["refl"])
        self.assertIn("omega", found["wrong_tactic"])
        self.assertEqual(found["first_of"], ["first_of (sym (add-comm a b) ∙ ap suc (mul-comm a b), refl)"])
        self.assertIn("(add-comm a b) ∙ ap suc (mul-comm a b)", found["wrong_direction"])
        self.assertEqual(found["dropped_part"], ["sym (add-comm a b)", "ap suc (mul-comm a b)"])
        self.assertIn("(sym (add-comm a b)).trans (ap suc (mul-comm a b))", found["lean_syntax"])

    def test_directions_arguments_and_lean_habits(self):
        self.assertIn("rw (p, q) (f x)", self.kinds("rw (← p, q) (f x)")["wrong_direction"])
        self.assertIn("rw (← p) (f x)", self.kinds("rw (← p, q) (f x)")["dropped_part"])
        self.assertEqual(self.kinds("le_trans (f a) (g b)")["dropped_part"], ["le_trans (f a)"])
        self.assertIn("fun x => f (g x)", self.kinds("λ x. f (g x)")["lean_syntax"])
        self.assertIn("by omega", self.kinds("omega")["lean_syntax"])
        self.assertIn("rfl", self.kinds("refl")["lean_syntax"])

    def test_no_mutant_is_the_proof_and_every_kind_gets_its_turn_first(self):
        term = SPLITS[0][0]
        for start, kind in enumerate(MUTANT_KINDS):
            found = mutants(term, start)
            self.assertEqual(found[0].kind, kind)
            self.assertNotIn(term, [mutant.term for mutant in found])


class ReplayTest(unittest.TestCase):
    def row(self, **changes):
        old = LEGACY_NAME
        return {
            "id": f"{old}-lean-1", "family": "lean_proof", "split": "train", "verified": True, "teacher_model": None,
            "verifier": "kernel", "rights": {"training_allowed": True},
            "messages": [
                {"role": "system", "content": f"You prove theorems for {old.capitalize()}.Impl."},
                {"role": "user", "content": f'{{"schema": "{old}.extract.v1"}} theorem one_more : True := by'},
                {"role": "assistant", "content": f"exact {old.upper()}.trivial"},
            ],
        } | changes

    def test_the_old_name_goes_everywhere(self):
        mixed_case = "Open" + "Proto"
        self.assertEqual(sanitize_legacy(f"open {mixed_case}.Impl"), "open SVMini.Impl")
        self.assertEqual(sanitize_legacy({f"{LEGACY_NAME}.v1": [LEGACY_NAME.upper(), 3, None]}), {"svmini.v1": ["SVMINI", 3, None]})
        record = replay_record(self.row())
        self.assertNotIn(LEGACY_NAME, json.dumps(record).lower())
        self.assertIn("svmini.extract.v1", record["messages"][1]["content"])
        self.assertFalse(build_s1_corpus.breaks_hygiene(plain_text(record)))
        self.assertTrue(build_s1_corpus.breaks_hygiene(plain_text(self.row())))

    def test_only_rows_that_the_project_wrote_and_checked(self):
        rows = [
            self.row(), self.row(teacher_model="other"), self.row(verified=False), self.row(split="test"),
            self.row(rights={"training_allowed": False}), self.row(family="operation_admission"),
        ]
        self.assertEqual(replay_rows(rows)["lean_proof"], rows[:1])
        self.assertEqual(replay_rows(rows, held_out="theorem one_more : True := by")["lean_proof"], [])

    @needs_v1
    def test_every_real_row_comes_out_clean(self):
        families = replay_rows(read_jsonl(os.environ["SVMINI_V1_CONVERSATIONS_PATH"]))
        self.assertTrue(all(len(rows) >= 40 for rows in families.values()), {name: len(rows) for name, rows in families.items()})
        for rows in families.values():
            for row in rows:
                self.assertFalse(build_s1_corpus.breaks_hygiene(plain_text(replay_record(row))), row["id"])


class ShareTest(unittest.TestCase):
    def test_forty_forty_fifteen_five(self):
        self.assertEqual(allocation(4000), {"pure_antt": 1600, "rattle_proof": 1600, "error_fix": 600, "v1_replay": 200})
        for size in (40, 100, 333, 1001, 4000):
            counts = allocation(size)
            self.assertEqual(sum(counts.values()), size)
            for bucket, share in check_shares(counts).items():
                self.assertLessEqual(abs(share - SHARES[bucket]), SHARE_TOLERANCE)

    def test_a_wrong_mix_is_refused(self):
        for counts in ({}, {"pure_antt": 40, "rattle_proof": 40, "error_fix": 20}, {**allocation(100), "other": 1}):
            with self.assertRaises(BuildError):
                check_shares(counts)
        with self.assertRaises(ValueError):
            allocation(4)

    def test_drawing_by_weight(self):
        drawn = list(mixed({"a": iter("a" * 30), "b": iter("b" * 100)}, {"a": 3, "b": 1}))
        self.assertEqual(Counter(drawn[:40]), {"a": 30, "b": 10})
        self.assertEqual(len(drawn), 130)  # a stream that runs dry leaves its share to the other


LEMMAS = """\
from std.Nat use suc, zero, ℕ, ◌+◌
from std.Path use ap, refl, sym, ◌≡◌, ◌∙◌

suc-left : (m n : ℕ) → suc m + n ≡ suc (m + n)
suc-left m zero = refl
suc-left m (suc n) = ap suc (suc-left m n)

nothing-left : (n : ℕ) → zero + n ≡ n
nothing-left zero = refl
nothing-left (suc n) = ap suc (nothing-left n)

two-steps : (m n : ℕ) → suc m + n ≡ suc (m + (zero + n))
two-steps m n = suc-left m n ∙ ap (λ k. suc (m + k)) (sym (nothing-left n))
"""


@needs_sources
@needs_antt
class CheckerTest(unittest.TestCase):
    """Splits and refusals of one small lemma, with the real checker."""

    @classmethod
    def setUpClass(cls):
        rattle, _, _ = sources()
        cls.checker = AnttChecker(rattle_dir=rattle)
        index = ForbiddenIndex.build(*sources(), [])
        project = AnttProject("bench", mounts=(("std", "antt/lib"),))
        source = SourceFile("antt/lib/src/Example.antt", LEMMAS, "lib/std", index, project)
        cls.tasks = {task.item.name: task for task in tasks_of(source, True, 1)}
        cls.task = cls.tasks["two-steps"]

    def test_the_file_and_its_goals(self):
        tasks = list(self.tasks.values())
        self.assertEqual([task.key for task in check_files(self.checker, tasks)], [task.key for task in tasks])
        goals = goals_of_file(self.checker, tasks)
        self.assertEqual(set(goals), {task.key for task in tasks})
        self.assertIn("⊢ suc m + n ≡ suc (m + (0 + n))", goals[self.task.key])

    def test_a_split_that_the_checker_confirms(self):
        found = decompose(self.checker, self.task, 1)
        self.assertIn("⊢ suc m + n ≡ suc (m + (0 + n))", found.outer_goal)
        self.assertEqual(set(found.goals), set(found.skeleton.holes))
        self.assertTrue(all("⊢" in block for block in found.goals.values()))
        self.assertTrue(self.checker.grade_term(self.task.hole_task(), found.skeleton.filled()).accepted)

    def test_a_mistake_that_the_checker_refuses(self):
        found = break_and_repair(self.checker, self.task, MUTANT_KINDS.index("first_of"))
        self.assertEqual(found.mutant.kind, "first_of")
        self.assertIn("TacticRefused", found.log)

    def test_a_log_saves_runs_and_changes_nothing(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "checks.jsonl"
            runs = []
            for _ in range(2):
                checker = RecordingChecker(rattle_dir=self.checker.rattle_dir, log=log)
                runs.append((checker.grade_term(self.task.hole_task(), "refl").output, checker.live, checker.resumed))
        self.assertEqual([run[1:] for run in runs], [(1, 0), (0, 1)])
        self.assertEqual(runs[0][0], runs[1][0])


class OutDirTest(unittest.TestCase):
    def test_the_corpus_is_never_written_into_the_repository(self):
        flags = ("--rattle-dir", "--proofbench-dir", "--rat-sdk-dir", "--antt-bin", "--tokenizer-path", "--v1-conversations")
        arguments = [word for flag in flags for word in (flag, "missing")]
        with contextlib.redirect_stderr(io.StringIO()) as errors:
            self.assertEqual(build_s1_corpus.main([*arguments, "--out-dir", str(REPO_ROOT / "data")]), 2)
        self.assertIn("inside the repository", errors.getvalue())


@needs_sources
@needs_antt
@needs_v1
class MiniBuildTest(unittest.TestCase):
    """A corpus of 40, built by the command itself and audited here from its files alone."""

    @classmethod
    def setUpClass(cls):
        tokenizer_path()
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            code = build_s1_corpus.main(["--target-size", "40", "--out-dir", folder.name])
        if code:
            raise AssertionError(f"the build ended with {code}:\n{output.getvalue()}")
        cls.text = (Path(folder.name) / "train_s1.jsonl").read_text(encoding="utf-8")
        cls.manifest_text = (Path(folder.name) / "s1_manifest.json").read_text(encoding="utf-8")
        cls.records = [json.loads(line) for line in cls.text.splitlines()]
        cls.manifest = json.loads(cls.manifest_text)
        rattle, proofbench, rat_sdk = sources()
        cls.index = ForbiddenIndex.build(rattle, proofbench, rat_sdk, read_jsonl(REPO_ROOT / "benchmarks" / "dev_150.jsonl"))
        cls.checker = AnttChecker(rattle_dir=rattle)

    def of(self, *kinds: str) -> list[dict]:
        return [record for record in self.records if record["kind"] in kinds]

    def test_shares_modes_and_ids(self):
        counts = Counter(record["bucket"] for record in self.records)
        self.assertEqual(counts, allocation(40))
        self.assertEqual({name: row["count"] for name, row in self.manifest["buckets"].items()}, counts)
        self.assertEqual(len({record["id"] for record in self.records}), 40)
        modes = Counter(record["mode"] for record in self.records if record["bucket"] == "pure_antt")
        self.assertAlmostEqual(modes["strict"] / 16, 0.55, delta=0.05)
        self.assertTrue(self.of("decompose") and self.of("close_subhole") and self.of("record_field"))
        self.assertEqual(self.manifest["invariants"]["count"], sum(record.get("style") == "invariant" for record in self.records))
        self.assertGreaterEqual(self.manifest["invariants"]["count"], 1)

    def test_no_leak(self):
        report = audit_training_records(self.records, self.index)
        self.assertTrue(report.passed, report.violations[:3])

    def test_every_mask(self):
        tokenizer = load_tokenizer()
        for record in self.records:
            example = tokenize_conversation(tokenizer, record["messages"], max_length=6144, thinking_mode="none", verify=False)
            self.assertIsNotNone(example, record["id"])
            result = verify_conversation_mask(tokenizer, record["messages"], example.input_ids, example.labels)
            self.assertTrue(result.passed, (record["id"], result))
            self.assertEqual(len(example.assistant_spans), len(supervised_answers(record)))

    def test_clean_text_and_no_misused_first_of(self):
        self.assertNotIn(LEGACY_NAME, (self.text + self.manifest_text).lower())
        for record in self.records:
            self.assertFalse(build_s1_corpus.breaks_hygiene(plain_text(record)), record["id"])
            for answer in supervised_answers(record):
                self.assertNotIn("first_of", answer)
        self.assertFalse(build_s1_corpus.breaks_hygiene(self.manifest_text))

    def test_strict_prompts_hold_no_checker_output(self):
        for record in self.records:
            if record["mode"] == "strict":
                prompt = record["messages"][1]["content"]
                self.assertNotIn("The checker's context", prompt, record["id"])
            elif record["mode"] == "interactive":
                self.assertRegex(record["messages"][1]["content"], r"goal \?\w* in `[^\n]+`[\s\S]*⊢", record["id"])

    def original(self, record: dict):
        """The task that a record came from, found again in the checkout."""
        rattle, _, _ = sources()
        from svmini.corpus import TRAINING_NAMED_IMPLICITS, antt_sources, mathlib_sources
        from svmini.library import Libraries

        if not hasattr(type(self), "sources_by_path"):
            libraries = Libraries(rattle)
            found = [*antt_sources(libraries, self.index), *mathlib_sources(libraries, self.index)]
            type(self).sources_by_path = {source.path: source for source in found}
        source = self.sources_by_path[record["path"]]
        tasks = tasks_of(source, True, build_s1_corpus.SEED, max_implicits=TRAINING_NAMED_IMPLICITS)
        return next(task for task in tasks if f"/{task.key}" in f"{record['id']}/")

    def test_refusals_are_real(self):
        repairs = self.of("repair")
        self.assertEqual(len(repairs), 6)
        for record in random.Random(1).sample(repairs, 3):
            messages, hole = record["messages"], self.original(record).hole_task()
            self.assertEqual([message["role"] for message in messages], ["system", "user", "assistant", "user", "assistant"])
            self.assertIs(messages[2]["supervise"], False)
            refused = self.checker.grade_term(hole, messages[2]["content"])
            self.assertIs(refused.status, Status.REFUSED)
            lemmas = retrieve_error_lemmas(*self.original(record).prompt_source, messages[1]["content"], refused.output)
            self.assertEqual(messages[3]["content"], format_strict_repair_message(refused.output, lemmas))
            self.assertTrue(self.checker.grade_term(hole, messages[4]["content"]).accepted)

    def test_splits_are_real(self):
        splits = [record for record in self.of("decompose") if record["bucket"] == "pure_antt"]
        for record in splits[:2]:
            task = self.original(record)
            found = decompose(self.checker, task, build_s1_corpus.SEED)
            self.assertEqual(record["messages"][-1]["content"], found.skeleton.term)
            self.assertIn(found.outer_goal, record["messages"][1]["content"])
            for child in self.of("close_subhole"):
                if child["name"] == record["name"] and child["path"] == record["path"]:
                    name = f"?{child['id'].rsplit('/', 1)[1]}"
                    self.assertIn(found.goals[name], child["messages"][1]["content"])
                    self.assertIn(found.skeleton.term, child["messages"][1]["content"])
                    self.assertEqual(child["messages"][-1]["content"], found.skeleton.parts[found.skeleton.holes.index(name)].answer)

    def test_the_manifest_reports_the_checks(self):
        antt = self.manifest["antt"]
        checked = [record for record in self.records if record["bucket"] in ("pure_antt", "error_fix")]
        self.assertTrue(all(record["antt_verified"] for record in checked))
        self.assertEqual(antt["verified_records"], sum(record["antt_verified"] for record in self.records))
        self.assertGreater(antt["file_checks"]["accepted"], 0)
        self.assertGreater(antt["runs_of_the_binary"]["live"], 0)
        self.assertEqual(self.manifest["leakage_audit"]["violations"], 0)
        self.assertEqual(self.manifest["hygiene_scan"]["violations"], 0)
        self.assertEqual(self.manifest["mask_audit"]["percent"], 100)
        self.assertEqual(self.manifest["train_sha256"], build_s1_corpus.sha256(self.text.encode()))


class ErrorLemmaTest(unittest.TestCase):
    """The retry of a long file, with an invented refusal and without a checker."""

    ZEBRA = "zebra-stripe : (n : ℕ) → zebra n ≡ stripe n"
    FROZEN = "zebra-frozen : (n : ℕ) → zebra n ≡ frozen n"
    TEXT = (
        f"{ZEBRA}\nzebra-stripe n = stripes-of n\n\n{FROZEN}\nzebra-frozen n = secret-proof n\n\n"
        + "".join(f"bridge{i} : (n : ℕ) → f n ≡ step{i} n\nbridge{i} n = known{i} n\n\n" for i in range(400))
        + "law : (n : ℕ) → f n ≡ g n\nlaw n = sym (bridge7 n) ∙ ap suc (bridge8 n)\n\n"
        "leaked-zebra : (n : ℕ) → zebra n ≡ leaked n\nleaked-zebra n = known0 n\n"
    )

    def setUp(self):
        index = ForbiddenIndex(Path("/none"), Path("/none"))
        index.add("proofbench", "zebra-frozen", self.FROZEN, self.FROZEN)
        source = SourceFile("antt/lib/src/Example.antt", self.TEXT, "lib/std", index)
        self.task = next(task for task in tasks_of(source, True, 1) if task.item.name == "law")

    def conversation(self, log: str) -> list[dict]:
        return repair_conversation(self.task, Repair(Mutant("too_weak", "refl"), log), 1)

    def test_the_lemmas_for_the_error_are_read_and_only_the_fix_is_learnt(self):
        messages = self.conversation("TypeMismatch: expected `zebra n`, but this has type `f n`")
        self.assertNotIn("zebra", messages[1]["content"])
        block = messages[3]["content"].partition("Relevant lemmas for this error:\n\n```antt\n")[2].partition("\n```\n")[0]
        self.assertLessEqual({self.ZEBRA, self.FROZEN}, set(block.split("\n")))
        for hidden in ("secret-proof", "leaked", "stripes-of"):
            self.assertNotIn(hidden, "".join(message["content"] for message in messages))
        self.assertEqual([message.get("supervise", True) for message in messages if message["role"] == "assistant"], [False, True])
        self.assertEqual(supervised_answers({"messages": messages}), [self.task.answer])

        tokenizer = load_tokenizer()
        example = tokenize_conversation(tokenizer, messages, thinking_mode="none", verify=True)
        self.assertTrue(verify_conversation_mask(tokenizer, messages, example.input_ids, example.labels).passed)
        self.assertEqual(tokenizer.decode([label for label in example.labels if label >= 0]), f"{self.task.answer}<|im_end|>")
        self.assertIn(self.ZEBRA, tokenizer.decode(example.input_ids))

    def test_the_evaluator_asks_in_the_same_words(self):
        for log in ("expected `zebra n`", "expected `zebra n`" + "x" * 5000, "no word that helps"):
            messages = self.conversation(log)
            first = build_strict_messages(self.task.context(1))
            lemmas = retrieve_error_lemmas(*self.task.prompt_source, first[1]["content"], log)
            asked = repair_messages(first, "refl", log, "proofbench", "v2_strict", lemmas)
            self.assertEqual([message["content"] for message in messages[:-1]], [message["content"] for message in asked])
            self.assertEqual("Relevant lemmas" in messages[3]["content"], "zebra" in log)


class SupervisionTest(unittest.TestCase):
    MESSAGES = [
        {"role": "user", "content": "Prove it."}, {"role": "assistant", "content": "first_of (p, refl)", "supervise": False},
        {"role": "user", "content": "Refused."}, {"role": "assistant", "content": "p"},
    ]

    def test_the_broken_turn_has_no_label(self):
        tokenizer = load_tokenizer()
        example = tokenize_conversation(tokenizer, self.MESSAGES, thinking_mode="none", verify=True)
        learnt = tokenizer.decode([label for label in example.labels if label >= 0])
        self.assertEqual(learnt, "p<|im_end|>")
        self.assertIn("first_of (p, refl)", tokenizer.decode(example.input_ids))
        everything = tokenize_conversation(
            tokenizer, [{key: value for key, value in message.items() if key != "supervise"} for message in self.MESSAGES],
            thinking_mode="none", verify=True,
        )
        self.assertEqual(everything.input_ids, example.input_ids)
        self.assertFalse(verify_conversation_mask(tokenizer, self.MESSAGES, example.input_ids, everything.labels).passed)

    def test_a_conversation_without_a_supervised_turn_is_an_error(self):
        with self.assertRaises(MaskingError):
            tokenize_conversation(load_tokenizer(), self.MESSAGES[:2], thinking_mode="none")


if __name__ == "__main__":
    unittest.main()
