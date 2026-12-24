"""The grader accepts a proof only on clear evidence, and keeps the two ProofBench tracks apart."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
import textwrap
import time
import unittest

from support import load_bench, needs_sources, sources

from svmini.antt_checker import (
    BENCH_PROJECT, AnttChecker, AnttProject, CheckerUnavailable, HoleTask, ProofBenchSession, ProofBenchTrack,
    ProtocolViolation, Status, classify, goal_blocks, lint_term, parse_goals, statement_is_unchanged, term_of,
    unwrap_misused_first_of, valid_block_term, valid_proofbench_term,
)
from svmini.proofbench import FreezeError, ProofBench, ProofBenchTask, sha256

GOOD = (
    "src/Lib.antt: 9 declaration(s) admitted, 0 rejected, 0 with holes; native code enabled for the checks of 3 of the "
    "kernel item(s) this session admitted\n"
)
PREFIX = "from std.Nat use ℕ, ◌+◌\n\nlaw : (n : ℕ) → n + 0 ≡ n\nlaw n = "
TASK = HoleTask("law", PREFIX)
PLAIN = AnttProject("bench")  # mounts nothing, so it needs no checkout

# Stands in for the checker: answers by what the module holds, and logs how it was called.
FAKE = """\
    #!/bin/sh
    echo "$@" >> "{log}"
    for last; do :; done
    case "$1" in info) echo "n : ℕ"; exit 0;; esac
    summary() {{ echo "$last: $1 declaration(s) admitted, $2 rejected, $3 with holes$4"; }}
    if grep -q SLOW "$last"; then sleep 30; fi
    if grep -q LIMIT "$last"; then echo "ResourceLimit"; exit 3; fi
    if grep -q "= ?" "$last"; then
      printf '%s:4:9: goal ? in `law`\\n    n : ℕ\\n  ⊢ n + 0 ≡ n\\n' "$last"
      summary 0 0 1
      case "$*" in *--allow-holes*) exit 0;; esac
      exit 1
    fi
    if grep -q right "$last"; then summary 1 0 0; exit 0; fi
    echo "$PWD/$last:4:9: wrong"; summary 0 1 0; exit 1
"""


class ClassifyTest(unittest.TestCase):
    def test_a_full_confirmation_is_accepted(self):
        self.assertIs(classify(0, GOOD), Status.ACCEPTED)
        self.assertIs(classify(0, "src/Lib.antt:2:1: warning: unused\n" + GOOD), Status.ACCEPTED)

    def test_every_other_exit_code_is_refused(self):
        expected = {
            1: Status.REFUSED, 2: Status.BAD_CALL, 3: Status.RESOURCE_LIMIT, 101: Status.CRASHED, -9: Status.CRASHED, None: Status.TIMEOUT,
        }
        for code, status in expected.items():
            self.assertIs(classify(code, GOOD), status)  # whatever the output claims

    def test_holes(self):
        for line in (
            "src/Lib.antt: 8 declaration(s) admitted, 0 rejected, 1 with holes (1 hole; admitted by their signatures: --allow-holes)",
            "src/Lib.antt: 8 declaration(s) admitted, 0 rejected, 0 with holes, 1 with undetermined implicits",
            "src/Lib.antt: 8 declaration(s) admitted, 0 rejected, 0 with holes; 1 imported module has holes (see above)",
        ):
            self.assertIs(classify(0, line + "\n"), Status.WITH_HOLES, line)

    def test_axioms_in_any_wording(self):
        for text in (
            GOOD + "accepted:with-axioms\n",
            GOOD + "src/Lib.antt: what was checked declares or rests on 1 axiom, which nothing proves:\n",
            GOOD + "src/Lib.antt: what was checked declares or rests on 2 axioms, which nothing proves:\n",
            GOOD + "src/Lib.antt: axiom: Prim.Axiom.lem\n",
            "src/Lib.antt: 9 declaration(s) admitted, 0 rejected, 0 with holes, 1 axiom\n",
            "src/Lib.antt: 9 declaration(s) admitted, 0 rejected, 0 with holes, 12 axioms; native code enabled\n",
        ):
            self.assertIs(classify(0, text), Status.WITH_AXIOMS, text)

    def test_the_summary_must_be_there_and_be_clean(self):
        for text in (
            "", "all good\n", GOOD.replace("9 decl", "0 decl"), GOOD + GOOD, GOOD.replace("src/Lib", "src/Other"),
            "note: " + GOOD,  # quoted inside another line
        ):
            self.assertIs(classify(0, text), Status.NO_SUMMARY, text)
        for tail in ("; 1 error outside any declaration", "; stopped before the end of the file", "; not accepted: 1 imported module has errors"):
            self.assertIs(classify(0, f"src/Lib.antt: 9 declaration(s) admitted, 0 rejected, 0 with holes{tail}\n"), Status.REFUSED)
        self.assertIs(classify(0, "src/Lib.antt: 9 declaration(s) admitted, 1 rejected, 0 with holes\n"), Status.REFUSED)

    def test_goals(self):
        text = "src/Lib.antt:19:49: goal ? in `unit`\n    A : Type ℓ\n    u : A\n  ⊢ u ⊓ a ≡ a\nsrc/Lib.antt:20:3: goal ?two in `b`\n  ⊢ ℕ\n" + GOOD
        goals = parse_goals(text)
        self.assertEqual([(goal.line, goal.column, goal.hole, goal.declaration) for goal in goals], [(19, 49, "?", "unit"), (20, 3, "?two", "b")])
        self.assertEqual(goals[0].text, "    A : Type ℓ\n    u : A\n  ⊢ u ⊓ a ≡ a")
        blocks = goal_blocks(text)
        self.assertEqual(tuple(goal for goal, _ in blocks), goals)
        self.assertEqual("\n".join(block for _, block in blocks) + "\n" + GOOD, text)


class TermTest(unittest.TestCase):
    def test_proofbench_rule(self):
        for term in ("refl", "rw (add_comm n m) refl", "λ x. x", "a" * 800, "frommage ∙ data_of x"):
            self.assertTrue(valid_proofbench_term(term), term)
        bad = ["", "  ", "a" * 801, "a\nb", "a\tb", "refl -- done", "a; b", None, 3]
        bad += [
            f"x {word} y"
            for word in ("axiom", "axioms", "postulate", "where", "unproved", "from", "use", "pub", "data", "abbrev", "steps", "mod")
        ]
        for term in bad:
            self.assertFalse(valid_proofbench_term(term), term)

    def test_block_rule(self):
        self.assertTrue(valid_block_term("record {\n  a = 1;\n  b = f (x, y);\n}"))
        for term in ("record { a = ? }", "f x) (y", "(a", "a -- b", "{- a -}", "x where\n  y = 1", "{! a !}", "a\x00"):
            self.assertFalse(valid_block_term(term), term)

    def test_misused_first_of(self):
        self.assertEqual(unwrap_misused_first_of("first_of (add_comm n m, refl)"), "(add_comm n m)")
        self.assertEqual(unwrap_misused_first_of("ap suc (first_of (f (a, b), g)) ∙ h"), "ap suc ((f (a, b))) ∙ h")
        for term in ("first_of (omega, grind (h))", "first_of (assumption, cc)", "refl", "my_first_of (a, b)", "first_of (a, b"):
            self.assertEqual(unwrap_misused_first_of(term), term)
        self.assertTrue(lint_term("first_of (add_comm n m)"))
        self.assertTrue(lint_term("a; b"))
        self.assertEqual(lint_term("first_of (omega, cc)"), [])

    def test_altered_statements(self):
        self.assertEqual(term_of(TASK, PREFIX + "refl\n"), "refl")
        self.assertEqual(term_of(TASK, PREFIX + "refl"), "refl")
        self.assertIsNone(term_of(TASK, PREFIX.replace("n + 0 ≡ n", "n ≡ n") + "refl\n"))
        self.assertIsNone(term_of(TASK, "axiom cheat : ⊥\n" + PREFIX + "cheat\n"))
        self.assertTrue(statement_is_unchanged(TASK, "f (λ x. x)"))
        self.assertFalse(statement_is_unchanged(TASK, "refl\nother : ℕ\nother = 1"))
        self.assertFalse(statement_is_unchanged(TASK, "refl\nlaw m = refl"))


class RunTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.log = Path(folder.name) / "calls"
        binary = Path(folder.name) / "antt"
        binary.write_text(textwrap.dedent(FAKE).format(log=self.log), encoding="utf-8")
        binary.chmod(0o755)
        self.checker = AnttChecker(binary)
        self.task = HoleTask("law", PREFIX, project=PLAIN, timeout=20)

    def calls(self) -> list[str]:
        return self.log.read_text().splitlines() if self.log.exists() else []

    def test_accepted_and_refused(self):
        self.assertTrue(self.checker.grade_term(self.task, "right").accepted)
        self.assertEqual(self.calls(), ["check --no-cache --no-advice -j 1 src/Lib.antt"])
        result = self.checker.grade_term(self.task, "wrong")
        self.assertIs(result.status, Status.REFUSED)
        self.assertIn("<work>/src/Lib.antt:4:9: wrong", result.output)

    def test_hole_and_resource_limit(self):
        self.assertFalse(self.checker.grade_term(self.task, "?").accepted)
        self.assertIs(self.checker.grade_term(self.task, "LIMIT").status, Status.RESOURCE_LIMIT)

    def test_timeout_ends_the_checker(self):
        start = time.monotonic()
        result = self.checker.check_source(PREFIX + "SLOW\n", PLAIN, timeout=0.5)
        self.assertIs(result.status, Status.TIMEOUT)
        self.assertLess(time.monotonic() - start, 10)

    def test_refused_without_a_run(self):
        self.assertIs(self.checker.grade_term(self.task, "axiom right").status, Status.INVALID_TERM)
        altered = PREFIX.replace("n + 0", "n") + "right\n"
        self.assertIs(self.checker.grade_source(self.task, altered).status, Status.ALTERED_STATEMENT)
        block = HoleTask("law", PREFIX, project=PLAIN, valid_term=valid_block_term)
        self.assertIs(self.checker.grade_term(block, "right\nmore : ℕ\nmore = 1").status, Status.ALTERED_STATEMENT)
        self.assertEqual(self.calls(), [])
        self.assertTrue(self.checker.grade_source(self.task, PREFIX + "right\n").accepted)

    def test_goals_of_a_file_with_holes(self):
        report = self.checker.check_with_holes(PREFIX + "?\n", PLAIN)
        self.assertTrue(report.fits)
        self.assertIn("⊢ n + 0 ≡ n", report.goals[0].text)
        self.assertEqual(report.info, ("n : ℕ\n",))
        self.assertIn("--allow-holes", self.calls()[0])
        self.assertEqual(self.calls()[1], "info src/Lib.antt:4:9")

    def test_no_binary_is_an_error_and_not_a_verdict(self):
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(CheckerUnavailable):
            AnttChecker(Path(folder) / "antt").check_source("", PLAIN)

    def test_projects(self):
        self.assertEqual(AnttProject.from_json(BENCH_PROJECT.to_json()), BENCH_PROJECT)
        for bad in ({"module": "../x.antt"}, {"library": "/etc"}, {"mounts": (("std", "../std"),)}, {"module": "Lib.antt"}):
            with self.assertRaises(ValueError):
                AnttProject("bench", **bad)
        with self.assertRaises(ValueError):
            AnttProject.from_json({"antt_project": {"name": "a", "axioms": ["Prim.Axiom.lem"]}, "module": "src/Lib.antt"})


class TrackTest(unittest.TestCase):
    def setUp(self):
        RunTest.setUp(self)
        # Two tasks in the shape of the frozen ones. The checkout only has to hold the two mounted folders.
        rattle = self.log.parent / "rattle"
        (rattle / "antt/lib/native").mkdir(parents=True)
        self.checker = AnttChecker(self.checker.binary, rattle)
        tasks = {
            key: ProofBenchTask(key, "Nat", "law", "antt/lib/src/Nat.antt", 4, 4, PREFIX + "HOLE\n", "right") for key in ("Nat-1", "Nat-2")
        }
        views = {"Nat.txt": PREFIX + "HOLE_Nat-1\n"}
        self.bench = ProofBench(tasks, views, {"files": {"Nat.txt": sha256(views["Nat.txt"])}})

    calls = RunTest.calls

    def session(self, track: ProofBenchTrack, **options) -> ProofBenchSession:
        return ProofBenchSession(track, self.bench, self.checker, **options)

    def test_strict_forbids_the_checker_before_the_submission(self):
        session = self.session(ProofBenchTrack.STRICT_1PLUS1)
        for step in (
            lambda: session.search_check("Nat-1", "right"),
            lambda: session.search_goals("Nat-1"),
            lambda: session.search_source("Nat-1"),
            lambda: session.checker.check_source("", PLAIN),
            lambda: session.checker.check_with_holes(PREFIX + "?\n", PLAIN),
            session.feedback,
            lambda: session.submit_repairs({}),
        ):
            with self.assertRaises(ProtocolViolation):
                step()
        self.assertEqual(self.calls(), [])

    def test_strict_reads_the_frozen_views_alone(self):
        session = self.session(ProofBenchTrack.STRICT_1PLUS1)
        self.assertEqual(session.view("Nat.txt"), self.bench.views["Nat.txt"])
        for name in ("antt/lib/src/Nat.antt", "../Nat.txt", "freeze.json"):
            with self.assertRaises(ProtocolViolation):
                session.view(name)
        self.bench.views["Nat.txt"] += "answer"
        with self.assertRaises(FreezeError):
            session.view("Nat.txt")

    def test_strict_one_submission_and_one_patch(self):
        session = self.session(ProofBenchTrack.STRICT_1PLUS1)
        first = session.submit({"Nat-1": "right", "Nat-2": "wrong" + " x" * 300})
        self.assertEqual([first[key].accepted for key in ("Nat-1", "Nat-2")], [True, False])
        self.assertEqual(len(self.calls()), 2)
        with self.assertRaises(ProtocolViolation):
            session.checker.check_source("", PLAIN)  # not between the attempts either
        with self.assertRaises(ProtocolViolation):
            session.submit({"Nat-1": "right"})
        feedback = session.feedback()
        self.assertEqual(set(feedback), {"Nat-2"})
        self.assertLessEqual(len(feedback["Nat-2"]), 1600)
        with self.assertRaises(ProtocolViolation):
            session.submit_repairs({"Nat-1": "right", "Nat-2": "right"})
        second = session.submit_repairs({"Nat-2": "right"})
        self.assertTrue(all(result.accepted for result in second.values()))
        with self.assertRaises(ProtocolViolation):
            session.submit_repairs({"Nat-2": "right"})

    def test_a_missing_answer_fails(self):
        first = self.session(ProofBenchTrack.STRICT_1PLUS1).submit({"Nat-1": "right"})
        self.assertIs(first["Nat-2"].status, Status.INVALID_TERM)
        with self.assertRaises(ProtocolViolation):
            self.session(ProofBenchTrack.STRICT_1PLUS1).submit({"Nat-3": "right"})

    def test_search_has_a_budget_and_no_second_attempt(self):
        session = self.session(ProofBenchTrack.CPU_SEARCH, max_checks=2)
        self.assertIn("⊢", session.search_goals("Nat-1").goals[0].text)
        self.assertTrue(session.search_check("Nat-1", "right").accepted)
        with self.assertRaises(ProtocolViolation):
            session.search_check("Nat-1", "right")
        self.assertTrue(session.submit({"Nat-1": "right"})["Nat-1"].accepted)
        for step in (session.feedback, lambda: session.search_check("Nat-2", "right"), lambda: session.submit({})):
            with self.assertRaises(ProtocolViolation):
                step()


BINARY = os.environ.get("SVMINI_ANTT_BIN", "")


@needs_sources
@unittest.skipUnless(BINARY and os.access(BINARY, os.X_OK), "SVMINI_ANTT_BIN names no antt binary")
class LiveTest(unittest.TestCase):
    def test_references_pass_and_wrong_terms_do_not(self):
        checker = AnttChecker(BINARY, sources()[0])
        for key in ("Nat-88", "Int-236", "Fin-167", "List-200"):
            bench_task = load_bench().tasks[key]
            task = HoleTask.from_proofbench(bench_task)
            self.assertTrue(checker.grade_term(task, bench_task.reference).accepted, key)
            self.assertFalse(checker.grade_term(task, "?").accepted, key)
            self.assertTrue(checker.check_with_holes(task.prefix + "?\n").goals, key)


if __name__ == "__main__":
    unittest.main()
