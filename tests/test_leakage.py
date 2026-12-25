"""Every way for a benchmark task to get into the training data is caught."""
from __future__ import annotations

import contextlib
from functools import lru_cache
import io
import json
import os
from pathlib import Path
import tempfile
import unittest

from support import REPO_ROOT, load_bench, needs_sources, sources

import check_leakage
from svmini.leakage import (
    BLACKLISTED_FILES, RATTLEBENCH, ForbiddenIndex, alpha_canonicalize_antt_signature, audit_training_records,
    normalize_antt_signature, read_jsonl, signature_ngrams,
)

DEV_SET = REPO_ROOT / "benchmarks" / "dev_150.jsonl"
LAW = "pub add_swap {ℓ} : {A : Type ℓ} (n m k : ℕ) → n + (m + k) ≡ m + (n + k)"
CLEAN = {"id": "clean", "name": "my_law", "signature": "my_law : (t : Tree) → mirror (mirror t) ≡ t", "path": "gen/a.antt"}


def small_index() -> ForbiddenIndex:
    index = ForbiddenIndex(Path("/nowhere/rattle"), Path("/nowhere/rat-sdk"))
    index.add("proofbench", "add_swap", LAW)
    return index


@lru_cache(maxsize=1)
def full_index() -> ForbiddenIndex:
    """ProofBench and rat-sdk, as the later benchmarks were compared with them."""
    return ForbiddenIndex.build(*sources(), (), ())


def reasons(record: dict, index: ForbiddenIndex) -> set[str]:
    report = audit_training_records([record], index)
    assert report.passed == (not report.violations)
    return set(report.counts_by_reason)


class SignatureTest(unittest.TestCase):
    def test_normalizing(self):
        self.assertEqual(
            normalize_antt_signature("pub f {𝓁} : (n : Nat)   -> n <= n  -- why\n    {- {- -} -}"), "( n : ℕ ) → n ≤ n"
        )
        self.assertEqual(normalize_antt_signature("(n : ℕ) → n ≤ n"), "( n : ℕ ) → n ≤ n")

    def test_renaming_and_grouping_of_binders(self):
        same = [
            "f : (n m : ℕ) → n ≡ m", "g {ℓ} : (a : ℕ) (b : ℕ) → a ≡ b", "abbrev pub h : (x : ℕ) → (y : ℕ) -> x ≡ y",
        ]
        self.assertEqual({alpha_canonicalize_antt_signature(text) for text in same}, {"( v0 : ℕ ) ( v1 : ℕ ) → v0 ≡ v1"})
        different = alpha_canonicalize_antt_signature("f : (n m : ℕ) → m ≡ n")
        self.assertNotEqual(different, alpha_canonicalize_antt_signature(same[0]))

    def test_fields_and_free_names_are_not_renamed(self):
        text = alpha_canonicalize_antt_signature("f : (fst : A) → p.fst ≡ g fst")
        self.assertEqual(text, "( v0 : A ) → p . fst ≡ g v0")

    def test_ngrams(self):
        self.assertEqual(signature_ngrams("f : ℕ → ℕ"), frozenset())
        self.assertEqual(len(signature_ngrams("f : A → B → C → D")), 2)
        self.assertEqual(signature_ngrams("f : (n : ℕ) → n ≤ n"), signature_ngrams("g : (k : ℕ) → k ≤ k"))


class AuditTest(unittest.TestCase):
    def test_a_clean_record_passes(self):
        report = audit_training_records([CLEAN], small_index())
        self.assertTrue(report.passed)
        self.assertEqual((report.total_records, report.violations, report.counts_by_reason), (1, (), {}))

    def test_name(self):
        self.assertEqual(reasons(CLEAN | {"name": "add_swap"}, small_index()), {"name"})

    def test_renamed_statement(self):
        renamed = "other {𝓁} : {B : Type 𝓁} → (x : ℕ) (y z : ℕ) -> x + (y + z) ≡ y + (x + z)"
        self.assertEqual(reasons(CLEAN | {"signature": renamed}, small_index()), {"alpha_signature", "signature_ngrams"})

    def test_near_copy(self):
        near = "other {ℓ} : {A : Type ℓ} (n m k j : ℕ) → n + (m + k) ≡ m + (n + k)"
        self.assertEqual(reasons(CLEAN | {"signature": near}, small_index()), {"signature_ngrams"})

    def test_a_proof_inside_a_text(self):
        for field in ("text", "completion"):
            text = f"Some words.\n```antt\n{LAW}\nadd_swap n m k = omega\n```\n"
            self.assertIn("name", reasons({"id": "t", field: text}, small_index()))
        chat = {"id": "t", "messages": [{"role": "user", "content": f"{LAW}\nadd_swap n m k = omega\n"}]}
        self.assertIn("name", reasons(chat, small_index()))

    def test_a_signature_in_the_context_is_no_leak(self):
        self.assertEqual(reasons({"id": "t", "text": f"{LAW}\n\nmine : ℕ\nmine = 1\n"}, small_index()), set())

    def test_it_fails_closed(self):
        self.assertFalse(audit_training_records([], small_index()).passed)
        self.assertEqual(reasons({"id": "x", "path": "a.antt"}, small_index()), {"unauditable"})
        self.assertEqual(set(audit_training_records(["text"], small_index()).counts_by_reason), {"unauditable"})
        report = audit_training_records([CLEAN] * 50 + [CLEAN | {"name": "add_swap"}], small_index())
        self.assertFalse(report.passed)
        self.assertEqual(len(report.violations), 1)

    def test_rat_sdk_by_repository_and_path(self):
        self.assertEqual(reasons(CLEAN | {"repo": "fork/rat-sdk"}, small_index()), {"rat_sdk_source"})
        self.assertEqual(reasons(CLEAN | {"path": "x/rat-sdk/proofs/a.antt"}, small_index()), {"rat_sdk_source"})


@needs_sources
class RealIndexTest(unittest.TestCase):
    def test_both_names_of_a_linked_file(self):
        rattle = sources()[0]
        for alias, target in BLACKLISTED_FILES.items():
            self.assertEqual((rattle / alias).resolve(), (rattle / target).resolve())
            for path in (alias, target, f"rattle/{alias}", str(rattle / target)):
                self.assertEqual(reasons(CLEAN | {"path": path}, full_index()), {"blacklisted_path"}, path)
        self.assertEqual(reasons(CLEAN | {"path": "antt/lib/native/src/Nat.antt"}, full_index()), set())

    def test_a_new_link_to_a_blacklisted_file(self):
        with tempfile.TemporaryDirectory() as folder:
            link = Path(folder) / "Harmless.antt"
            os.symlink(sources()[0] / "antt/lib/src/Nat.antt", link)
            self.assertEqual(reasons(CLEAN | {"path": str(link)}, full_index()), {"blacklisted_realpath"})
            os.unlink(link)
            os.symlink(sources()[2] / "proofs/curve/proofs/Lib.antt", link)
            self.assertEqual(reasons(CLEAN | {"path": str(link)}, full_index()), {"rat_sdk_source"})

    def test_every_proofbench_law_by_name(self):
        tasks = load_bench().tasks.values()
        for task in tasks:
            self.assertIn("name", reasons(CLEAN | {"name": task.law.strip("«»")}, full_index()), task.task_id)
        self.assertEqual(len(tasks), 100)

    def test_a_renamed_proofbench_law(self):
        # `add_right_comm` of Nat with other names for everything.
        text = "swap_last : (first second third : Nat) -> first + second + third ≡ first + third + second"
        self.assertIn("alpha_signature", reasons(CLEAN | {"signature": text}, full_index()))

    def test_rat_sdk_declarations(self):
        self.assertIn("name", reasons(CLEAN | {"name": "long_division"}, full_index()))
        text = "quot : (a b c e : ℕ) → c * b + e ≡ a → e < b → a / b ≡ c"
        self.assertIn("alpha_signature", reasons(CLEAN | {"signature": text}, full_index()))

    def test_dev_records_join_the_index(self):
        index = ForbiddenIndex.build(*sources(), dev_records=[CLEAN])
        self.assertIn("name", reasons(CLEAN, index))
        self.assertIn("alpha_signature", reasons(CLEAN | {"name": "z", "signature": "z : (u : Tree) → mirror (mirror u) ≡ u"}, index))

    def test_rattlebench_joins_the_index_unasked(self):
        index = ForbiddenIndex.build(*sources())
        rows = read_jsonl(RATTLEBENCH)
        for row in rows:
            copy = CLEAN | {"name": "another", "signature": row["signature"], "closed_signature": row["closed_signature"]}
            self.assertIn("name", reasons(CLEAN | {"name": row["name"]}, index), row["id"])
            self.assertIn("alpha_signature", reasons(copy, index), row["id"])
        self.assertEqual(reasons(CLEAN, index), set())
        names = [statement.name for statement in index.names.values() if statement.origin == "rattlebench"]
        self.assertEqual(sorted(names), sorted(row["name"] for row in rows))
        self.assertFalse([statement for statement in full_index().names.values() if statement.origin == "rattlebench"])

    def test_a_missing_checkout_is_an_error(self):
        rattle, proofbench, _ = sources()
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(FileNotFoundError):
            ForbiddenIndex.build(rattle, proofbench, folder)

    def test_the_dev_set_is_clean(self):
        report = audit_training_records(read_jsonl(DEV_SET), full_index())
        self.assertEqual(report.violations, ())
        self.assertTrue(report.passed)
        self.assertEqual(report.total_records, 150)


@needs_sources
class CommandTest(unittest.TestCase):
    def run_on(self, *rows: dict) -> tuple[int, str]:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "train.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            return self.run_file(path)

    @staticmethod
    def checkouts() -> list[str]:
        names = ("--rattle-dir", "--proofbench-dir", "--rat-sdk-dir")
        return [str(part) for pair in zip(names, sources()) for part in pair]

    def run_file(self, path: Path) -> tuple[int, str]:
        arguments = ["--dataset", str(path), *self.checkouts()]
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            code = check_leakage.main(arguments)
        return code, output.getvalue()

    def test_exit_codes(self):
        code, output = self.run_on(CLEAN)
        self.assertEqual(code, 0, output)
        self.assertIn("150 dev tasks, 1000 RattleBench tasks", output)
        code, output = self.run_on(CLEAN, CLEAN | {"name": "add_right_comm"})
        self.assertEqual(code, 1)
        self.assertIn("FAILED: 1 leaks", output)
        self.assertEqual(self.run_on()[0], 1)
        self.assertEqual(self.run_file(Path("no-such-file.jsonl"))[0], 2)

    def test_a_copy_of_the_dev_set_is_a_leak(self):
        code, output = self.run_file(DEV_SET)
        self.assertEqual(code, 0, output)
        self.assertIn("1000 RattleBench tasks", output)  # the dev set is exempt from itself alone
        self.assertEqual(self.run_on(*read_jsonl(DEV_SET)[:3])[0], 1)

    def test_a_copy_of_rattlebench_is_a_leak(self):
        code, output = self.run_file(RATTLEBENCH)
        self.assertEqual(code, 0, output)
        self.assertIn("150 dev tasks", output)
        self.assertNotIn("1000 RattleBench tasks", output)
        self.assertEqual(self.run_on(*read_jsonl(RATTLEBENCH)[:3])[0], 1)

    def test_a_named_rattlebench_must_exist(self):
        with contextlib.redirect_stderr(io.StringIO()):
            code = check_leakage.main(["--dataset", str(DEV_SET), "--rattlebench", "no-such-file.jsonl", *self.checkouts()])
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
