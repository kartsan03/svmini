"""RattleBench-1000 is whole, held out, gradable, and shows no proof."""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

from support import REPO_ROOT, load_tokenizer, needs_sources, sources, tokenizer_path

import freeze_rattlebench_1000 as freezer
from svmini.antt_checker import AnttChecker, CheckResult, Status, statement_is_unchanged
from svmini.benchmarks import TASK_SCHEMA, hole_task, masked_above, prompt_source, reference_term
from svmini.constants import RATTLE_COMMIT
from svmini.extractor import ANSWER_RULES, BLOCK_RULES, build_strict_messages, extract_context
from svmini.leakage import (
    BLACKLISTED_PATHS, RATTLEBENCH, ForbiddenIndex, alpha_canonicalize_antt_signature, audit_training_records, read_jsonl,
)
from svmini.library import Libraries, is_trivial
from svmini.proofbench import FreezeError, sha256

BENCHMARKS = REPO_ROOT / "benchmarks"
ROWS = read_jsonl(RATTLEBENCH)
# The hash of the twelve lines that stood in FROZEN_BENCHMARKS.sha256 before RattleBench, without the manifest's.
OLDER_FILES = "d0441cc22821f9b3dd07ba3c84a4af28fc62bc58d7f9d168d62d80310985adc9"


def spaced(text: str) -> str:
    return " ".join(text.split())


class FrozenTest(unittest.TestCase):
    def test_a_thousand_different_tasks_from_many_domains(self):
        self.assertEqual(len(ROWS), 1000)
        for key in ("id", "name", "reference_sha256"):
            self.assertEqual(len({row[key] for row in ROWS}), 1000, key)
        self.assertEqual(len({(row["path"], row["hole"]["start"]) for row in ROWS}), 1000)
        self.assertEqual(len({alpha_canonicalize_antt_signature(row["closed_signature"]) for row in ROWS}), 1000)
        domains = Counter(row["group"] for row in ROWS)
        self.assertEqual(domains, freezer.QUOTAS)
        self.assertGreaterEqual(len(domains), 10)
        self.assertLessEqual(max(Counter(row["path"] for row in ROWS).values()), freezer.PER_FILE)

    def test_the_schema_of_the_other_benchmarks(self):
        dev = read_jsonl(BENCHMARKS / "dev_150.jsonl")[0]
        for row in ROWS:
            self.assertEqual(set(dev) - set(row), {"reference", "tags"})
            self.assertEqual(set(row) - set(dev), {"masked"})
            self.assertEqual((row["schema"], row["suite"], row["commit"]), (TASK_SCHEMA, "rattlebench_1000", RATTLE_COMMIT))
            self.assertEqual((row["check"]["tool"], row["hole"]["kind"]), ("antt", "clause"), row["id"])
            self.assertEqual(row["term_rule"], {"antt": "proofbench", "rattle": "block"}[row["track"]])
            self.assertTrue(row["target"].endswith("?"), row["id"])
            self.assertNotIn(row["path"], BLACKLISTED_PATHS)
            self.assertTrue(all(first < last <= row["hole"]["start"] for first, last in row["masked"]), row["id"])

    def test_no_file_is_shared_with_an_older_benchmark(self):
        files = {row["file_sha256"] for row in ROWS}
        for name in ("dev_150.jsonl", "rat_sdk_tasks.jsonl"):
            self.assertFalse(files & {row["file_sha256"] for row in read_jsonl(BENCHMARKS / name)}, name)

    def test_hashes_and_manifest(self):
        lines = (BENCHMARKS / "FROZEN_BENCHMARKS.sha256").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 14)
        for digest, name in (line.split("  ") for line in lines):
            self.assertEqual(sha256((REPO_ROOT / name).read_bytes()), digest, name)
        older = [line for line in lines if not line.endswith(("/manifest.json", f"/{RATTLEBENCH.name}")) or "strict" in line]
        self.assertEqual((len(older), sha256("\n".join(older))), (12, OLDER_FILES))
        manifest = json.loads((BENCHMARKS / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["files"][RATTLEBENCH.name], sha256(RATTLEBENCH.read_bytes()))
        self.assertEqual(manifest["counts"]["rattlebench_1000"]["by_group"], freezer.QUOTAS)
        self.assertEqual(manifest["leakage"]["rattlebench_1000_vs_proofbench_rat_sdk_and_dev_150"], 0)
        checks = manifest["rattlebench_1000"]["checks"]
        self.assertEqual([checks[key] for key in ("references_accepted", "bare_refl_refused", "bare_grind_refused")], [1000] * 3)
        self.assertLessEqual(manifest["rattlebench_1000"]["strict_prompt_tokens"]["max"], freezer.MAX_PROMPT_TOKENS)

    def test_training_examples_that_overlap_are_blocked(self):
        index = ForbiddenIndex(Path("/nowhere/rattle"), Path("/nowhere/rat-sdk"))
        for row in ROWS:
            index.add("rattlebench", row["name"], row["signature"], row["closed_signature"])
        for row in ROWS:
            signature = row["signature"]
            examples = {
                "name": {"id": "a", "name": row["name"], "signature": f"{row['name']} : (t : Tree) → mirror (mirror t) ≡ t"},
                "alpha_signature": {"id": "b", "name": "zzz", "signature": signature, "closed_signature": row["closed_signature"]},
            }
            for reason, example in examples.items():
                self.assertIn(reason, audit_training_records([example], index).counts_by_reason, row["id"])
        # A proof in the text of a chat counts as well, under another name and with other variables.
        row = next(row for row in ROWS if row["signature"].startswith("pub ") and "\n" not in row["signature"])
        text = f"```antt\nzzz : {row['signature'].split(' : ', 1)[1]}\nzzz = something here\n```"
        chat = {"id": "c", "messages": [{"role": "user", "content": text}]}
        self.assertIn("alpha_signature", audit_training_records([chat], index).counts_by_reason)


def look_at(path: str, rows: list[dict]) -> list[tuple[str, str]]:
    """What is wrong with the tasks of one file."""
    rattle = sources()[0]
    wrong = []
    tokenizer = load_tokenizer()
    proofs = {row["id"]: reference_term(row, rattle) for row in rows}  # raises unless its hash is the frozen one
    text = (rattle / path).read_text(encoding="utf-8")
    for row in rows:
        task, proof = hole_task(row, rattle), proofs[row["id"]]
        context = extract_context(prompt_source(row, rattle))
        messages = build_strict_messages(context, ANSWER_RULES if row["track"] == "antt" else BLOCK_RULES)
        tokens = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        shown = spaced(messages[-1]["content"])
        tests = {
            "another target": context.target == row["target"],
            "a proof in the prompt": not any(spaced(other) in shown for other in proofs.values()),
            "a proof in the record": spaced(proof) not in spaced(json.dumps(row, ensure_ascii=False)),
            "a prompt that is too long": len(tokenizer(tokens, add_special_tokens=False)["input_ids"]) <= freezer.MAX_PROMPT_TOKENS,
            "a trivial proof": not is_trivial(proof),
            "a proof that breaks the rule for terms": task.valid_term(proof) and task.valid_term("refl"),
            "a proof that does not fit": statement_is_unchanged(task, proof),
            "not the true text for the checker": task.prefix == text[: row["hole"]["start"]],
        }
        wrong += [(row["id"], name) for name, passed in tests.items() if not passed]
    return wrong


@needs_sources
class TasksTest(unittest.TestCase):
    def test_every_task_can_be_put_together_and_shows_no_proof(self):
        tokenizer_path()
        files: dict[str, list[dict]] = defaultdict(list)
        for row in ROWS:
            files[row["path"]].append(row)
        with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
            wrong = [fault for faults in pool.map(look_at, *zip(*files.items()), chunksize=4) for fault in faults]
        self.assertEqual(wrong, [])

    def test_no_file_reaches_an_axiom(self):
        rattle = sources()[0]
        libraries = Libraries(rattle)
        places = {real.relative_to(rattle).as_posix(): (folder, module) for folder, module, real in libraries.modules()}
        for path in {row["path"] for row in ROWS}:
            if path.startswith("rattle/"):
                project = hole_task(next(row for row in ROWS if row["path"] == path), rattle).project
                axiom, _ = libraries.outside(libraries.text(rattle / path), project, 0)
            else:
                axiom = libraries.reaches_an_axiom(*places.get(path, ("antt/mathlib", path.removeprefix("antt/mathlib/"))))
            self.assertFalse(axiom, path)

    def test_the_older_benchmarks_are_not_in_it(self):
        index = ForbiddenIndex.build(*sources(), read_jsonl(BENCHMARKS / "dev_150.jsonl"), ())
        report = audit_training_records(ROWS, index)
        self.assertEqual((report.total_records, report.violations), (1000, ()))
        rattle = sources()[0]
        older = BLACKLISTED_PATHS | {row["path"] for row in read_jsonl(BENCHMARKS / "dev_150.jsonl")}
        shared = {(rattle / path).resolve() for path in older} & {(rattle / row["path"]).resolve() for row in ROWS}
        self.assertEqual(shared, set())

    def test_a_changed_file_is_refused(self):
        with self.assertRaises(FreezeError):
            hole_task(ROWS[0] | {"file_sha256": "0" * 64}, sources()[0])
        with self.assertRaises(FreezeError):
            reference_term(ROWS[0] | {"reference_sha256": "0" * 64}, sources()[0])

    @unittest.skipUnless(os.environ.get("SVMINI_ANTT_BIN"), "set SVMINI_ANTT_BIN to the antt binary")
    def test_the_checker_on_one_task_of_each_track(self):
        rattle = sources()[0]
        checker = AnttChecker(rattle_dir=rattle)
        for track in ("antt", "rattle"):
            row = min((row for row in ROWS if row["track"] == track), key=lambda row: row["reference_sha256"])
            self.assertIsNone(freezer.fault(checker, row, rattle, reference_term(row, rattle)), row["id"])


class MaskTest(unittest.TestCase):
    TEXT = "one : 1 ≤ 2\none = its own proof\n\ntwo : 2 ≤ 3\ntwo = another proof\n\nlaw : 3 ≤ 4\nlaw = the last"

    def test_a_masked_proof_leaves_its_signature(self):
        first = self.TEXT.index("one =")
        source = masked_above(self.TEXT, self.TEXT.index("the last"), [(first, self.TEXT.index("\n\ntwo"))])
        self.assertEqual(len(source), self.TEXT.index("the last") + 1)
        shown = extract_context(source).render()
        self.assertIn("one : 1 ≤ 2", shown)
        self.assertNotIn("its own proof", shown)
        self.assertIn("another proof", shown)


class FakeChecker:
    """Accepts the terms that it is told to."""

    def __init__(self, **statuses: Status) -> None:
        self.statuses = statuses
        self.asked: list[str] = []

    def grade_term(self, task, term: str) -> CheckResult:
        self.asked.append(term)
        return CheckResult(self.statuses.get(term, Status.REFUSED))


class FreezingTest(unittest.TestCase):
    ROW = {
        "id": "x", "source": "law : 1 ≤ 2\nlaw = ?\n", "hole": {"start": 0, "end": 1, "kind": "clause"}, "term_rule": "proofbench",
        "check": {"tool": "antt", "antt_project": {"name": "bench"}, "module": "src/Lib.antt", "timeout_s": 5},
    }

    def fault(self, **statuses: Status) -> tuple[str | None, list[str]]:
        checker = FakeChecker(**statuses)
        return freezer.fault(checker, self.ROW, Path("/nowhere"), "proof"), checker.asked

    def test_what_rules_a_hole_out(self):
        self.assertEqual(self.fault(proof=Status.ACCEPTED), (None, ["grind", "refl", "proof"]))
        self.assertEqual(self.fault(proof=Status.ACCEPTED, grind=Status.ACCEPTED), ("grind: accepted", ["grind"]))
        self.assertEqual(self.fault(proof=Status.ACCEPTED, refl=Status.ACCEPTED)[0], "refl: accepted")
        self.assertEqual(self.fault(proof=Status.ACCEPTED, refl=Status.RESOURCE_LIMIT)[0], "refl: resource_limit")
        for status in (Status.REFUSED, Status.WITH_AXIOMS, Status.WITH_HOLES):
            self.assertEqual(self.fault(proof=status)[0], f"the proof: {status.value}")

    def test_a_run_without_a_verdict_stops_the_freeze(self):
        for term in ("proof", "refl", "grind"):
            with self.assertRaises(RuntimeError):
                self.fault(**{"proof": Status.ACCEPTED, term: Status.TIMEOUT})

    def test_frozen_files_stay(self):
        facts = json.loads((BENCHMARKS / "manifest.json").read_text(encoding="utf-8"))["rattlebench_1000"]
        with tempfile.TemporaryDirectory() as folder:
            for name in ("benchmarks", "protocol"):
                shutil.copytree(REPO_ROOT / name, Path(folder) / name)
            out = Path(folder) / "benchmarks"
            before = {path: path.read_bytes() for path in Path(folder).rglob("*") if path.is_file()}
            freezer.freeze(out, ROWS, facts, force=False)
            self.assertEqual({path: path.read_bytes() for path in before}, before)
            with self.assertRaisesRegex(ValueError, "would change"):
                freezer.freeze(out, ROWS[1:], facts, force=False)
            (out / "dev_150.jsonl").write_text("{}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "dev_150.jsonl is not the frozen file"):
                freezer.freeze(out, ROWS, facts, force=True)


if __name__ == "__main__":
    unittest.main()
