"""The frozen files are the frozen ones, and every task in them can be put together again."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest

from support import REPO_ROOT, load_bench, needs_sources, sources

import freeze_benchmarks
from svmini.antt_checker import AnttProject, statement_is_unchanged
from svmini.benchmarks import clause_hole, field_holes, filled_source, hole_task, one_line, prompt_source, reference_of
from svmini.extractor import extract_context, parse
from svmini.leakage import read_jsonl
from svmini.library import names_an_axiom
from svmini.proofbench import FREEZE_SHA256, sha256

BENCHMARKS = REPO_ROOT / "benchmarks"


class FrozenFilesTest(unittest.TestCase):
    def test_hashes(self):
        rows = [line.split("  ") for line in (BENCHMARKS / "FROZEN_BENCHMARKS.sha256").read_text().splitlines()]
        for digest, name in rows:
            self.assertEqual(sha256((REPO_ROOT / name).read_bytes()), digest, name)
        listed = {name for _, name in rows}
        present = {
            path.relative_to(REPO_ROOT).as_posix()
            for folder in ("benchmarks", "protocol") for path in (REPO_ROOT / folder).rglob("*") if path.is_file()
        }
        self.assertEqual(present - listed, {"benchmarks/FROZEN_BENCHMARKS.sha256"})
        manifest = json.loads((BENCHMARKS / "manifest.json").read_text())
        for name, digest in manifest["files"].items():
            self.assertEqual(sha256((BENCHMARKS / name).read_bytes()), digest, name)

    def test_proofbench_manifest_holds_no_answers(self):
        manifest = json.loads((BENCHMARKS / "proofbench_strict/manifest.json").read_text())
        self.assertEqual(manifest["freeze_sha256"], FREEZE_SHA256)
        self.assertEqual(len(manifest["tasks"]), 100)
        self.assertEqual(manifest["protocol"]["checker_runs_before_attempt_1"], 0)
        self.assertFalse({key for task in manifest["tasks"] for key in task} & {"reference", "answer", "source", "term"})

    def test_dev_set(self):
        rows = read_jsonl(BENCHMARKS / "dev_150.jsonl")
        self.assertEqual(Counter(row["track"] for row in rows), {"antt": 75, "rattle": 75})
        for key in ("id", "name"):
            self.assertEqual(len({row[key] for row in rows}), 150, key)
        for row in rows:
            self.assertEqual(sha256(row["reference"]), row["reference_sha256"])
            if row["track"] == "antt":
                self.assertEqual(row["check"]["tool"], "antt", row["id"])
        tags = Counter(tag for row in rows if row["track"] == "rattle" for tag in row["tags"])
        for tag in ("invariants", "record", "known.args", "omega only", "grind_qf"):
            self.assertGreaterEqual(tags[tag], 10, tag)

    def test_rat_sdk_tasks(self):
        rows = read_jsonl(BENCHMARKS / "rat_sdk_tasks.jsonl")
        self.assertEqual(list(dict.fromkeys(row["module"] for row in rows)), ["curve", "rules", "checks", "extensions", "walk", "escrow"])
        curve = [row for row in rows if row["module"] == "curve"]
        self.assertEqual([row["name"] for row in curve], ["long_division", "is_quotient", "mul_div-returns-clause-exact"])
        self.assertEqual([row["standalone_antt"] for row in curve], [True, True, False])
        self.assertTrue(all(row["name"] in row["tags"] for row in curve))
        self.assertFalse([row["id"] for row in rows if "reference" in row])
        for row in rows:
            self.assertEqual(row["standalone_antt"], "source" in row)
            if "source" in row:
                self.assertNotIn("Rattle", row["source"])

    def test_lean_tasks(self):
        rows = read_jsonl(BENCHMARKS / "lean_50.jsonl")
        self.assertEqual(len({row["id"] for row in rows}), 50)
        for row in rows:
            self.assertEqual(row["schema"], "svmini.benchmark_task.v2")
            self.assertEqual(row["input"]["open_namespaces"], ["SVMini.Impl"])
            self.assertFalse(row["rights"]["training_allowed"])
        for name in ("Types", "Math", "Settlement", "Lifecycle"):
            text = (REPO_ROOT / "protocol/Impl" / f"{name}.lean").read_text()
            self.assertIn("namespace SVMini.Impl", text)
            self.assertIn("end SVMini.Impl", text)

    def test_frozen_files_are_not_replaced_quietly(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "a.json"
            freeze_benchmarks.write_frozen({path: "1"}, force=False)
            freeze_benchmarks.write_frozen({path: "1"}, force=False)
            with self.assertRaises(ValueError):
                freeze_benchmarks.write_frozen({path: "2"}, force=False)
            self.assertEqual(path.read_text(), "1")

    def test_a_fixity_of_a_later_operator_rules_a_target_out(self):
        file = parse("infixl 6 ◌⊕◌ ◌⊖◌\n\n◌⊕◌ : ℕ → ℕ\nn ⊕ m = 1\n\nlaw : 1 ≤ 2\nlaw = one\n\n◌⊖◌ : ℕ → ℕ\nn ⊖ m = 1\n")
        fixity, _, law, last = file.items
        self.assertEqual((fixity.kind, law.name, last.name), ("fixity", "law", "◌⊖◌"))
        self.assertTrue(freeze_benchmarks.needs_what_is_below(file, law))
        self.assertFalse(freeze_benchmarks.needs_what_is_below(file, last))

    def test_axioms_are_told_from_statements(self):
        for text in ("from Prim.Axiom use lem", "from Prim.Axiom use Lem,\n  ac", "pub axiom a : ⊥", "x = Prim.Axiom.lem", "use Prim.Axiom"):
            self.assertTrue(names_an_axiom(text), text)
        for text in ("from Prim.Axiom use Lem, PropResizing", "axiomatic : ℕ", "from std.Nat use lem"):
            self.assertFalse(names_an_axiom(text), text)


@needs_sources
class TasksTest(unittest.TestCase):
    def test_dev_tasks_fit_their_files(self):
        rattle = sources()[0]
        for row in read_jsonl(BENCHMARKS / "dev_150.jsonl"):
            above = prompt_source(row, rattle)
            context = extract_context(above)
            self.assertEqual(context.target, row["target"], row["id"])
            whole = parse((rattle / row["path"]).read_text(encoding="utf-8"))
            item = next(item for item in whole.walk() if item.name == row["name"] and item.clauses and item.start < row["hole"]["line"] <= item.end)
            holes = [clause_hole(whole, item), *field_holes(whole, item)]
            hole = next(hole for hole in holes if (hole.start, hole.end) == (row["hole"]["start"], row["hole"]["end"]))
            reference = reference_of(whole, hole)
            self.assertEqual(one_line(reference) if row["track"] == "antt" else reference, row["reference"])
            self.assertEqual(
                [(d.kind, d.name) for d in parse(filled_source(row, rattle, row["reference"])).walk()],
                [(d.kind, d.name) for d in whole.walk()], row["id"],
            )

    def test_every_mount_specification_is_valid(self):
        rattle, _, rat_sdk = sources()
        rows = [(row, rattle) for row in read_jsonl(BENCHMARKS / "dev_150.jsonl")]
        rows += [(row, rat_sdk) for row in read_jsonl(BENCHMARKS / "rat_sdk_tasks.jsonl")]
        checked = 0
        for row, checkout in rows:
            if row["check"]["tool"] != "antt":
                continue
            task = hole_task(row, checkout)
            if "reference" in row:
                self.assertTrue(task.valid_term(row["reference"]), row["id"])
                self.assertTrue(statement_is_unchanged(task, row["reference"]), row["id"])
            with tempfile.TemporaryDirectory() as folder:
                source = task.prefix + "refl" + task.suffix
                task.project.write(Path(folder), rattle, source)
                project = json.loads((Path(folder) / "antt-project.json").read_text())
                self.assertEqual((Path(folder) / task.project.module).read_text(), source)
                roots = {project["name"]: Path(folder), **{name: Path(path) for name, path in project.get("mounts", {}).items()}}
                for name, root in roots.items():
                    self.assertTrue((root / "antt-project.json").is_file(), (row["id"], name))
                self.assertNotIn("axioms", project)
                # Every imported module is there.
                file = parse(source)
                for item in file.walk():
                    words = file.source(item.start, item.end).split() if item.kind == "import" else []
                    if not words:
                        continue
                    module = words[2 if words[0] == "pub" else 1].rstrip(",").split(".")
                    # `use 𝔅.base` opens a parameter's record, `from Laws F use …` a module that is in scope by its last name.
                    local = any(mark in source for mark in (f"{module[0]} :", f"mod {module[0]} ", f".{module[0]}\n"))
                    if module[0] not in roots and local:
                        continue
                    if module[0] != "Prim":
                        self.assertIn(module[0], roots, (row["id"], ".".join(module)))
                        places = [roots[module[0]] / "src" / Path(*module[1:n]).with_suffix(".antt") for n in range(2, len(module) + 1)]
                        self.assertTrue(len(module) == 1 or any(place.is_file() for place in places), (row["id"], ".".join(module)))
            checked += 1
        self.assertGreaterEqual(checked, 100)

    def test_the_rebuilt_manifest_is_the_frozen_one(self):
        manifest = freeze_benchmarks.as_json(freeze_benchmarks.proofbench_manifest(load_bench()))
        self.assertEqual(manifest, (BENCHMARKS / "proofbench_strict/manifest.json").read_text(encoding="utf-8"))
        tasks = freeze_benchmarks.as_jsonl(freeze_benchmarks.rat_sdk_tasks(sources()[2]))
        self.assertEqual(tasks, (BENCHMARKS / "rat_sdk_tasks.jsonl").read_text(encoding="utf-8"))
        self.assertEqual(AnttProject.from_json(json.loads(manifest)["protocol"]["checker"] | {"library": ""}).name, "bench")


if __name__ == "__main__":
    unittest.main()
