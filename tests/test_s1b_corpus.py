from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))  # for `python -m unittest tests/test_s1b_corpus.py`

import support
from support import REPO_ROOT

import build_s1b_corpus as s1b
import hygiene_check
import train

OLD = s1b.LEGACY_NAME  # never spelled out, so that this file passes the scan itself
MIXED = "Open" + "Proto"
REMARK = "UI-direct deterministic structured request without " + "LL" + "M."
CONFIG = REPO_ROOT / "configs/s1b_v1_mask_fix.json"


def call(tool):
    return json.dumps({"args": {"market_id": "m-1"}, "tool": tool, "type": "tool_call"}, separators=(",", ":"))


def row(number, turns, **changes):
    """A row with the fields of the first version. `turns` alternates between user and assistant."""
    roles = ("user", "assistant") * len(turns)
    messages = [{"role": "system", "content": f"You verify proposals for {MIXED}.Impl."}]
    messages += [{"role": role, "content": content} for role, content in zip(roles, turns)]
    return {
        "id": f"{OLD}-{number}", "family": "tool_use", "split": "train", "verified": True, "verifier": f"{OLD}_replay_v1",
        "schema_version": f"{OLD}.sft_conversation.v1", "teacher_model": "Other/Model-35B", "messages": messages,
        "rights": {
            "license": "Apache-2.0", "provenance": f"Written for {MIXED}", "redistribution_allowed": True, "training_allowed": True,
        },
    } | changes  # fmt: skip


def sample_rows():
    schema = json.dumps({"schema_version": f"{OLD}.market.v1", "rationale": REMARK})
    return [
        row(1, [schema, call("read_state"), '{"ok":true}', call("get_quote"), '{"ok":false}', '{"type":"final_plan"}']),
        row(2, [f"open {MIXED}.Impl\ntheorem t : 1 = 1 := by", "rfl"], family="lean_proof"),
        row(3, ["{}", call("read_state"), '{"ok":true}', "  done \n"]),
    ]


class CleanRecordTest(unittest.TestCase):
    def test_names_go_and_answers_stay(self):
        source = sample_rows()[0]
        record, changes = s1b.clean_record(source)
        text = json.dumps(record)
        self.assertNotIn(OLD, text.lower())
        self.assertNotIn("Other/Model", text)
        self.assertEqual(record["id"], "s1b/svmini-1")
        self.assertEqual(record["messages"][0]["content"], "You verify proposals for SVMini.Impl.")
        self.assertEqual(
            json.loads(record["messages"][1]["content"]),
            {"schema_version": "svmini.market.v1", "rationale": "UI-direct deterministic structured request."},
        )
        self.assertEqual(record["messages"][2:], source["messages"][2:])
        self.assertEqual(
            changes, {"legacy_names_rewritten": 2, "tool_remarks_removed": 1, "conversations_changed": 1, "answers_changed": 0}
        )
        self.assertEqual([*s1b.violations_of("record", s1b.plain_text(record))], [])

    def test_a_changed_answer_is_counted(self):
        _, changes = s1b.clean_record(row(1, ["q", f"exact {MIXED}.trivial"]))
        self.assertEqual(changes["answers_changed"], 1)


class RefusalTest(unittest.TestCase):
    """All of these stop before the tokenizer is needed."""

    def test_unusable_rows(self):
        good = row(1, ["q", "a"])
        rights = good["rights"] | {"training_allowed": False}
        bad = {
            "held-out": row(2, ["q", "a"], split="dev"), "not verified": row(2, ["q", "a"], verified=False),
            "not licensed": row(2, ["q", "a"], rights=rights), "same id": good,
        }
        for reason, second in bad.items():
            with self.subTest(reason), self.assertRaisesRegex(s1b.BuildError, "held out, not verified|same id"):
                s1b.build([good, second], Path("unused"))
        with self.assertRaisesRegex(s1b.BuildError, "no conversations"):
            s1b.build([], Path("unused"))

    def test_text_that_the_rewrite_does_not_know(self):
        for text in ("Ask Chat" + "GPT.", "line\nLL" + "M", "mail someone" + "@" + "gmail.com"):
            with self.subTest(text), self.assertRaisesRegex(s1b.BuildError, "hygiene"):
                s1b.build([row(1, [text, "a"])], Path("unused"))


class BuildTest(unittest.TestCase):
    def setUp(self):
        self.tokenizer_path = support.tokenizer_path()  # skips without transformers
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def run_main(self, rows, out_dir, *extra):
        source = self.folder / "v1.jsonl"
        source.write_text("".join(json.dumps(one) + "\n" for one in rows))
        arguments = ["--v1-conversations", source, "--tokenizer-path", self.tokenizer_path, "--out-dir", out_dir, "--workers", 1]
        return self.quietly(s1b.main, [*arguments, *extra])

    def quietly(self, main, arguments):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            code = main([str(argument) for argument in arguments])
        return code, output.getvalue()

    def test_build(self):
        code, output = self.run_main(sample_rows(), self.folder / "a")
        self.assertEqual(code, 0, output)
        train_file = self.folder / "a" / s1b.TRAIN_FILE
        manifest = json.loads((self.folder / "a" / s1b.MANIFEST_FILE).read_text())
        self.assertEqual(manifest["train_sha256"], train.sha256_file(train_file))
        for mode in ("none", "auto"):
            self.assertEqual(
                manifest["mask_audit"][mode],
                {"conversations_passed": 3, "assistant_turns": 6, "verified_turns": 6, "percent": 100.0},
            )
        # The old mask fails everywhere, and shifts each answer that is followed by another question.
        self.assertEqual(
            manifest["legacy_v1_mask"],
            {"conversations_failed": 3, "conversations_with_shifted_turns": 2, "shifted_turns": 3, "assistant_turns": 6},
        )
        self.assertIn("v1 mask: 3/3 conversations fail; 3/6 turns in 2 conversations are shifted", output)
        self.assertEqual((manifest["records"], manifest["dropped"]), (3, {"overlong": 0}))
        self.assertEqual(hygiene_check.scan_repository(self.folder / "a"), [])

        self.assertEqual(self.run_main(sample_rows(), self.folder / "b")[0], 0)
        for name in (s1b.TRAIN_FILE, s1b.MANIFEST_FILE):
            self.assertEqual((self.folder / "a" / name).read_bytes(), (self.folder / "b" / name).read_bytes())

        arguments = ["--smoke-local", "--config", CONFIG, "--train-file", train_file, "--out-dir", self.folder / "smoke"]
        code, output = self.quietly(train.main, [*arguments, "--tokenizer-path", self.tokenizer_path])
        self.assertEqual(code, 0, output)
        self.assertIn("mask verified: 6/6 turns in 3 examples, 0 dropped as overlong", output)

    def test_refusals_write_nothing(self):
        out_dir = self.folder / "out"
        cases = {
            "over 6144 tokens": row(4, ["one two three " * 3000, "a"]),
            "label mask failed": row(4, ["q", "e\u0301"]),  # the tokenizer composes the accent
            "hygiene": row(4, ["Ask Chat" + "GPT.", "a"]),
        }
        for reason, bad in cases.items():
            with self.subTest(reason):
                code, output = self.run_main([*sample_rows(), bad], out_dir)
                self.assertEqual(code, 1, output)
                self.assertIn(reason, output)
                self.assertFalse(out_dir.exists())

    def test_cannot_start(self):
        code, output = self.run_main(sample_rows(), REPO_ROOT / "build" / "s1b")
        self.assertEqual(code, 2)
        self.assertIn("inside the repository", output)
        self.assertEqual(self.run_main(sample_rows(), self.folder / "out", "--tokenizer-path", self.folder)[0], 2)

    @unittest.skipUnless(os.environ.get("SVMINI_V1_CONVERSATIONS_PATH"), "set SVMINI_V1_CONVERSATIONS_PATH")
    def test_the_real_conversations(self):
        rows = s1b.read_jsonl(Path(os.environ["SVMINI_V1_CONVERSATIONS_PATH"]))
        text, facts = s1b.build(rows, self.tokenizer_path, workers=2)
        self.assertNotIn(OLD, text.lower())
        self.assertEqual((facts["records"], facts["changes"]["answers_changed"]), (880, 0))
        self.assertEqual(facts["mask_audit"]["none"]["verified_turns"], 1616)
        self.assertEqual(facts["mask_audit"]["auto"], facts["mask_audit"]["none"])
        self.assertEqual(
            facts["legacy_v1_mask"],
            {"conversations_failed": 880, "conversations_with_shifted_turns": 400, "shifted_turns": 736, "assistant_turns": 1616},
        )


if __name__ == "__main__":
    unittest.main()
