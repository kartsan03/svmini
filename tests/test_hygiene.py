from __future__ import annotations

import contextlib
import io
from pathlib import Path
import subprocess
import tempfile
import unittest

from support import REPO_ROOT

import hygiene_check

# Every banned string is assembled at run time, so that this file passes the scan itself.
LEGACY = bytes.fromhex("6f70656e70726f746f").decode()
OTHER_TUNES = [bytes.fromhex(x).decode() for x in ("50426c6f6f6d", "4c6f7264586d656e326b", "4472776f6c666963")]
HOME = bytes.fromhex("2f686f6d652f6465706c6f79").decode()
WORKSPACE = bytes.fromhex("2f6f70742f64655f6c6162").decode()
SAMPLES = {
    "legacy project name": [LEGACY, LEGACY.upper(), f"my_{LEGACY.title()}_v1"],
    "other fine-tune name": [*OTHER_TUNES, OTHER_TUNES[0].lower()],
    "private path": [f"{HOME}/x", f"cd {WORKSPACE}/svmini", "/home" + "/alice/x", "/Users" + "/alice"],
    "private key": ["-----BEGIN " + "PRIVATE KEY-----", "-----BEGIN OPENSSH " + "PRIVATE KEY-----"],
    "key byte array": [str([7] * 64), str(list(range(192, 256))).replace(" ", "\n")],
    "API token": ["hf_" + "a1B2" * 9, "ghp_" + "a1B2" * 9, "github_pat_" + "a1B2_" * 10, "sk-" + "a1B2" * 8],
    "hardcoded credential": ["api_key" + ' = "' + "q9" * 10 + '"', "DB_PASSWORD" + ": '" + "q9" * 10 + "'"],
    "authorship note": ["Co-Authored-By" + ": Claude <x@example.com>", "generated " + "with ChatGPT", "AI" + "-assisted"],
    "private email": ["someone" + "@" + "gmail.com"],
}
ALLOWED = """
noreply@github.com 1234+dev@users.noreply.github.com dev@example.com git@github.com:org/repo.git
GPT-5.6 Luna solves 35 of 100 tasks. See anthropics/rattle and fwmu/rat-sdk.
851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a [1, 2, 3] /home/user/models @dataclass
"""


class HygieneTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def scan(self):
        return hygiene_check.scan_repository(self.root)

    def git(self, *args):
        identity = ["-c", "user.name=dev", "-c", "user.email=dev@users.noreply.github.com", "-c", "commit.gpgsign=false"]
        subprocess.run(["git", "-C", str(self.root), *identity, *args], check=True, capture_output=True)

    def test_each_rule_reports_file_and_line(self):
        for rule, samples in SAMPLES.items():
            for sample in samples:
                with self.subTest(rule=rule, sample=sample[:12]):
                    (self.root / "notes.md").write_text(f"first line\nsecond line {sample}\n")
                    found = {(v.where, v.line, v.rule) for v in self.scan()}
                    self.assertIn(("notes.md", 2, rule), found)

    def test_allowed_text_is_clean(self):
        (self.root / "notes.md").write_text(ALLOWED)
        self.assertEqual(self.scan(), [])

    def test_file_names_ignored_files_and_links(self):
        (self.root / ".gitignore").write_text("*.log\n")
        (self.root / "debug.log").write_text(LEGACY)
        (self.root / f"{LEGACY}.txt").write_text("clean")
        (self.root / "link").symlink_to(f"{WORKSPACE}/x")
        (self.root / "weights.bin").write_bytes(b"\xff\x00" + LEGACY.encode() + b"\xfe")
        self.assertEqual({v.where for v in self.scan()}, {"debug.log", f"{LEGACY}.txt", "link", "weights.bin"})

    def test_history_is_scanned_after_the_file_is_gone(self):
        self.git("init", "-q")
        self.assertEqual(self.scan(), [])  # no commits yet
        (self.root / "a.txt").write_text(f"ok\n{LEGACY}\n")
        self.git("add", "a.txt")
        self.git("commit", "-qm", "add a")
        self.git("rm", "-q", "a.txt")
        self.git("commit", "-qm", "remove a")
        found = self.scan()
        self.assertEqual([(v.line, v.rule) for v in found], [(2, "legacy project name")])
        self.assertTrue(found[0].where.endswith(" a.txt"))
        self.git("commit", "-q", "--allow-empty", "-m", f"port {LEGACY}")
        self.assertTrue(any(v.where.startswith("git commit") for v in self.scan()))

    def test_commit_identity_is_scanned(self):
        self.git("init", "-q")
        private = "someone" + "@" + "gmail.com"
        self.git("-c", f"user.email={private}", "commit", "-q", "--allow-empty", "-m", "start")
        self.assertEqual({v.rule for v in self.scan()}, {"private email"})

    def test_exit_codes_and_redaction(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(hygiene_check.main([str(self.root)]), 0)
            token = "hf_" + "a1B2" * 9
            (self.root / "x.py").write_text(f"T = '{token}'\n")
            self.assertEqual(hygiene_check.main([str(self.root)]), 1)
        self.assertIn("x.py:1: API token", output.getvalue())
        self.assertNotIn(token, output.getvalue())

    def test_this_repository_is_clean(self):
        self.assertEqual([str(v) for v in hygiene_check.scan_repository(REPO_ROOT)], [])


if __name__ == "__main__":
    unittest.main()
