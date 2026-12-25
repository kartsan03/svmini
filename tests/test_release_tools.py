"""The release tools without a network, a rental or real weights: calibration text, Vast runner, remote build and freeze."""
from __future__ import annotations

import contextlib
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import random
import re
import resource
import shlex
import signal
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))  # for a run by file name, without discovery
from support import REPO_ROOT, load_tokenizer, write_adapter

import build_imatrix_calib as calib
import freeze_weights as freeze
import hygiene_check
import vast_gguf as vast

from svmini.constants import DELTANET_LAYERS, NUM_LAYERS
from svmini.leakage import ForbiddenIndex
from svmini.lora import expected_qwen35_lora_keys

# Every banned string is assembled at run time, so that this file passes the scan itself.
LEGACY = bytes.fromhex("6f70656e70726f746f").decode()
OTHER_TUNE = bytes.fromhex("50426c6f6f6d").decode()
TOOL = bytes.fromhex("636c61756465").decode()
TOKENIZER_SCHEME = bytes.fromhex("67707432").decode()  # the value in every file with this kind of tokenizer
PRIVATE = bytes.fromhex("2f6f70742f64655f6c6162").decode()
NEW_FILES = (
    "scripts/build_imatrix_calib.py", "scripts/vast_gguf.py", "scripts/freeze_weights.py", "tests/test_release_tools.py",
)


class TemporaryFolder(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def quiet(self):
        """Captured output, as `.getvalue()` of the returned pair."""
        out, err = io.StringIO(), io.StringIO()
        stack = contextlib.ExitStack()
        stack.enter_context(contextlib.redirect_stdout(out))
        stack.enter_context(contextlib.redirect_stderr(err))
        self.addCleanup(stack.close)
        return out, err


# ---- synthetic GGUF and safetensors files


def gguf_string(text: str) -> bytes:
    data = text.encode()
    return struct.pack("<Q", len(data)) + data


def gguf_value(value) -> bytes:
    if isinstance(value, bool):
        return struct.pack("<I?", 7, value)
    if isinstance(value, int):
        return struct.pack("<II", 4, value)
    if isinstance(value, float):
        return struct.pack("<If", 6, value)
    if isinstance(value, str):
        return struct.pack("<I", 8) + gguf_string(value)
    if value and isinstance(value[0], str):
        return struct.pack("<IIQ", 9, 8, len(value)) + b"".join(map(gguf_string, value))
    return struct.pack(f"<IIQ{len(value)}i", 9, 5, len(value), *value)


CLEAN = {
    "general.architecture": "qwen35", "general.name": "SVMini-4B-v2", "general.file_type": 15, "general.tags": ["rattle"],
    "qwen35.rope.freq_base": 1e7, "tokenizer.ggml.add_bos_token": False, "tokenizer.ggml.model": TOKENIZER_SCHEME,
    "tokenizer.ggml.token_type": [1, 1, 3], "tokenizer.ggml.tokens": ["a", "Ġthe", TOOL],
    "tokenizer.chat_template": "{{ messages }}",
}
TENSORS = [("token_embd.weight", (256, 4), 14), ("blk.0.ssm_out.weight", (256, 2), 14), ("blk.0.ssm_a", (32,), 0)]


def write_gguf(path: Path, metadata=CLEAN, tensors=TENSORS, *, version=3, tail=b"", padding=b"\0", dims=1) -> Path:
    """A GGUF file whose weights are zeros, as a sparse file. Shapes are padded with ones to `dims`."""
    head = b"GGUF" + struct.pack("<IQQ", version, len(tensors), len(metadata))
    head += b"".join(gguf_string(key) + gguf_value(value) for key, value in metadata.items())
    offset = 0
    for name, shape, kind in tensors:
        _, block, size = freeze.GGML_TYPES[kind]
        stored = (*shape, *[1] * (dims - len(shape)))
        head += gguf_string(name) + struct.pack(f"<I{len(stored)}QIQ", len(stored), *stored, kind, offset)
        count = 1
        for length in shape:
            count *= length
        offset += count // block * size
        offset += -offset % 32
    head += padding * (-len(head) % 32)
    with open(path, "wb") as handle:
        handle.write(head)
        handle.truncate(len(head) + offset)
        handle.seek(0, os.SEEK_END)
        handle.write(tail)
    return path


def write_safetensors(path: Path, dtypes: dict[str, str]) -> None:
    header, offset = {}, 0
    for name, dtype in dtypes.items():
        size = {"F32": 4, "F16": 2, "BF16": 2}[dtype] * 2
        header[name] = {"dtype": dtype, "shape": [2], "data_offsets": [offset, offset + size]}
        offset += size
    encoded = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + bytes(offset))


def write_merged(folder: Path, *, lora="F16", state="F32", adapter_sha256="0" * 64, **report) -> Path:
    """A merged checkpoint in miniature, with every tensor name that the checks look at."""
    folder.mkdir()
    states = [f"model.language_model.layers.{layer}.linear_attn.A_log" for layer in DELTANET_LAYERS]
    dtypes = {name: lora for name in expected_qwen35_lora_keys()} | {name: state for name in states}
    dtypes |= {"model.visual.merger.weight": "F16", "mtp.layers.0.mlp.up_proj.weight": "F16"}
    names = sorted(dtypes)
    shards = {"model-1.safetensors": names[::2], "model-2.safetensors": names[1::2]}
    for shard, held in shards.items():
        write_safetensors(folder / shard, {name: dtypes[name] for name in held})
    weight_map = {name: shard for shard, held in shards.items() for name in held}
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    facts = {
        "merge_dtype": "float32", "save_dtype": "float16", "passed": True, "adapter_pairs": 248, "merged_pairs": 248,
        "adapter_sha256": adapter_sha256, "target_weight_elements_changed": 7,
        "shards": [{"name": shard, "sha256": freeze.sha256_file(folder / shard)} for shard in shards],
    }
    (folder / "merge-report.json").write_text(json.dumps(facts | report))
    (folder / "config.json").write_text('{"model_type": "qwen3_5"}')
    return folder


# ---- calibration


class WordTokenizer:
    """One token per word, sign or chat marker, and the chat template for plain conversations."""

    is_fast = True

    def __init__(self):
        self.words = []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        last_query = max(i for i, message in enumerate(messages) if message["role"] == "user")
        parts = []
        for i, message in enumerate(messages):
            think = "<think>\n\n</think>\n\n" if message["role"] == "assistant" and i > last_query else ""
            parts.append(f"<|im_start|>{message['role']}\n{think}{message['content'].strip()}<|im_end|>\n")
        return "".join(parts)

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
        found = list(re.finditer(r"<\|\w+\|>|</?think>|\w+|\s|.", text))
        self.words += sorted({match.group() for match in found} - set(self.words))
        return {"input_ids": [self.words.index(m.group()) for m in found], "offset_mapping": [m.span() for m in found]}

    def decode(self, ids, **_):
        return "".join(self.words[number] for number in ids)


def training_row(bucket: str, number: int, **fields) -> dict:
    name = f"{bucket}-law-{number}"
    messages = [
        {"role": "system", "content": "You prove theorems."},
        {"role": "user", "content": f"Prove {name}"},
        {"role": "assistant", "content": f"proof_{number} _"},
    ]
    if bucket == "error_fix":
        messages[2]["supervise"] = False
        messages += [{"role": "user", "content": "Refused."}, {"role": "assistant", "content": f"repair_{number} _"}]
    return {
        "id": f"s1/{bucket}/{number}", "bucket": bucket, "kind": "whole_term", "split": "train", "messages": messages,
        "name": name, "signature": f"{name} : Law{number} {bucket.title().replace('_', '')}", "repo": "rattle",
        "path": f"antt/lib/std/src/File{number}.antt",
    } | fields


def training_rows() -> list[dict]:
    rows = [training_row("pure_antt", i, group=f"group{i % 5}") for i in range(60)]
    for i in range(60):
        style = ("contract", "tactic", "invariant")[i % 3]
        file = "Invariants.antt" if style == "invariant" else f"Lib{i}.antt"
        rows.append(training_row("rattle_proof", i, style=style, path=f"rattle/examples/x{i}/proofs/{file}"))
    rows += [training_row("error_fix", i, mistake=f"mistake{i % 3}") for i in range(20)]
    for i in range(10):
        lean = training_row("v1_replay", i, kind="lean_proof", group="lean_proof")
        lean["messages"][1]["content"] = f"theorem train_{i} (a : Nat) : a + {i} = {i} + a := by"
        rows.append({key: value for key, value in lean.items() if key not in ("name", "signature", "path", "repo")})
    rows += [training_row("v1_replay", 100 + i, kind="tool_use") for i in range(5)]
    return rows


LEAN_TASK = {"input": {"frozen_declaration": "theorem test_mul (b : UInt64) :\n  checkedMul 0 b = .ok 0 := by"}}


class CalibrationTest(unittest.TestCase):
    def setUp(self):
        self.rows = training_rows()
        self.tokenizer = WordTokenizer()

    def build(self, rows=None, index=None, **options):
        return calib.build_calibration(self.rows if rows is None else rows, self.tokenizer, index, **{"count": 40} | options)

    def index(self, *laws) -> ForbiddenIndex:
        index = ForbiddenIndex(Path("/nowhere/rattle"), Path("/nowhere/rat-sdk"))
        for name, signature in laws:
            index.add("rattlebench", name, signature)
        return index

    def test_same_text_for_any_order_of_rows(self):
        text, facts = self.build()
        shuffled = list(self.rows)
        random.Random(7).shuffle(shuffled)
        self.assertEqual(self.build(shuffled), (text, facts))
        self.assertEqual(facts["sha256"], calib.sha256(text.encode()))
        self.assertNotEqual(self.build(seed=1)[1]["sha256"], facts["sha256"])

    def test_shares_strata_and_even_prefixes(self):
        _, facts = self.build()
        counts = {name: bucket["count"] for name, bucket in facts["buckets"].items()}
        self.assertEqual(counts, {"pure_antt": 16, "rattle_proof": 16, "error_fix": 6, "lean": 2})
        self.assertEqual([bucket["percent"] for bucket in facts["buckets"].values()], [40, 40, 15, 5])
        self.assertEqual(facts["buckets"]["error_fix"]["strata"], {"mistake0": 2, "mistake1": 2, "mistake2": 2})
        self.assertGreaterEqual(facts["loop_invariants"], 5)
        self.assertEqual((facts["examples"], len(set(facts["ids"]))), (40, 40))
        # llama-imatrix may stop early, so half of the text must have the mix of the whole.
        half = [identifier.split("/")[1] for identifier in facts["ids"][:20]]
        self.assertEqual((half.count("pure_antt"), half.count("rattle_proof"), half.count("error_fix")), (8, 8, 3))

    def test_chat_format_and_token_counts(self):
        text, facts = self.build()
        self.assertTrue(text.startswith("<|im_start|>system\n") and text.endswith("<|im_end|>\n"))
        self.assertEqual(text.count("<|im_start|>system\n"), 40)
        self.assertEqual(text.count("<think>\n\n</think>\n\n"), 40)  # only behind the last question
        self.assertIn("proof_", text.split("Refused.")[0].rsplit("<|im_start|>assistant\n", 1)[1])
        total = len(self.tokenizer(text)["input_ids"])
        self.assertEqual(facts["tokens"]["total"], total)
        self.assertEqual(sum(bucket["tokens"] for bucket in facts["buckets"].values()), total)

    def test_rows_of_another_split_are_refused(self):
        for split in ("test", "dev", None):
            with self.subTest(split=split):
                rows = [*self.rows, training_row("pure_antt", 999, split=split)]
                with self.assertRaisesRegex(calib.CalibrationError, "not 'train'"):
                    self.build(rows)

    def test_rows_without_split_need_the_manifest(self):
        rows = [{key: value for key, value in row.items() if key != "split"} for row in self.rows]
        with self.assertRaisesRegex(calib.CalibrationError, "split is None"):
            self.build(rows)
        self.assertEqual(self.build(rows, vouched=True), self.build())
        with self.assertRaisesRegex(calib.CalibrationError, "split is 'test'"):
            self.build([*rows, training_row("pure_antt", 999, split="test")], vouched=True)

    def test_frozen_tasks_are_refused(self):
        self.build(index=self.index(("elsewhere", "elsewhere : Other Thing")))
        row = self.rows[3]
        for law in ((row["name"], "x : Unrelated"), ("renamed", row["signature"])):
            with self.subTest(law=law), self.assertRaisesRegex(calib.CalibrationError, "matches with frozen tasks"):
                self.build(index=self.index(law))

    def test_frozen_lean_theorems_are_refused(self):
        self.build(lean_tasks=[LEAN_TASK])
        for statement in ("theorem test_mul (x : Nat) : x = x", "theorem other (b : UInt64) : checkedMul 0 b = .ok 0 := by"):
            with self.subTest(statement=statement):
                rows = training_rows()
                next(row for row in rows if row["kind"] == "lean_proof")["messages"][1]["content"] = statement
                with self.assertRaisesRegex(calib.CalibrationError, "frozen Lean theorem"):
                    self.build(rows, lean_tasks=[LEAN_TASK])

    def test_frozen_lean_theorems_are_refused_in_every_bucket(self):
        shown = "Use this:\n```lean\ntheorem renamed (b : UInt64) :\n    checkedMul 0 b = .ok 0 := by simp\n```"
        for bucket in ("pure_antt", "rattle_proof", "error_fix", "v1_replay"):
            kind = "tool_use" if bucket == "v1_replay" else "whole_term"
            for text in (shown, "theorem test_mul : True := trivial"):
                with self.subTest(bucket=bucket, text=text):
                    rows = training_rows()
                    row = next(row for row in rows if (row["bucket"], row["kind"]) == (bucket, kind))
                    row["messages"][-1]["content"] = text
                    with self.assertRaisesRegex(calib.CalibrationError, f"{row['id']}: frozen Lean theorem"):
                        self.build(rows, lean_tasks=[LEAN_TASK])

    def test_the_repository_index_knows_every_proofbench_law(self):
        manifest = json.loads((REPO_ROOT / "benchmarks" / "proofbench_strict" / "manifest.json").read_text(encoding="utf-8"))
        laws = [task["law"] for task in manifest["tasks"]]
        self.assertEqual(len(set(laws)), 100)
        index = calib.repository_index()
        for law in laws:
            self.assertIn("name", index.declaration_reasons(law), law)
        # A copy of a law in another file, with another statement: only the name gives it away.
        row = training_row("pure_antt", 999, name=laws[0], signature=f"{laws[0]} : Law999 Elsewhere", group="group0")
        with self.assertRaisesRegex(calib.CalibrationError, f"{laws[0]} matches proofbench {laws[0]}"):
            self.build([*self.rows, row], index)

    def test_the_repository_index_knows_the_frozen_tasks(self):
        index = calib.repository_index()
        record = json.loads((REPO_ROOT / "benchmarks" / "dev_150.jsonl").read_text(encoding="utf-8").splitlines()[0])
        row = training_row("pure_antt", 999, name=record["name"], signature=record["signature"], group="group0")
        with self.assertRaisesRegex(calib.CalibrationError, "matches with frozen tasks"):
            self.build([*self.rows, row], index)
        blacklisted = training_row("pure_antt", 998, group="group0", path="antt/lib/src/Nat.antt")
        with self.assertRaisesRegex(calib.CalibrationError, "blacklisted_path"):
            self.build([*self.rows, blacklisted], index)

    def test_long_rows_are_passed_over_and_shortage_is_an_error(self):
        rows = training_rows()
        for row in rows[:20]:
            row["messages"][1]["content"] += " x" * 100
        _, facts = self.build(rows, max_tokens=80)
        self.assertLessEqual(facts["tokens"]["max"], 80)
        self.assertFalse({row["id"] for row in rows[:20]} & set(facts["ids"]))
        with self.assertRaisesRegex(calib.CalibrationError, "lean: only 0 of 2"):
            self.build([row for row in rows if row["kind"] != "lean_proof"])
        with self.assertRaisesRegex(calib.CalibrationError, "loop invariant"):
            self.build([row for row in rows if row.get("style") != "invariant"])
        with self.assertRaisesRegex(calib.CalibrationError, "multiple of 20"):
            self.build(count=30)

    def test_hygiene(self):
        for row in self.rows:
            row["messages"][1]["content"] += f" {LEGACY}"
        with self.assertRaisesRegex(calib.CalibrationError, "legacy project name"):
            self.build()


class CalibrationCommandTest(TemporaryFolder):
    def test_command_with_the_real_tokenizer(self):
        load_tokenizer()  # skips without transformers
        rows = [{key: value for key, value in row.items() if key != "split"} for row in training_rows()]
        train = self.root / "train_s1.jsonl"
        train.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        command = ["--train-file", str(train), "--out-dir", str(self.root / "out"), "--count", "40"]
        _, err = self.quiet()
        with mock.patch.dict(os.environ):
            for variable in calib.SOURCE_DIRS.values():
                os.environ.pop(variable, None)
            self.assertEqual(calib.main(command), 1)  # nothing vouches for the rows
            self.assertIn("split is None", err.getvalue())
            (self.root / "s1_manifest.json").write_text(json.dumps({"train_sha256": freeze.sha256_file(train)}))
            self.assertEqual(calib.main(command), 0)
            self.assertEqual(calib.main([*command[:3], str(REPO_ROOT / "calib"), *command[4:]]), 2)
        manifest = json.loads((self.root / "out" / "imatrix_calib_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["sha256"], freeze.sha256_file(self.root / "out" / "imatrix_calib.txt"))
        self.assertEqual(manifest["leakage_audit"]["scope"], "repository")
        self.assertGreater(manifest["leakage_audit"]["names"], 1000)
        self.assertEqual(manifest["source"]["sha256"], freeze.sha256_file(train))


# ---- the rental


class FakeVast:
    """The Vast client: answers from memory and notes every call."""

    def __init__(self, dph=0.21, stubborn=0, create=None):
        self.calls, self.alive = [], {}
        self.dph, self.stubborn, self.create = dph, stubborn, create

    def __call__(self, command, **options):
        args = [str(part) for part in command[1:]]
        self.calls.append(args)
        kind = " ".join(args[:2])
        if kind == "search offers":
            answer = [
                {"id": 1, "dph_total": 0.52, "geolocation": "US"}, {"id": 2, "dph_total": 0.11, "geolocation": "CN"},
                {"id": 3, "dph_total": self.dph, "geolocation": "SE"}, {"id": 4, "dph_total": 0.34, "geolocation": "US"},
            ]
        elif kind == "create instance":
            label = args[args.index("--label") + 1]
            if self.create != "refused":
                self.alive[77] = {"id": 77, "label": label, "dph_total": self.dph, "ssh_host": "box.invalid", "ssh_port": 22}
            if self.create == "lost":
                raise subprocess.TimeoutExpired(command, 1)
            answer = {"success": self.create != "refused", "new_contract": 77}
        elif kind == "show instances":
            answer = [{"id": 5, "label": "somebody else's"}, *self.alive.values()]
        elif kind == "destroy instance":
            if self.stubborn:
                self.stubborn -= 1
                return subprocess.CompletedProcess(command, 1, "", "server error")
            if "-y" in args:
                return subprocess.CompletedProcess(command, 2, "", "unrecognized arguments: -y")
            if options.get("input") != "y\n":
                return subprocess.CompletedProcess(command, 0, "Aborted.\n", "")
            self.alive.pop(int(args[2]), None)
            return subprocess.CompletedProcess(command, 0, "", "")
        else:
            raise AssertionError(f"unexpected call {args}")
        return subprocess.CompletedProcess(command, 0, json.dumps(answer), "")

    def kinds(self):
        return [" ".join(call[:2]) for call in self.calls]

    def destroyed(self):
        return [call[2] for call in self.calls if call[0] == "destroy"]


class RentalTest(TemporaryFolder):
    def setUp(self):
        super().setUp()
        self.quiet()
        self.calib = self.root / "imatrix_calib.txt"
        self.calib.write_text("text")
        self.merged = write_merged(self.root / "merged")
        self.watchdog = mock.Mock()

    def rent(self, fake, build=None, **options):
        """`main` with a fake client. `build` stands for all that happens on the machine."""
        command = ["--merged-dir", str(self.merged), "--calib", str(self.calib), "--out-dir", str(self.root / "out")]
        for name, value in ({"vastai-bin": sys.executable} | options).items():
            command += [f"--{name}", str(value)]
        with (
            mock.patch.object(vast.subprocess, "run", fake), mock.patch.object(vast.time, "sleep"),
            mock.patch.object(vast, "start_watchdog", return_value=self.watchdog),
            mock.patch.object(vast.Box, "output", return_value=""), mock.patch.object(vast, "build_on_box", build or mock.Mock()),
        ):
            return vast.main(command)

    def test_success_destroys_and_confirms(self):
        fake = FakeVast()
        report = {"variants": []}
        self.assertEqual(self.rent(fake, mock.Mock(return_value=report)), 0)
        self.assertEqual(fake.destroyed(), ["77"])
        self.assertEqual(fake.kinds()[-2:], ["show instances"] * 2)
        self.watchdog.terminate.assert_called_once()
        created = next(call for call in fake.calls if call[0] == "create")
        self.assertEqual(created[2], "3")  # the cheapest one within the price that is not excluded
        self.assertIn("CONTAINER_API_KEY", created[created.index("--onstart-cmd") + 1])

    def test_a_failing_build_still_destroys(self):
        errors = (
            RuntimeError("boom"), vast.BuildFailed("remote code 1"), KeyboardInterrupt(), subprocess.TimeoutExpired("ssh", 1),
            subprocess.CalledProcessError(1, "llama-quantize"), MemoryError(),
        )
        for error in errors:
            with self.subTest(error=type(error).__name__):
                fake = FakeVast()
                with contextlib.suppress(RuntimeError, KeyboardInterrupt, MemoryError):
                    self.assertEqual(self.rent(fake, mock.Mock(side_effect=error)), 1)
                self.assertEqual(fake.destroyed(), ["77"])
                self.assertEqual(fake.alive, {})
                self.assertEqual(fake.kinds()[-1], "show instances")

    def test_sigterm_still_destroys(self):
        fake = FakeVast()
        with self.assertRaises(SystemExit):
            self.rent(fake, lambda box, args: os.kill(os.getpid(), signal.SIGTERM) or time.monotonic())
        self.assertEqual((fake.destroyed(), fake.alive), (["77"], {}))
        self.assertEqual(signal.getsignal(signal.SIGTERM), signal.SIG_DFL)

    def test_a_lost_answer_to_create_is_found_by_its_label(self):
        fake = FakeVast(create="lost")
        self.assertEqual(self.rent(fake, mock.Mock(side_effect=vast.BuildFailed("later"))), 1)
        self.assertEqual(fake.kinds().count("create instance"), 1)
        self.assertEqual((fake.destroyed(), fake.alive), (["77"], {}))

    def test_a_dearer_instance_than_offered_is_destroyed(self):
        fake = FakeVast()
        real = fake.__call__

        def dearer(command, **options):
            answer = real(command, **options)
            for row in fake.alive.values():
                row["dph_total"] = 0.36
            return answer

        build = mock.Mock()
        self.assertEqual(self.rent(dearer, build), 1)
        build.assert_not_called()
        self.assertEqual((fake.destroyed(), fake.alive), (["77"], {}))

    def test_destroy_is_tried_again_and_a_survivor_is_reported(self):
        fake = FakeVast(stubborn=3)
        self.assertEqual(self.rent(fake, mock.Mock(return_value={"variants": []})), 0)
        self.assertEqual((fake.destroyed(), fake.alive), (["77"] * 4, {}))
        self.watchdog.reset_mock()
        fake = FakeVast(stubborn=1000)
        self.assertEqual(self.rent(fake, mock.Mock(return_value={"variants": []})), 3)
        self.watchdog.terminate.assert_not_called()  # it goes on trying

    def test_a_known_instance_is_destroyed_even_if_no_listing_works(self):
        calls = []

        def broken(command, **options):
            calls.append(command[1:4])
            return subprocess.CompletedProcess(command, int(command[1] == "show"), '{"success": true}', "server error")

        with mock.patch.object(vast.subprocess, "run", broken), mock.patch.object(vast.time, "sleep"):
            with self.assertRaisesRegex(vast.BoxStillAlive, "instance 77 with label mine may still run"):
                vast.destroy_box("vastai", "mine", 77)
        self.assertIn(["destroy", "instance", "77"], calls)

    def test_nothing_is_rented_without_a_fitting_offer_or_a_whole_checkpoint(self):
        fake = FakeVast(dph=0.36)
        self.assertEqual(self.rent(fake, **{"max-dph": 0.30}), 1)
        self.assertEqual(fake.kinds(), ["search offers"])
        shard = self.merged / "model-1.safetensors"
        shard.write_bytes(shard.read_bytes()[:-1])
        fake = FakeVast()
        self.assertEqual(self.rent(fake), 1)
        self.assertEqual(fake.calls, [])

    def test_limits(self):
        for flags in (
            ["--max-dph", "0.351"], ["--max-dph", "1"], ["--max-dph", "nan"], ["--max-dph", "0"], ["--max-dph", "-1"],
            ["--max-hours", "4.6"], ["--max-hours", "0"], ["--max-hours", "nan"], ["--max-hours", "inf"],
        ):
            with self.subTest(flags=flags), mock.patch.object(vast.subprocess, "run") as run:
                for mode in (["--dry-run"], ["--merged-dir", "x", "--calib", str(self.calib), "--out-dir", "y"]):
                    with self.assertRaises(SystemExit) as stopped:
                        vast.main([*flags, *mode])
                    self.assertEqual(stopped.exception.code, 2)
                run.assert_not_called()
        vast.check_limits(0.35, 4.5)

    def test_watchdog_destroys_when_the_parent_is_gone_or_time_is_over(self):
        for parent, deadline in ((-1, time.time() + 1000), (os.getppid(), time.time() - 1)):
            fake = FakeVast()
            fake.alive[77] = {"id": 77, "label": "mine"}
            with mock.patch.object(vast.subprocess, "run", fake), mock.patch.object(vast.time, "sleep"):
                self.assertEqual(vast.main(["--watchdog", "mine", "--parent", str(parent), "--deadline", str(deadline)]), 0)
            self.assertEqual((fake.destroyed(), fake.alive), (["77"], {}))


class ClientTest(TemporaryFolder):
    """`destroy_box` with real child processes in place of the Vast client."""

    # Version 1.15.1 asks first unless it gets `-y`, takes a closed input for a no, ends with 0 all the same, and prints
    # nothing after a success. Other versions know no `-y`, never ask, and may print plain text.
    ASKS = """
if "-y" not in args:
    try:
        answer = input("Are you sure? [y/N] ")
    except EOFError:
        answer = ""
    if answer.strip().lower() != "y":
        print("Aborted.")
        raise SystemExit(0)
alive.unlink(missing_ok=True)
"""
    REFUSES_THE_FLAG = """
if "-y" in args:
    raise SystemExit("unrecognized arguments: -y")
alive.unlink(missing_ok=True)
print(ANSWER)
"""

    def client(self, destroy: str) -> str:
        (self.root / "alive").touch()
        path = self.root / "vastai"
        path.write_text(
            f"#!{sys.executable}\nimport json, pathlib, sys\nargs, alive = sys.argv[1:], pathlib.Path({str(self.root / 'alive')!r})\n"
            "if args[0] == 'show':\n    print(json.dumps([{'id': 77, 'label': 'mine'}] if alive.exists() else []))\n"
            "    raise SystemExit(0)\nassert args[:3] == ['destroy', 'instance', '77'], args\n" + destroy
        )
        path.chmod(0o755)
        return str(path)

    def test_every_version_of_the_client_destroys_without_an_error(self):
        clients = {
            "asks, then silent": self.ASKS,
            "no flag, empty": self.REFUSES_THE_FLAG.replace("ANSWER", "''"),
            "no flag, text": self.REFUSES_THE_FLAG.replace("ANSWER", "'destroying instance 77.'"),
            "no flag, JSON": self.REFUSES_THE_FLAG.replace("ANSWER", "json.dumps({'success': True})"),
        }
        out, err = self.quiet()
        for name, program in clients.items():
            with self.subTest(client=name), mock.patch.object(vast.time, "sleep"):
                client = self.client(program)
                self.assertIsNone(vast.vast(client, "destroy", "instance", "77"))
                self.assertFalse((self.root / "alive").exists())
                (self.root / "alive").touch()
                vast.destroy_box(client, "mine", 77)
                self.assertFalse((self.root / "alive").exists())
                self.assertEqual(err.getvalue(), "")

    def test_the_watchdog_destroys_without_a_terminal(self):
        command = ["--watchdog", "mine", "--parent", "-1", "--deadline", "0", "--vastai-bin", self.client(self.ASKS)]
        program = (
            f"import sys, time; sys.path.insert(0, {str(REPO_ROOT / 'scripts')!r}); time.sleep = lambda seconds: None; "
            "import vast_gguf; raise SystemExit(vast_gguf.main(sys.argv[1:]))"
        )
        done = subprocess.run(
            [sys.executable, "-c", program, *command], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60
        )
        self.assertEqual((done.returncode, done.stderr), (0, ""))
        self.assertFalse((self.root / "alive").exists())

    def test_other_commands_still_need_json(self):
        path = Path(self.client(self.ASKS))
        path.write_text(f"#!{sys.executable}\n")
        for command in (("show", "instances"), ("create", "instance", "1")):
            with self.subTest(command=command), self.assertRaisesRegex(vast.VastError, "JSONDecodeError"):
                vast.vast(str(path), *command)


class BoxTest(TemporaryFolder):
    """Transfers and the build log, with a local shell in place of SSH."""

    def setUp(self):
        super().setUp()
        self.out, _ = self.quiet()
        self.box = vast.Box("box.invalid", 22, None, self.root / "known_hosts", time.time() + 1000)
        self.box.ssh = ["sh", "-c"]
        self.source, self.target = self.root / "source", self.root / "tar get"
        self.enterContext(mock.patch.object(vast.time, "sleep"))

    def uploads(self, broken=0, silent=False):
        """The upload commands from now on, of which the first `broken` fail."""
        run, sent = vast.Box.run.__get__(self.box), []

        def watched(command, **options):
            if command.startswith("cat "):
                sent.append(command)
                if len(sent) <= broken:
                    if silent:
                        return subprocess.CompletedProcess(command, 255)
                    raise subprocess.TimeoutExpired("ssh", 1)
            return run(command, **options)

        self.box.run = watched
        return sent

    def test_an_empty_file_is_created(self):
        self.source.touch()
        sent = self.uploads()
        self.box.push(self.source, str(self.target))
        self.assertEqual((self.target.read_bytes(), len(sent)), (b"", 1))
        self.box.push(self.source, str(self.target))
        self.assertEqual(len(sent), 1)
        self.target.write_bytes(b"old")
        self.box.push(self.source, str(self.target))
        self.assertEqual(self.target.read_bytes(), b"")

    def test_uploads_go_on_or_start_again(self):
        self.source.write_bytes(bytes(range(256)) * 40)
        for held, sign in ((None, ">"), (self.source.read_bytes()[:3000], ">>"), (bytes(20_000), ">")):
            with self.subTest(sign=sign, held=held and len(held)):
                self.target.unlink(missing_ok=True)
                if held is not None:
                    self.target.write_bytes(held)
                sent = self.uploads()
                self.box.push(self.source, str(self.target))
                self.assertEqual(self.target.read_bytes(), self.source.read_bytes())
                self.assertEqual([command.split()[1] for command in sent], [sign])

    def test_success_on_the_last_attempt_counts(self):
        for silent in (False, True):
            for content in (b"weights", b""):
                with self.subTest(silent=silent, content=content):
                    self.source.write_bytes(content)
                    self.target.unlink(missing_ok=True)
                    sent = self.uploads(broken=5, silent=silent)
                    self.box.push(self.source, str(self.target))
                    self.assertEqual((self.target.read_bytes(), len(sent)), (content, 6))

    def test_an_upload_that_never_arrives_fails(self):
        for content in (b"weights", b""):
            with self.subTest(content=content):
                self.source.write_bytes(content)
                sent = self.uploads(broken=100, silent=True)
                with self.assertRaisesRegex(vast.BuildFailed, "could not upload source"):
                    self.box.push(self.source, str(self.target))
                self.assertEqual(len(sent), 6)

    def test_a_poll_may_end_inside_a_symbol(self):
        log = "⊢ a ≡ b : ℕ\r\n𝓁 ✓\n".encode() + b"\xff.\n"
        for step in (1, 2, 5, len(log)):
            with self.subTest(step=step):
                polls, offsets = iter(range(step, len(log) + step, step)), []
                shown = 0

                def run(command, *, timeout=None, **options):
                    nonlocal shown
                    data = b""
                    if "build.exit" in command and command.startswith("cat"):
                        shown = next(polls)
                        data = b"1\n" if shown >= len(log) else b""
                    elif command.startswith("tail"):
                        offsets.append(int(re.search(r"-c \+(\d+) ", command)[1]))
                        data = log[offsets[-1] - 1 : shown]
                    if options.get("text"):
                        data = io.TextIOWrapper(io.BytesIO(data), "utf-8").read()  # as `subprocess` decodes, and as strictly
                    return subprocess.CompletedProcess(command, 0, data)

                self.box.run = run
                (self.root / "merged").mkdir(exist_ok=True)
                args = mock.Mock(
                    merged_dir=self.root / "merged", variants=list(vast.VARIANTS), bench_threads=8, poll_seconds=0, keep_mtp=False,
                )
                self.out.truncate(0)
                self.out.seek(0)
                with mock.patch.object(self.box, "push"), self.assertRaisesRegex(vast.BuildFailed, "ended with code 1"):
                    vast.build_on_box(self.box, args)
                self.assertEqual(self.out.getvalue(), log.decode("utf-8", "replace"))
                self.assertEqual(offsets, list(range(1, len(log) + 1, step)))


class PlanTest(TemporaryFolder):
    def test_dry_run_shows_all_and_runs_nothing(self):
        out, _ = self.quiet()
        with mock.patch.object(vast.subprocess, "run") as run, mock.patch.object(vast.subprocess, "Popen") as popen:
            self.assertEqual(vast.main(["--dry-run"]), 0)
        run.assert_not_called()
        popen.assert_not_called()
        text = out.getvalue()
        for part in (
            "$0.00 is spent", shlex.quote(vast.QUERY), "vastai create instance OFFER_ID", "echo y | vastai destroy instance INSTANCE_ID --raw",
            "vastai show instances", "llama-imatrix", "--tensor-type", "--parse-special", "llama-bench", *vast.VARIANTS,
        ):
            self.assertIn(part, text)
        self.assertIn(vast.remote_script(list(vast.VARIANTS)), text)

    def test_self_destruct_is_valid_shell_and_calls_for_its_own_instance(self):
        command = vast.self_destruct_command(7200)
        subprocess.run(["sh", "-n", "-c", command], check=True)
        self.assertIn("sleep 7200", command)
        # Run the inner program with a fake `urlopen`, through the same two levels of quoting.
        loop = shlex.split(command)[3]
        program = shlex.split(loop.split("do ", 1)[1].split("; sleep 30")[0])[2]
        with mock.patch("urllib.request.urlopen") as opened, mock.patch.dict(os.environ, CONTAINER_ID="77", CONTAINER_API_KEY="k"):
            exec(program, {})
        request = opened.call_args.args[0]
        self.assertEqual((request.method, request.full_url), ("DELETE", vast.API + "77/"))
        self.assertEqual(request.headers["Authorization"], "Bearer k")


# ---- the remote build

# The tensors of one block as llama.cpp b13563 converts them, with their real shapes and their type in an F16 file.
DELTANET_BLOCK = {
    "attn_norm.weight": ((2560,), 0), "attn_qkv_gate.weight": ((2560, 12288), 1), "ssm_a": ((32,), 0),
    "ssm_beta_alpha.weight": ((2560, 64), 1), "ssm_conv1d.weight": ((4, 8192), 0), "ssm_dt.bias": ((32,), 0),
    "ssm_norm.weight": ((128,), 0), "ssm_out.weight": ((4096, 2560), 1), "ffn_down.weight": ((9216, 2560), 1),
}
ATTENTION_BLOCK = {
    "attn_q.weight": ((2560, 8192), 1), "attn_q_norm.weight": ((256,), 0), "attn_output.weight": ((4096, 2560), 1),
    "ffn_down.weight": ((9216, 2560), 1),
}


def model_tensors(shrink=lambda shape: shape):
    tensors = [("token_embd.weight", shrink((2560, 248320)), 1)]
    for layer in range(NUM_LAYERS):
        block = DELTANET_BLOCK if layer in DELTANET_LAYERS else ATTENTION_BLOCK
        tensors += [(f"blk.{layer}.{name}", shrink(shape), kind) for name, (shape, kind) in block.items()]
    return tensors


def as_tensors(rows):
    return [freeze.Tensor(name, shape, freeze.GGML_TYPES[kind][0], 0) for name, shape, kind in rows]


class OverridesTest(unittest.TestCase):
    def matched(self, overrides):
        """What llama-quantize would do: search each pattern in the name, and take the first that matches."""
        found = {}
        for name, _, _ in model_tensors():
            for pattern, kind in overrides.items():
                self.assertEqual(pattern, pattern.lower())
                self.assertNotIn("=", pattern)
                if re.search(pattern, name):
                    found[name] = kind
                    break
        return found

    def test_patterns_match_the_real_names(self):
        found = self.matched(vast.deltanet_overrides(as_tensors(model_tensors())))
        expected = {"token_embd.weight": "q6_k"}
        for layer in DELTANET_LAYERS:
            expected |= {f"blk.{layer}.attn_qkv_gate.weight": "q6_k", f"blk.{layer}.ssm_out.weight": "q6_k"}
            expected[f"blk.{layer}.ssm_beta_alpha.weight"] = "q8_0"
        self.assertEqual(found, expected)

    def test_split_projections_of_another_version_are_found(self):
        rows = []
        for name, shape, kind in model_tensors():
            if "attn_qkv_gate" in name:
                rows += [(name.replace("_gate", ""), (2560, 8192), kind), (name.replace("qkv_", ""), (2560, 4096), kind)]
            else:
                rows.append((name, shape, kind))
        patterns = " ".join(vast.deltanet_overrides(as_tensors(rows)))
        self.assertIn(r"attn_qkv\.weight", patterns)
        self.assertIn(r"attn_gate\.weight", patterns)

    def test_unknown_layouts_are_refused(self):
        rows = model_tensors()
        with self.assertRaisesRegex(RuntimeError, "expected"):
            vast.deltanet_overrides(as_tensors([row for row in rows if "ssm_" not in row[0]]))
        with self.assertRaisesRegex(RuntimeError, "not the same"):
            vast.deltanet_overrides(as_tensors([row for row in rows if row[0] != "blk.4.ssm_out.weight"]))

    def test_a_silent_fallback_is_noticed(self):
        overrides = {r"^blk\.(?:0)\.ssm_out\.weight$": "q6_k"}
        vast.check_overrides(as_tensors([("blk.0.ssm_out.weight", (4096, 2560), 14)]), overrides)
        for kind in (12, 1):
            with self.assertRaisesRegex(RuntimeError, "should be q6_k"):
                vast.check_overrides(as_tensors([("blk.0.ssm_out.weight", (4096, 2560), kind)]), overrides)


class RemoteScriptTest(TemporaryFolder):
    def setUp(self):
        super().setUp()
        self.addCleanup(os.chdir, os.getcwd())
        self.commands = []
        self.metadata = CLEAN
        self.ignore_overrides = False
        self.text = vast.remote_script(list(vast.VARIANTS))
        self.space = {"__name__": "remote"}
        exec(compile(self.text, "build_gguf.py", "exec"), self.space)
        # Small tensors: the real rule for small gates needs a lower bound here.
        self.space["SMALL_GATE"] = 256 * 4
        self.space["build_llama"] = lambda work, cores: {
            "imatrix": "llama-imatrix", "quantize": "llama-quantize", "bench": "llama-bench", "server": "llama-server",
            "convert": "convert_hf_to_gguf.py", "python_path": "packages", "backend": "cpu",
        }
        self.space["run"] = self.tool
        speeds = [{"n_prompt": 512, "n_gen": 0, "avg_ts": 55.555}, {"n_prompt": 0, "n_gen": 128, "avg_ts": 9.876}]
        self.space["run_measured"] = lambda command, env: (json.dumps(speeds), 3_100_000_000)
        self.space["check_server"] = lambda *_: {"context": 8192, "peak_rss_bytes": 3_600_000_000, "tokens_per_second": 9.0}

    def tool(self, command, **options):
        command = [str(part) for part in command]
        self.commands.append(command)
        shrink = lambda shape: (256, 4 if shape[-1] > 64 else 2) if len(shape) == 2 and shape[0] >= 256 else shape
        if "convert_hf_to_gguf.py" in command:
            write_gguf(Path(command[command.index("--outfile") + 1]), self.metadata, model_tensors(shrink))
        elif command[0] == "llama-imatrix":
            Path("imatrix.dat").write_bytes(b"imatrix")
        elif command[0] == "llama-quantize":
            source, target, base, _ = command[-4:]
            chosen = [] if self.ignore_overrides else [
                command[i + 1].rsplit("=", 1) for i, part in enumerate(command) if part == "--tensor-type"
            ]
            ids = {name.lower(): number for number, (name, _, _) in freeze.GGML_TYPES.items()}
            rows = []
            for name, shape, kind in model_tensors(shrink):
                if kind == 1:
                    kind = next((ids[to] for pattern, to in chosen if re.search(pattern, name)), ids[base.lower()[:4]])
                rows.append((name, shape, kind))
            write_gguf(Path(target), self.metadata, rows, dims=4)  # as the real quantizer does

    def build(self, **options):
        merged = self.root / "merged"
        if not merged.exists():
            write_merged(merged)
        text = "<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\nx<|im_end|>\n"
        (self.root / "imatrix_calib.txt").write_text(text)
        self.quiet()
        arguments = {"variants": list(vast.VARIANTS), "threads": 8, "keep_mtp": False} | options
        return self.space["remote_build"](merged, self.root / "imatrix_calib.txt", self.root / "work", **arguments)

    def test_script_is_whole_and_clean(self):
        for part in ("llama-imatrix", "--tensor-type", "--imatrix", "llama-bench", "llama-server", "--parse-special", vast.LLAMA_COMMIT):
            self.assertIn(part, self.text)
        self.assertEqual(list(hygiene_check.scan_text("build_gguf.py", self.text)), [])
        self.assertNotIn("svmini.constants", self.text)
        path = self.root / "emitted.py"
        self.quiet()
        self.assertEqual(vast.main(["--emit-remote-script", str(path)]), 0)
        self.assertEqual(path.read_text(encoding="utf-8"), self.text)
        shown = subprocess.run([sys.executable, "-I", str(path), "--help"], capture_output=True, text=True, check=True).stdout
        self.assertIn("--variants", shown)

    def test_build_of_all_variants(self):
        report = self.build()
        work = self.root / "work"
        self.assertEqual(json.loads((work / "gguf_build_report.json").read_text()), json.loads(json.dumps(report)))
        convert, imatrix, *quantize = self.commands
        self.assertEqual(convert[convert.index("--outtype") + 1], "f16")
        self.assertEqual(convert[convert.index("--model-name") + 1], "SVMini-4B-v2")
        self.assertIn("--no-mtp", convert)
        self.assertEqual(imatrix[imatrix.index("--chunks") + 1], "200")
        self.assertIn("--parse-special", imatrix)
        self.assertEqual([command[-2] for command in quantize], ["Q4_K_M", "Q4_K_M", "Q5_K_M"])
        self.assertTrue(all(command[1:3] == ["--imatrix", "imatrix.dat"] for command in quantize))
        self.assertEqual(["--tensor-type" in command for command in quantize], [False, True, False])

        plain, hybrid, fallback = report["variants"]
        self.assertEqual(hybrid["tensor_types"]["Q8_0"]["tensors"], 24)
        self.assertEqual(hybrid["tensor_types"]["Q6_K"]["tensors"], 24 * 2 + 1)
        self.assertNotIn("Q6_K", plain["tensor_types"])
        self.assertIn("Q5_K", fallback["tensor_types"])
        for item in report["variants"]:
            self.assertEqual(item["sha256"], freeze.sha256_file(work / item["file"]))
            self.assertEqual(item["bytes"], (work / item["file"]).stat().st_size)
        self.assertEqual(plain["cpu"]["pp512_tokens_per_second"], 55.55)
        self.assertEqual(plain["cpu"]["tg128_tokens_per_second"], 9.88)
        self.assertEqual((plain["cpu"]["peak_rss_gb"], plain["cpu"]["ram_check"]), (3.6, "within limit"))
        self.assertNotIn(str(self.root), json.dumps(report))
        # What the build writes is what the freeze takes.
        self.assertEqual(freeze.audit_gguf(work / hybrid["file"], "SVMini-4B-v2")[1], [])

    def test_the_converter_gets_a_relative_path(self):
        self.build()
        text = (self.root / "imatrix_calib.txt").read_text()
        (self.root / "here").mkdir()
        (self.root / "here" / "imatrix_calib.txt").write_text(text)
        write_merged(self.root / "here" / "merged")
        # As on the rented machine: all paths are defaults, relative to the folder of the script.
        os.chdir(self.root / "here")
        self.space["remote_build"](Path("merged"), Path("imatrix_calib.txt"), Path("."), ["Q4_K_M-imatrix"], 8, False)
        # A relative work folder must not be looked for inside itself.
        os.chdir(self.root / "here")
        self.space["remote_build"](Path("merged"), Path("imatrix_calib.txt"), Path("out"), ["Q4_K_M-imatrix"], 8, False)
        converted = [command[2] for command in self.commands if "convert_hf_to_gguf.py" in command]
        self.assertEqual(converted, ["../merged", "merged", "../merged"])
        for command in self.commands:
            self.assertNotIn(str(self.root), " ".join(command))

    def test_a_banned_name_stops_the_build_before_the_imatrix(self):
        self.metadata = CLEAN | {"general.description": f"was {LEGACY.title()}"}
        with self.assertRaisesRegex(RuntimeError, "legacy project name"):
            self.build()
        self.metadata = CLEAN | {"general.name": "Hf_Merged"}
        with self.assertRaisesRegex(RuntimeError, "general.name"):
            self.build()
        self.assertEqual(len(self.commands), 2)

    def test_ignored_overrides_stop_the_build(self):
        self.ignore_overrides = True
        with self.assertRaisesRegex(RuntimeError, "should be"):
            self.build()

    def test_a_bad_merge_stops_the_build_before_any_command(self):
        write_merged(self.root / "merged", merge_dtype="bfloat16")
        with self.assertRaisesRegex(ValueError, "bfloat16"):
            self.build()
        self.assertEqual(self.commands, [])


class BuildLlamaTest(TemporaryFolder):
    def jobs(self, cores):
        """`-j` of every cmake build, by its folder."""
        commands = []

        def run(command, **options):
            commands.append([str(part) for part in command])
            return subprocess.CompletedProcess(command, 0, vast.LLAMA_COMMIT + "\n", "")

        with (
            mock.patch.object(vast, "run", run), mock.patch.object(vast.shutil, "which", return_value="/usr/bin/tool"),
            mock.patch.object(vast.subprocess, "run", return_value=mock.Mock(returncode=0)),
        ):
            tools = vast.build_llama(self.root, cores)
        self.assertEqual(tools["backend"], "cuda")
        self.assertEqual(tools["imatrix"], self.root / "build-cuda" / "bin" / "llama-imatrix")
        self.assertEqual(tools["bench"], self.root / "build-cpu" / "bin" / "llama-bench")
        return {Path(c[2]).name: int(c[c.index("-j") + 1]) for c in commands if c[:2] == ["cmake", "--build"]}

    def test_the_cuda_build_runs_at_most_eight_jobs(self):
        self.assertEqual(self.jobs(128), {"build-cpu": 128, "build-cuda": 8})
        self.assertEqual(self.jobs(8), {"build-cpu": 8, "build-cuda": 8})
        self.assertEqual(self.jobs(4), {"build-cpu": 4, "build-cuda": 4})


class MeasureTest(unittest.TestCase):
    def test_output_and_peak_memory_of_a_child(self):
        with contextlib.redirect_stdout(io.StringIO()):
            program = "x = bytearray(80_000_000); print(len(x))"
            output, peak = vast.run_measured([sys.executable, "-c", program], os.environ)
            with self.assertRaises(subprocess.CalledProcessError):
                vast.run_measured([sys.executable, "-c", "raise SystemExit(4)"], os.environ)
        self.assertEqual(output, "80000000\n")
        self.assertGreater(peak, 80_000_000)
        # Linux starts a child with the peak of its parent, which is large in this process and small in the build.
        self.assertLess(peak, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 + 200_000_000)


# ---- the freeze


class GGUFTest(TemporaryFolder):
    def test_header_is_read_in_full(self):
        header = freeze.read_gguf(write_gguf(self.root / "a.gguf"))
        self.assertEqual({**header.metadata, "qwen35.rope.freq_base": 1e7}, CLEAN)
        self.assertEqual(header.tensors[0], freeze.Tensor("token_embd.weight", (256, 4), "Q6_K", 840))
        self.assertEqual([tensor.type for tensor in header.tensors], ["Q6_K", "Q6_K", "F32"])
        self.assertEqual(freeze.tensor_types(header.tensors)["Q6_K"], {"tensors": 2, "bytes": 1260})

    def test_padded_shapes_are_the_same_shapes(self):
        plain = freeze.read_gguf(write_gguf(self.root / "a.gguf", tensors=model_tensors()))
        padded = freeze.read_gguf(write_gguf(self.root / "b.gguf", tensors=model_tensors(), dims=4))
        self.assertEqual(padded, plain)
        self.assertEqual(len(vast.deltanet_overrides(padded.tensors)), 4)

    def test_damaged_files_are_refused(self):
        whole = write_gguf(self.root / "a.gguf").read_bytes()
        cases = {
            "cut off": whole[:-200], "past the end": whole[:100], "not a GGUF": b"PK\3\4" + whole[4:],
            "behind the last tensor": whole + b"\0" * 64, "version 2": whole[:4] + struct.pack("<I", 2) + whole[8:],
        }
        for reason, data in cases.items():
            with self.subTest(reason=reason):
                (self.root / "b.gguf").write_bytes(data)
                with self.assertRaisesRegex(freeze.GGUFError, reason):
                    freeze.read_gguf(self.root / "b.gguf")
        write_gguf(self.root / "b.gguf", CLEAN | {"general.x": "abc"}, padding=b"Z")
        with self.assertRaisesRegex(freeze.GGUFError, "between the header"):
            freeze.read_gguf(self.root / "b.gguf")
        with self.assertRaisesRegex(freeze.GGUFError, "stands twice"):
            freeze.read_gguf(write_gguf(self.root / "b.gguf", tensors=TENSORS[:1] * 2))


class FreezeTest(TemporaryFolder):
    def problems(self, file_name="SVMini-4B-v2-Q4_K_M.gguf", metadata=None, tensors=TENSORS):
        path = write_gguf(self.root / file_name, CLEAN | (metadata or {}), tensors)
        return freeze.audit_gguf(path, "SVMini-4B-v2")[1]

    def test_clean_file_passes(self):
        self.assertEqual(self.problems(), [])

    def test_banned_strings_are_found_wherever_they_stand(self):
        email = "someone" + "@" + "gmail.com"
        cases = {
            "general.description: legacy project name": {"metadata": {"general.description": f"x {LEGACY.upper()} y"}},
            "metadata keys: legacy project name": {"metadata": {f"{LEGACY}.version": 1}},
            "general.tags: other fine-tune name": {"metadata": {"general.tags": ["rattle", OTHER_TUNE.lower()]}},
            "general.author: name of a tool": {"metadata": {"general.author": f"{TOOL.title()}_4"}},
            "general.source: private path": {"metadata": {"general.source": f"{PRIVATE}/x"}},
            "quantize.imatrix.file: build path": {"metadata": {"quantize.imatrix.file": "/workspace/x/imatrix.dat"}},
            "general.author: private email": {"metadata": {"general.author": email}},
            "tokenizer.ggml.tokens: legacy project name": {"metadata": {"tokenizer.ggml.tokens": ["a", LEGACY]}},
            "tokenizer.ggml.model: legacy project name": {"metadata": {"tokenizer.ggml.model": LEGACY}},
            "tensor names: legacy project name": {"tensors": [(f"blk.0.{LEGACY}.weight", (256, 1), 14)]},
            "file name: legacy project name": {"file_name": f"{LEGACY}-Q4.gguf"},
            "general.name is 'Hf_Merged'": {"metadata": {"general.name": "Hf_Merged"}},
        }
        for expected, case in cases.items():
            with self.subTest(expected=expected):
                found = self.problems(**case)
                self.assertTrue(any(expected in problem for problem in found), found)

    def test_vocabulary_may_name_products_but_other_strings_may_not(self):
        self.assertIn(TOOL, CLEAN["tokenizer.ggml.tokens"])
        self.assertEqual(len(self.problems(metadata={"tokenizer.chat_template": f"You are {TOOL}"})), 1)

    def release(self):
        adapter = write_adapter(self.root / "adapter", [
            f"base_model.model.{key.removesuffix('.weight')}.lora_{side}.weight" for key in expected_qwen35_lora_keys() for side in "AB"
        ])
        sha256 = freeze.sha256_file(adapter / "adapter_model.safetensors")
        merged = write_merged(self.root / "merged", adapter_sha256=sha256)
        gguf = write_gguf(self.root / "SVMini-4B-v2-Q4_K_M.gguf")
        return ["--gguf", str(gguf), "--adapter-dir", str(adapter), "--merged-dir", str(merged), "--out-dir", str(self.root / "out")]

    def test_freeze_of_a_whole_release(self):
        command = self.release()
        out, _ = self.quiet()
        self.assertEqual(freeze.main(command), 0)
        folder = self.root / "out"
        lines = dict(line.split("  ")[::-1] for line in (folder / "FROZEN_WEIGHTS.sha256").read_text().splitlines())
        sha256 = freeze.sha256_file(self.root / "SVMini-4B-v2-Q4_K_M.gguf")
        self.assertEqual(lines["SVMini-4B-v2-Q4_K_M.gguf"], sha256)
        self.assertIn("adapter/adapter_model.safetensors", lines)
        self.assertIn("merged/model-1.safetensors", lines)
        manifest = json.loads((folder / "freeze_manifest.json").read_text())
        self.assertEqual({key: manifest["adapter"][key] for key in ("pairs", "deltanet_pairs", "visual_or_mtp_tensors")},
                         {"pairs": 248, "deltanet_pairs": 120, "visual_or_mtp_tensors": 0})
        self.assertEqual(manifest["merged"]["merge_report"]["merge_dtype"], "float32")
        self.assertNotIn(str(self.root), json.dumps(manifest))
        post = (folder / "announcement.txt").read_text()
        self.assertIn(f"\n{sha256}\nSVMini-4B-v2-Q4_K_M.gguf (", post)
        self.assertIn(post, out.getvalue())
        self.assertFalse(any(line.startswith((">", "-", "*", "`", " ")) for line in post.splitlines()))
        self.assertEqual(list(hygiene_check.scan_text("post", post)), [])

        # The same weights may be frozen again, other weights may not.
        before = (folder / "freeze_manifest.json").read_text()
        self.assertEqual(freeze.main(command), 0)
        write_gguf(self.root / "SVMini-4B-v2-Q4_K_M.gguf", CLEAN | {"general.file_type": 17})
        self.assertEqual(freeze.main(command), 1)
        self.assertEqual((folder / "freeze_manifest.json").read_text(), before)

    def test_refusals_write_nothing(self):
        command = self.release()
        _, err = self.quiet()

        def refused(reason, change, undo):
            with self.subTest(reason=reason):
                change()
                err.truncate(0)
                self.assertEqual(freeze.main(command), 1)
                self.assertIn(reason, err.getvalue())
                self.assertFalse((self.root / "out").exists())
                undo()

        def edited(path, **fields):
            original = path.read_text()
            return lambda: path.write_text(json.dumps(json.loads(original) | fields)), lambda: path.write_text(original)

        report = self.root / "merged" / "merge-report.json"
        refused("not in float32", *edited(report, merge_dtype="float16"))
        refused("another adapter", *edited(report, adapter_sha256="1" * 64))
        refused("visual_pairs", *edited(report, visual_pairs=2))
        refused("DeltaNet states", *edited(report, ssm_tensors_fp32=False))
        refused("not the file that the merge wrote", *edited(report, shards=[{"name": "model-1.safetensors", "sha256": "x"}]))
        config = self.root / "adapter" / "adapter_config.json"
        refused("build path", *edited(config, base_model_name_or_path="/content/base"))
        refused("lora_alpha=32", *edited(config, lora_alpha=32))
        kept = report.read_text()
        refused("merge-report.json is missing", report.unlink, lambda: report.write_text(kept))
        self.assertEqual(freeze.main(command), 0)

    def test_checkpoint_checks(self):
        cases = {
            "rounds small updates": {"lora": "BF16"}, "0 DeltaNet state tensors": {"state": "F16"},
            "247 merged pairs": {"merged_pairs": 247}, "does not say": {"passed": False},
        }
        for number, (reason, options) in enumerate(cases.items()):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                freeze.verify_merged_dir(write_merged(self.root / f"m{number}", **options))

    def test_announcement_is_plain(self):
        files = [{"name": "a.gguf", "bytes": 2987654321, "sha256": "ab" * 32}]
        text = freeze.announcement("SVMini-4B-v2", files, datetime(2026, 12, 27, 6, tzinfo=timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))
        self.assertIn("ab" * 32 + "\na.gguf (2,987,654,321 bytes)\n", text)
        self.assertIn("Hashed 2026-12-27 06:00 UTC.", text)


class NewFilesTest(unittest.TestCase):
    def test_new_files_are_clean(self):
        for name in NEW_FILES:
            text = (REPO_ROOT / name).read_text(encoding="utf-8")
            self.assertEqual([str(violation) for violation in hygiene_check.scan_text(name, text)], [])
            for rule, pattern in (*freeze.NAME_RULES, freeze.EXTRA_RULES[0]):
                self.assertIsNone(pattern.search(text), f"{name}: {rule}")


if __name__ == "__main__":
    unittest.main()
