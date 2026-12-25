"""Expert iteration: the gate of the pool, what a round teaches, when S3 ends, and the preference trainer.

No real model or checker runs here. The problems come from a small invented library, `FakeChecker` judges a term by the words
in it, and `Scripted` answers as a test tells it to. The tests of the trainer use a random model with tiny matrices.
"""
from __future__ import annotations

from collections import Counter
import contextlib
import functools
import io
import json
import math
from pathlib import Path
import re
import sys
import tempfile
import types
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))  # for `python3 -m unittest tests/test_self_train.py`
from support import HAVE_TRANSFORMERS, REPO_ROOT, load_tokenizer, needs_sources, needs_torch, sources, tokenizer_path

import build_s1_corpus
import mine_s3_pool
import run_s3_round
import train
import train_dpo
from svmini import eval_engine, self_train
from svmini.antt_checker import BENCH_PROJECT, AnttChecker, Status
from svmini.corpus import SourceFile, tasks_of
from svmini.eval_engine import CheckpointMismatch, load_frozen, read_jsonl
from svmini.leakage import BLACKLISTED_PATHS, ForbiddenIndex, audit_training_records
from svmini.masking import IGNORE_INDEX, TokenizedConversation, tokenize_conversation, verify_conversation_mask
from svmini.self_train import (
    Attempt, PoolError, PoolProblem, PromptTooLong, balanced, checker_goal, failure_mode, harvest_dpo_pairs, harvest_error_fix_pairs,
    keep_dpo, keep_trainable, most_informative, pair_conversations, refusal, replay_anchor, select_ei_examples, should_stop_s3,
)

NEW_FILES = (
    "svmini/self_train.py", "scripts/mine_s3_pool.py", "scripts/run_s3_round.py", "scripts/train_dpo.py", "tests/test_self_train.py",
)
LIBRARY = "antt/lib/src/Toy.antt"
SECRET = "hidden-lemma xs (rev-cons-step xs) ∙ another-hidden-lemma xs xs"
SOURCE = f"""\
module Toy

use Nat
use List

pub shift-law : (a b c : Nat) → (a + b) + c ≡ a + (b + c)
shift-law a b c = trans (ap (λ x. x + c) (comm-step a b)) (assoc-step b a c ∙ sym (comm-step a (b + c)))

pub rev-twice : (xs : List Nat) → rev (rev xs) ≡ xs
rev-twice xs = {SECRET}

pub map-fuse : (f g : Nat → Nat) (xs : List Nat) → map f (map g xs) ≡ map (λ x. f (g x)) xs
map-fuse f g xs = elim xs [ nil ↦ refl | cons y ys ih ↦ ap₂ cons (sym (beta-step f g y)) (ih ∙ map-step f g ys) ]

pub div-bound : (n d : Nat) → 0 < d → d * (n div d) ≤ n
div-bound n d pos-d = le-trans (mul-mono d (div-step n d pos-d)) (le-add (d * (n div d)) (rest n d) ∙ div-rest-step n d)

pub tiny-law : (n : Nat) → n + 0 ≡ n
tiny-law n = add-zero-right n

pub swap-law : (p q : Nat) → p * q + q ≡ q * suc p
swap-law p q = trans (ap (λ x. x + q) (mul-comm-step p q)) (sym (mul-suc-step q p) ∙ refl-step (q * suc p))
"""
RIGHT = "right-step a b"
LOG = "src/Lib.antt:4:9: {}: the term is refused\n"


def words(text: str) -> int:
    return len(text.split())


class FakeChecker(AnttChecker):
    """Judges a module by its last clause and starts no program. `right-…` proves everything."""

    def __init__(self, checkout: Path) -> None:
        super().__init__("/nonexistent", checkout)
        self.runs = 0

    def _run(self, arguments, folder, timeout):
        self.runs += 1
        module = arguments[-1]
        term = (folder / module).read_text(encoding="utf-8").rstrip().rsplit("\n", 1)[-1].split("=", 1)[1]
        if "--allow-holes" in arguments:
            goal = f"{module}:4:9: goal ? in `it`, 1 of 1\n  a b : Nat\n  ⊢ a ≡ b\n"
            return 0, f"{goal}{module}: 1 declaration(s) admitted, 0 rejected, 1 with holes\n"
        if "first_of" in term:
            return 1, LOG.format("TacticRefused") + "x" * 5000
        if "right" in term or "step" in term:
            return 0, f"{module}: 1 declaration(s) admitted, 0 rejected, 0 with holes\n"
        kind = "Scope" if "by" in term.split() or "missing" in term else "TypeMismatch"
        return 1, LOG.format(kind) + "y" * 5000


class Scripted:
    """A backend whose answers come from `answer(prompt, sample)`. Fails after `limit` batches."""

    def __init__(self, answer, limit: int | None = None) -> None:
        self.answer, self.limit, self.calls = answer, limit, 0

    def generate_batch(self, prompts, *, n, max_tokens, temperature, top_p, stop):
        if self.limit is not None and self.calls >= self.limit:
            raise ConnectionError("the machine is gone")
        self.calls += 1
        if "</think>" in stop:  # the thoughts carry the number of the sample over to the answer
            return [[f"idea {sample}\n</think>" for sample in range(n)] for _ in prompts]
        return [[self.answer(prompt, int(re.findall(r"idea (\d+)", prompt)[-1])) + "<|im_end|>"] for prompt in prompts]


class Toy(unittest.TestCase):
    """A checkout with one invented library file, and an index that forbids `rev-twice`."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.checkout = self.root / "rattle"
        (self.checkout / "antt/lib/native").mkdir(parents=True)
        self.write(SOURCE)
        self.index = ForbiddenIndex(self.checkout, self.root / "sdk")
        self.index.add("proofbench", "rev-twice", "pub rev-twice : (xs : List Nat) → rev (rev xs) ≡ xs")
        self.checker = FakeChecker(self.checkout)
        sync = mock.patch.object(eval_engine.os, "fsync")
        sync.start()
        self.addCleanup(sync.stop)

    def write(self, text: str) -> None:
        (self.checkout / LIBRARY).parent.mkdir(parents=True, exist_ok=True)
        (self.checkout / LIBRARY).write_text(text, encoding="utf-8")

    def source(self) -> SourceFile:
        return SourceFile(LIBRARY, (self.checkout / LIBRARY).read_text(encoding="utf-8"), "lib/std", self.index, BENCH_PROJECT, 1000)

    def records(self, **changes) -> dict[str, dict]:
        source = self.source()
        frozen = mine_s3_pool.frozen_clauses(source, self.index)
        rows = [mine_s3_pool.pool_record(task, "nat", "hard", frozen, 1) for task in tasks_of(source, True, 1)]
        return {row["name"]: row | {"mode": "strict"} | changes for row in rows}

    def prepare(self, record: dict, room: int = 4000) -> PoolProblem:
        return PoolProblem.prepare(record, self.checkout, self.index, count_tokens=words, room=room)

    def problem(self, name: str = "shift-law") -> PoolProblem:
        return self.prepare(self.records()[name])


def accepted(term: str, **facts) -> Attempt:
    return Attempt(term, Status.ACCEPTED, **facts)


def refused(term: str, kind: str = "TypeMismatch", tail: str = "") -> Attempt:
    return Attempt(term, Status.REFUSED, LOG.format(kind) + tail)


class GateTest(Toy):
    def test_a_fair_problem_shows_no_proof(self):
        records = self.records()
        self.assertEqual(set(records), {"shift-law", "map-fuse", "div-bound", "tiny-law", "swap-law"})
        for name, record in records.items():
            self.assertNotIn("reference", record)
            prompt = self.prepare(record).messages[-1]["content"]
            own = SOURCE.split(f"\n{name} ")[1].split("= ", 1)[1].split("\n")[0]
            self.assertNotIn(own, prompt)
            self.assertNotIn("hidden-lemma", prompt)
        self.assertIn("rev-twice", self.prepare(records["swap-law"]).messages[-1]["content"])  # its statement may be seen

    def test_an_unmasked_frozen_proof_is_refused(self):
        with self.assertRaisesRegex(PoolError, "shows a frozen proof"):
            self.prepare(self.records()["swap-law"] | {"masked": []})

    def test_name_statement_ngrams_and_path(self):
        record = self.records()["swap-law"]
        self.assertIsNone(refusal(record, SOURCE, self.index))
        long = "law : (a b c d : Nat) → (a + b) * (c + d) ≡ (a * c + a * d) + (b * c + b * d)"
        near = long.replace("(b * c + b * d)", "(b * c + d * b)")
        cases = {
            "name": ("swap-law", "swap-law : Nat"),
            "alpha_signature": ("other", "other : (u v : Nat) → u * v + v ≡ v * suc u"),
        }
        for reason, statement in cases.items():
            index = ForbiddenIndex(self.checkout, self.root / "sdk")
            index.add("dev", *statement)
            self.assertEqual(refusal(record, SOURCE, index), reason)
        index = ForbiddenIndex(self.checkout, self.root / "sdk")
        index.add("rattlebench", "law", long)
        self.assertEqual(refusal(record | {"signature": near, "closed_signature": near}, SOURCE, index), "signature_ngrams")
        index.real_paths.add((self.checkout / LIBRARY).resolve())
        self.assertEqual(refusal(record, SOURCE, index), "blacklisted_realpath")
        self.assertEqual(refusal(record | {"repo": "rat-sdk"}, SOURCE, self.index), "rat_sdk_source")

    def test_files_that_rest_on_an_axiom(self):
        record = self.records()["swap-law"]
        imports = [f"from Prim.Axiom use {names}" for names in ("lem", "Lem, ac", "resize")]
        for line in (*imports, "axiom choice : Nat", "postulate p : Nat"):
            with self.subTest(line):
                self.assertEqual(refusal(record, SOURCE.replace("use List", line), self.index), "axiom")
        self.assertIsNone(refusal(record, SOURCE.replace("use List", "-- no axiom, no postulate"), self.index))

    def test_records_that_are_none(self):
        record = self.records()["swap-law"]
        for wrong in ({"schema": "x"}, {"mode": "chat"}, {"reference": "refl"}, {"mode": "interactive"}, {"goal": "⊢ x"}):
            with self.subTest(wrong), self.assertRaises(PoolError):
                self.prepare(record | wrong)
        with self.assertRaises(PromptTooLong):
            self.prepare(record, room=50)

    def test_a_problem_without_room_for_a_second_turn_is_kept(self):
        record = self.records()["swap-law"]
        whole = self.prepare(record)
        self.assertEqual(whole.short_messages, whole.messages)
        room = words(eval_engine.render_chat(whole.messages)) + 10
        tight = self.prepare(record, room=room)
        self.assertEqual((tight.messages, tight.short_messages), (whole.messages, None))
        attempts = [refused("sym p"), accepted(RIGHT)]
        self.assertEqual(len(select_ei_examples(tight, attempts)), 1)
        self.assertEqual(len(harvest_dpo_pairs(tight, attempts)), 1)
        [fix] = harvest_error_fix_pairs(tight, attempts)  # `keep_trainable` drops it if it is too long, and counts it
        self.assertEqual(fix["messages"][:2], tight.messages)

    def test_an_interactive_problem_brings_its_goal(self):
        record = self.records(mode="interactive")["swap-law"]
        goal = checker_goal(self.checker, record, self.checkout)
        self.assertIn("⊢ a ≡ b", goal)
        self.assertIn(goal, self.prepare(record | {"goal": goal}).messages[-1]["content"])

    @needs_sources
    def test_the_real_index_knows_every_frozen_task(self):
        index = self_train.frozen_index(*sources())
        for name in ("dev_150", "rattlebench_1000", "rat_sdk"):
            for row in load_frozen(name).rows[::40]:
                self.assertTrue(index.declaration_reasons(row["name"], row["signature"]), row["id"])
        for path in BLACKLISTED_PATHS:
            self.assertIn(index.path_reason(path), ("blacklisted_path", "blacklisted_realpath"))


class FailureTest(unittest.TestCase):
    def test_modes(self):
        cases = [
            ("first_of (add-comm a b)", "TacticRefused", "first_of"),
            ("by omega", "Scope", "lean_syntax"),
            ("fun x => f x", "Parse", "lean_syntax"),
            ("rw [h]", "Scope", "lean_syntax"),
            ("add-commm a b", "Scope", "unknown_name"),
            ("Nat.add_comm a b", "Scope", "unknown_name"),
            ("omega", "TacticRefused", "wrong_tactic"),
            ("grind", "NoProofFound", "wrong_tactic"),
            ("Nat.mul-one n", "TypeMismatch", "type_mismatch"),
            ("(refl", "Parse", "parse"),
            ("refl", "SomethingNew", "other"),
        ]
        for term, kind, mode in cases:
            with self.subTest(term):
                self.assertEqual(failure_mode(refused(term, kind)), mode)

    def test_the_most_telling_refusal(self):
        lean, typed, rare = refused("by simp", "Scope"), refused("sym p"), refused("p")
        self.assertIs(most_informative([lean, rare, typed, typed]), typed)
        self.assertIs(most_informative([lean]), lean)
        silent = Attempt("x", Status.REFUSED, " ")
        self.assertIsNone(most_informative([silent, Attempt("y", Status.TIMEOUT, "log"), accepted(RIGHT)]))


class SelectTest(Toy):
    def test_the_two_shortest_accepted_proofs(self):
        found = select_ei_examples(self.problem(), [
            accepted("right-step a b (long-way-round a b)"), accepted("right-step  a\n b"), accepted("right-step a b"),
            accepted("right-step a b c"), Attempt("ax", Status.WITH_AXIOMS), Attempt("?", Status.WITH_HOLES), refused("no"),
            accepted("first_of (add-comm a b)"), Attempt("t", Status.TIMEOUT), Attempt("z", Status.ALTERED_STATEMENT),
        ], round_index=2)
        self.assertEqual([" ".join(row["messages"][-1]["content"].split()) for row in found], ["right-step a b", "right-step a b c"])
        for row in found:
            self.assertEqual((row["split"], row["verified"], row["provenance"]), ("train", True, "s3_ei_round_2"))
            self.assertEqual(row["messages"][:-1], self.problem().messages)
        self.assertEqual(len({row["id"] for row in found}), 2)
        self.assertEqual(select_ei_examples(self.problem(), [refused("no"), accepted("first_of (p)")]), [])

    def test_thoughts_stay_only_if_whole_and_short(self):
        def message(**facts) -> dict:
            return select_ei_examples(self.problem(), [accepted(RIGHT, **facts)], max_think_chars=20)[0]["messages"][-1]

        self.assertEqual(message(thinking=" commute first ")["reasoning_content"], "commute first")
        for facts in (
            {}, {"thinking": "x" * 21}, {"thinking": "cut", "think_forced": True}, {"thinking": "a <|im_end|>"},
            {"thinking": "fix it", "repairs": "no"},
        ):
            with self.subTest(facts):
                self.assertNotIn("reasoning_content", message(**facts))
        both = select_ei_examples(self.problem(), [accepted(RIGHT, thinking="cut", think_forced=True), accepted(RIGHT, thinking="whole")])
        self.assertEqual([row["messages"][-1].get("reasoning_content") for row in both], ["whole"])

    def test_every_mask_holds_and_the_trainer_takes_them(self):
        tokenizer = load_tokenizer()
        attempts = [accepted(RIGHT, thinking="commute first"), accepted("right-step a b c"), refused("by simp", "Scope", "z" * 5000)]
        rows = select_ei_examples(self.problem(), attempts) + harvest_error_fix_pairs(self.problem(), attempts)
        for row in rows:
            example = tokenize_conversation(tokenizer, row["messages"], thinking_mode="auto")
            result = verify_conversation_mask(tokenizer, row["messages"], example.input_ids, example.labels, thinking_mode="auto")
            self.assertTrue(result.passed, result.errors)
            self.assertEqual((result.assistant_turns, result.verified_turns), (1, 1))
        path = self.root / "sft.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        data = train.prepare_examples(tokenizer, train.load_conversations(path), max_length=6144, thinking_mode="auto")
        self.assertEqual((len(data.examples), data.mask_verified_turns, data.dropped_overlong_ids), (3, 3, []))

    def test_only_what_may_be_trained_on_is_kept(self):
        tokenizer = load_tokenizer()
        [good] = select_ei_examples(self.problem(), [accepted(RIGHT)])

        def answer(text: str, **more) -> dict:
            return good | {"messages": [*good["messages"][:-1], {"role": "assistant", "content": text, **more}]}

        leak = f"```antt\npub rev-twice : (xs : List Nat) → rev (rev xs) ≡ xs\nrev-twice xs = {SECRET}\n```"
        rows = [good, answer(leak), answer(RIGHT, reasoning_content=leak), answer("dirty"), answer("a " * 7000), answer("<|im_start|>")]
        kept = keep_trainable(rows, self.index, tokenizer, lambda text: "dirty" in text)
        self.assertEqual(kept.records, [good])
        self.assertEqual(kept.dropped, {"leak": 2, "hygiene": 1, "overlong": 1, "mask": 1})
        self.assertEqual((kept.verified_turns, len(kept.tokens)), (1, 1))


class ErrorFixTest(Toy):
    def test_the_mistake_is_read_and_never_learnt(self):
        wrong = refused("first_of (comm-step a b)", "TacticRefused", "x" * 5000)
        [row] = harvest_error_fix_pairs(self.problem(), [wrong, accepted(RIGHT, thinking="unrelated")], round_index=3)
        roles = [(m["role"], m.get("supervise")) for m in row["messages"]]
        self.assertEqual(roles, [("system", None), ("user", None), ("assistant", False), ("user", None), ("assistant", True)])
        _, _, mistake, words_, fix = row["messages"]
        self.assertEqual((mistake["content"], fix["content"]), (wrong.term, RIGHT))
        self.assertNotIn("reasoning_content", fix)  # thoughts about the first prompt do not answer the second
        log = words_["content"].split("```\n")[1].rstrip("\n")
        self.assertEqual(log, wrong.output[:1600])
        self.assertEqual((row["mistake"], row["provenance"], row["verified"]), ("first_of", "s3_error_fix_round_3", True))

    def test_only_the_fix_has_labels(self):
        tokenizer = load_tokenizer()
        wrong = refused("by simp", "Scope", "x" * 3000)
        fix = accepted(RIGHT, thinking="no Lean here", repairs="by  simp")
        [row] = harvest_error_fix_pairs(self.problem(), [wrong, fix])
        self.assertEqual(row["messages"][-1]["reasoning_content"], "no Lean here")
        example = tokenize_conversation(tokenizer, row["messages"], thinking_mode="auto")
        result = verify_conversation_mask(tokenizer, row["messages"], example.input_ids, example.labels, thinking_mode="auto")
        self.assertEqual((result.passed, result.verified_turns), (True, 1))
        learnt = tokenizer.decode([label for label in example.labels if label != IGNORE_INDEX])
        self.assertIn(RIGHT, learnt)
        self.assertNotIn("by simp", learnt)

    def test_both_a_real_refusal_and_a_proof_are_needed(self):
        for attempts in (
            [refused("no")], [accepted(RIGHT)], [accepted(RIGHT), Attempt("no", Status.REFUSED, "")],
            [accepted(RIGHT), Attempt("no", Status.TIMEOUT, "log")], [accepted("first_of (p)"), refused("no")],
        ):
            with self.subTest(attempts):
                self.assertEqual(harvest_error_fix_pairs(self.problem(), attempts), [])

    def test_different_mistakes_come_before_more_of_the_same(self):
        attempts = [
            refused("sym p"), refused("sym (q r)"), refused("by simp", "Scope"), refused("first_of (p)", "TacticRefused"),
            refused("nothing", "Scope"), accepted(RIGHT),
        ]
        rows = harvest_error_fix_pairs(self.problem(), attempts, max_per_problem=4)
        self.assertEqual([row["mistake"] for row in rows], ["first_of", "lean_syntax", "unknown_name", "type_mismatch"])
        rows = harvest_error_fix_pairs(self.problem(), [*attempts, accepted("right-turn", repairs="sym p")])
        self.assertEqual([row["mistake"] for row in rows], ["type_mismatch", "first_of"])
        self.assertEqual([rows[0]["messages"][i]["content"] for i in (2, 4)], ["sym p", "right-turn"])

    def test_kinds_take_turns_when_there_are_too_many(self):
        rows = [{"mistake": kind, "n": n} for kind, count in (("a", 6), ("b", 1), ("c", 3)) for n in range(count)]
        self.assertEqual(Counter(row["mistake"] for row in balanced(rows, "mistake", 5)), {"a": 2, "b": 1, "c": 2})


class PreferenceTest(Toy):
    def test_the_shortest_proof_against_the_worst_habits(self):
        attempts = [
            refused("sym p"), refused("nothing", "Scope"), refused("by simp", "Scope"), refused("first_of (p q)", "TacticRefused"),
            accepted("right-step a b c"), accepted(RIGHT), Attempt("slow", Status.TIMEOUT), Attempt("", Status.INVALID_TERM),
        ]
        pairs = harvest_dpo_pairs(self.problem(), attempts)
        self.assertEqual([(pair["chosen_text"], pair["rejected_text"], pair["reason"]) for pair in pairs], [
            (RIGHT, "first_of (p q)", "first_of"), (RIGHT, "by simp", "lean_syntax"),
        ])
        self.assertEqual(pairs[0]["prompt_messages"], self.problem().messages)
        for side, pair in zip(pair_conversations(pairs[0]), ("chosen_text", "rejected_text")):
            self.assertEqual(side["messages"][-1], {"role": "assistant", "content": pairs[0][pair]})

    def test_no_pair_without_a_verdict_about_the_answer(self):
        machine = (Status.TIMEOUT, Status.CRASHED, Status.BAD_CALL, Status.RESOURCE_LIMIT, Status.NO_SUMMARY)
        faults = [Attempt("t", status, "log") for status in machine]
        self.assertEqual(harvest_dpo_pairs(self.problem(), [accepted(RIGHT), *faults]), [])
        self.assertEqual(harvest_dpo_pairs(self.problem(), [refused("no")]), [])
        [pair] = harvest_dpo_pairs(self.problem(), [accepted(RIGHT), Attempt("lem-proof", Status.WITH_AXIOMS)])
        self.assertEqual(pair["rejected_status"], Status.WITH_AXIOMS.value)


class StopTest(unittest.TestCase):
    def test_two_small_gains_in_a_row(self):
        for scores, stop in (
            ([40, 41, 42.9], True), ([40, 41, 43], False), ([40, 42, 43], False), ([40, 41], False), ([40], False), ([], False),
            ([30, 40, 41, 41.5], True), ([30, 31, 40, 41], False), ([40, 39, 38], True),
            ([41.3, 43.3, 45.3], False),  # exactly 2.0 twice, though floats give 1.9999…
            ([41.3, 43.3, 45.29], False), ([41.3, 43.29, 45.28], True),
        ):
            with self.subTest(scores):
                self.assertIs(should_stop_s3(scores), stop)

    def test_counts_as_the_evaluator_writes_them(self):
        def score(passed: int) -> dict:
            return {"passed": passed, "total": 150, "pct": round(100 * passed / 150, 1)}

        self.assertFalse(should_stop_s3([score(60), score(63), score(66)]))  # 3 of 150 are exactly 2 points
        self.assertTrue(should_stop_s3([score(60), score(62), score(64)]))
        self.assertTrue(keep_dpo(score(60), score(61)))
        self.assertFalse(keep_dpo(score(60), score(60)))

    def test_preferences_stay_only_if_strictly_better(self):
        self.assertTrue(keep_dpo(43.3, 43.4))
        self.assertFalse(keep_dpo(43.3, 43.3))
        self.assertFalse(keep_dpo(43.3, 40))


class MineTest(Toy):
    def mine(self, *extra: str) -> tuple[int, list[dict], dict]:
        out = self.root / f"out{len(list(self.root.glob('out*')))}"
        found = lambda root, index: iter([("lib/std", self.source(), True)])
        arguments = ["--rattle-dir", self.checkout, "--proofbench-dir", self.root, "--rat-sdk-dir", self.root, "--out-dir", out, *extra]
        with (
            mock.patch.object(mine_s3_pool, "candidate_sources", found), mock.patch.object(mine_s3_pool, "require_commit"),
            mock.patch.object(mine_s3_pool, "frozen_index", lambda *paths: self.index),
            mock.patch.object(mine_s3_pool, "AnttChecker", lambda *paths: self.checker),
            contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()),
        ):
            code = mine_s3_pool.main(list(map(str, arguments)))
        if code:
            return code, [], {}
        return code, read_jsonl(out / "s3_pool.jsonl"), json.loads((out / "s3_pool_manifest.json").read_text())

    def test_the_same_pool_each_time_and_no_leak(self):
        code, rows, manifest = self.mine()
        self.assertEqual((code, rows, manifest), self.mine())
        self.assertEqual({row["name"] for row in rows}, {"shift-law", "map-fuse", "div-bound", "swap-law"})
        topics = {row["name"]: row["topic"] for row in rows}
        self.assertEqual((topics["map-fuse"], topics["div-bound"]), ("list", "division"))
        self.assertEqual((manifest["dropped"], manifest["leakage_audit"]["violations"]), ({"too short": 1}, 0))
        self.assertTrue(audit_training_records(rows, self.index).passed)
        text = json.dumps(rows, ensure_ascii=False)
        self.assertNotIn("comm-step", text)
        for row in rows:
            self.prepare(row | {"mode": "strict"})

    def test_trained_statements_stay_out(self):
        train_file = self.root / "s1.jsonl"
        renamed = "other-name : (u v : Nat) → u * v + v ≡ v * suc u"
        train_file.write_text(json.dumps({"id": "x", "closed_signature": renamed}) + "\n{\"id\": \"replay\"}\n", encoding="utf-8")
        _, rows, manifest = self.mine("--exclude-train", str(train_file))
        self.assertNotIn("swap-law", {row["name"] for row in rows})
        self.assertEqual(manifest["dropped"]["in the training file"], 1)

    def test_checked_proofs_bring_their_goals(self):
        wrong = "trans (ap (λ x. x + c) (missing a b)) (missing b a c ∙ sym (missing a (b + c)))"
        self.write(re.sub(r"(?m)^(shift-law a b c = ).*", rf"\1{wrong}", SOURCE))
        _, rows, manifest = self.mine("--check", "--antt-bin", "unused")
        self.assertTrue(manifest["known_proofs_checked"])
        self.assertEqual({row["name"] for row in rows}, {"map-fuse", "div-bound", "swap-law"})
        self.assertEqual(manifest["dropped"]["known proof: refused"], 1)
        for row in rows:
            self.assertEqual("goal" in row, row["mode"] == "interactive")

    def test_refusals(self):
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(self.mine("--out-dir", str(REPO_ROOT / "pool"))[0], 2)
        self.index.path_reason = lambda path, repo="": "blacklisted_path"
        self.assertEqual(self.mine()[0], 1)


class RoundTest(Toy):
    """Stages 1 to 4 from end to end."""

    def setUp(self):
        super().setUp()
        self.tokenizer = load_tokenizer()
        rows = self.records()
        self.pool = [rows["shift-law"], rows["swap-law"], rows["div-bound"], rows["map-fuse"] | {"mode": "interactive"}]
        turns = lambda i: [{"role": "user", "content": f"say {i}"}, {"role": "assistant", "content": f"{i}"}]
        self.replay = [
            {"id": f"s1/{i}", "bucket": bucket, "messages": turns(i)}
            for i, bucket in enumerate(["pure_antt", "rattle_proof", "error_fix", "v1_replay"] * 5)
        ]
        self.options = run_s3_round.Options(n=4, repair_n=2, think_budget=64, answer_budget=64)

    @staticmethod
    def answer(prompt: str, sample: int) -> str:
        goal = re.findall(r"-- Goal: replace \S+\n(?:pub )?(\S+)", prompt)[0]
        if "refused this term" in prompt:
            return "right-turn" if goal == "swap-law" and sample else "still-bad"
        return {
            "shift-law": ["right-step a b", "first_of (p q)", "by simp", "right-step a b"],
            "swap-law": ["sym p", "sym p", "by simp", "missing p"],
            "div-bound": ["worse", "bad", "worse", "bad"],
            "map-fuse": ["right-step f", "right-step f g", "right-step f g xs", "sym p"],
        }[goal][sample]

    def run_round(self, name: str = "a", backend: Scripted | None = None, resume: bool = False, **changes) -> dict:
        return run_s3_round.run_round(
            self.pool, self.replay, self.index, self.checkout, self.tokenizer, backend or Scripted(self.answer), self.checker,
            run_s3_round.Options(**(vars(self.options) | changes)),
            self.root / name, resume=resume, workers=3, chunk_size=2, report=lambda line: None,
        )

    def files(self, name: str) -> dict[str, bytes]:
        return {path.name: path.read_bytes() for path in (self.root / name).iterdir() if "samples" not in path.name}

    def test_what_a_round_writes(self):
        report = self.run_round()
        scores = report["scores"]
        self.assertEqual((scores["solved"]["passed"], scores["solved"]["total"]), (3, 4))
        self.assertEqual(scores["solved_by_sampling"]["passed"], 2)
        self.assertEqual((scores["solved_by_repair"]["passed"], scores["solved_by_repair"]["total"]), (1, 2))
        sft, pairs, unsolved = (read_jsonl(self.root / "a" / f"round_1_{name}.jsonl") for name in ("sft", "dpo_pairs", "unsolved"))
        self.assertEqual([row["name"] for row in unsolved], ["div-bound"])
        kinds = Counter(row["bucket"] for row in sft)
        self.assertEqual((kinds["s3_ei"], kinds["s3_error_fix"]), (4, 1))  # 1 + 1 + 2 proofs, and 15 percent of the new rows
        self.assertEqual(report["sft"]["replay"], sum(kinds.values()) - 5)
        self.assertEqual(report["sft"]["mask_verified_turns"], report["sft"]["supervised_turns"])
        self.assertLessEqual(report["sft"]["tokens"]["max"], 6144)
        self.assertEqual({pair["reason"] for pair in pairs if pair["name"] == "shift-law"}, {"first_of", "lean_syntax"})
        self.assertTrue(audit_training_records(sft, self.index).passed)
        interactive = next(row for row in sft if row.get("name") == "map-fuse")
        self.assertIn("The checker's context and goal", interactive["messages"][1]["content"])
        self.assertEqual(len(train.load_conversations(self.root / "a/round_1_sft.jsonl")), len(sft))

    def test_a_broken_run_goes_on_where_it_stopped(self):
        self.run_round("whole")
        with self.assertRaises(ConnectionError):
            self.run_round("broken", Scripted(self.answer, limit=3))
        with self.assertRaises(FileExistsError):
            self.run_round("broken")
        with self.assertRaises(CheckpointMismatch):
            self.run_round("broken", resume=True, temperature=0.5)
        self.run_round("broken", resume=True)
        self.assertEqual(self.files("whole"), self.files("broken"))
        runs = self.checker.runs
        self.run_round("broken", Scripted(self.answer, limit=0), resume=True)  # nothing is left to sample or to check
        self.assertEqual((self.checker.runs, self.files("whole")), (runs, self.files("broken")))

    def test_each_different_answer_is_checked_once(self):
        self.run_round(repair_n=0)
        # One goal, and 3 + 3 + 2 + 4 different answers.
        self.assertEqual(self.checker.runs, 13)

    def test_only_the_repair_pass_leaves_out_what_has_no_room_for_it(self):
        with mock.patch.object(self_train, "REPAIR_RESERVE", 10**6):
            report = self.run_round("with")
            self.assertEqual((report["problems"], report["prompts_too_long"], report["without_repair"]), (4, 0, 2))
            self.assertEqual((report["scores"]["solved"]["passed"], report["scores"]["solved_by_repair"]["total"]), (2, 0))
            report = self.run_round("without", repair_n=0)
        self.assertEqual((report["problems"], report["prompts_too_long"], report["without_repair"]), (4, 0, 0))
        self.assertGreater(report["sft"]["error_fix_available"], 0)

    def test_a_round_without_thoughts(self):
        asked = []

        class Silent:
            def generate_batch(_, prompts, *, n, max_tokens, temperature, top_p, stop):
                asked.extend((prompt, n, max_tokens) for prompt in prompts)
                return [[self.answer(prompt, sample) + "<|im_end|>" for sample in range(n)] for prompt in prompts]

        report = self.run_round(backend=Silent(), thinking_mode="none")
        self.assertEqual(len(asked), 4 + 2)  # one request for each prompt, and none for thoughts
        for prompt, _, max_tokens in asked:
            self.assertTrue(prompt.endswith(eval_engine.EMPTY_THINK))
            self.assertEqual(max_tokens, self.options.answer_budget)
        self.assertEqual((report["run"]["thinking_mode"], report["scores"]["solved"]["passed"]), ("none", 3))
        self.assertEqual((report["scores"]["think_forced"]["passed"], report["sft"]["with_thoughts"]), (0, 0))
        with self.assertRaises(CheckpointMismatch):
            self.run_round(resume=True)

    def test_the_thinking_mode_decides_the_room(self):
        think, none = (run_s3_round.Options(thinking_mode=mode, think_budget=700) for mode in ("think", "none"))
        self.assertEqual(none.room - think.room, 700)
        self.assertEqual(run_s3_round.Options().thinking_mode, "think")
        with self.assertRaises(ValueError):
            run_s3_round.Options(thinking_mode="auto")

    def test_a_pool_that_leaks_stops_the_round(self):
        self.index.add("dev", "swap-law", "swap-law : Nat")
        with self.assertRaisesRegex(run_s3_round.RoundError, "may not be trained on"):
            self.run_round()

    def test_training_starts_from_the_sampled_adapter_in_another_process(self):
        paths = {name: str(self.root / name) for name in ("pool", "out", "adapter", "base", "s1", "tok", "antt")}
        arguments = [
            "--round", "2", "--pool", paths["pool"], "--s1-file", paths["s1"], "--out-dir", paths["out"],
            "--lora-adapter", paths["adapter"], "--rattle-dir", "r", "--proofbench-dir", "p", "--rat-sdk-dir", "s",
            "--antt-bin", paths["antt"], "--tokenizer-path", paths["tok"],
            "--train", "--merge-base", paths["base"], "--resume",
        ]
        done = types.SimpleNamespace(returncode=0)
        with mock.patch.object(run_s3_round.subprocess, "run", return_value=done) as run, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run_s3_round.main(arguments), 0)
        sampling, training, merging = [call.args[0][1:] for call in run.call_args_list]
        self.assertEqual(sampling[1:], [*arguments[: arguments.index("--train")], "--resume"])
        names = [Path(command[0]).name for command in (sampling, training, merging)]
        self.assertEqual(names, ["run_s3_round.py", "train.py", "merge_lora.py"])
        self.assertEqual(training[training.index("--resume-adapter") + 1], paths["adapter"])
        self.assertEqual(Path(training[training.index("--config") + 1]).name, "ei_s3.json")
        self.assertEqual(training[training.index("--backend") + 1], "hf")
        self.assertEqual(train.parse_args(training[1:]).backend, "hf")
        self.assertEqual(merging[merging.index("--merge-dtype") + 1], "float32")
        with mock.patch.object(run_s3_round.subprocess, "run", return_value=types.SimpleNamespace(returncode=1)) as run:
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(run_s3_round.main(arguments), 1)
        self.assertEqual(run.call_count, 1)

    def start(self, *extra: str) -> mock.Mock:
        """What the command hands to `run_round`, with everything heavy replaced."""
        binary, pool, model = self.root / "antt", self.root / "pool.jsonl", self.root / "deep/inside/merged"
        binary.write_text("")
        binary.chmod(0o755)
        pool.write_text("{}\n")
        model.mkdir(parents=True, exist_ok=True)
        arguments = ["--round", "1", "--pool", pool, "--replay-share", "0", "--out-dir", self.root / "out", "--rattle-dir", self.checkout]
        arguments += ["--proofbench-dir", "p", "--rat-sdk-dir", "s", "--antt-bin", binary, "--tokenizer-path", "t", *extra]
        result = dict.fromkeys(("problems", "sft", "dpo_pairs", "dropped", "files")) | {"scores": {"statuses": {}}}
        with (
            mock.patch.object(run_s3_round, "frozen_index"), mock.patch.object(run_s3_round, "load_tokenizer"),
            mock.patch.object(run_s3_round, "run_round", return_value=result) as run, contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(run_s3_round.main(list(map(str, arguments))), 0)
        return run.call_args

    def test_the_command_line_decides_the_round(self):
        call = self.start()
        options = next(value for value in call.args if isinstance(value, run_s3_round.Options))
        self.assertEqual(options, run_s3_round.Options(repair_n=0))  # every number in its own place
        self.assertEqual((options.thinking_mode, call.kwargs["workers"]), ("think", 4))
        self.assertEqual(call.kwargs["provenance"]["model"], run_s3_round.BASE_MODEL_ID)
        call = self.start("--thinking-mode", "none", "--workers", "7")
        options = next(value for value in call.args if isinstance(value, run_s3_round.Options))
        self.assertEqual((options.thinking_mode, call.kwargs["workers"]), ("none", 7))

    def test_a_local_model_is_named_without_its_folder(self):
        call = self.start("--model", str(self.root / "deep/inside/merged"))
        self.assertEqual(call.kwargs["provenance"]["model"], "merged")
        self.assertNotIn(str(self.root), json.dumps(call.kwargs["provenance"]))
        backend = next(value for value in call.args if isinstance(value, run_s3_round.VllmBackend))
        self.assertEqual(backend.model_id, str(self.root / "deep/inside/merged"))  # vLLM still needs the place

    def test_a_summary_without_a_scored_task_is_no_score(self):
        path = self.root / "empty.json"
        path.write_text(json.dumps({"run": {"benchmark": "dev_150"}, "scores": {"final": eval_engine.rate([])}}))
        with self.assertRaisesRegex(ValueError, "no scored task"):
            run_s3_round.dev_scores([path])
        arguments = ["--round", "3", "--pool", "x", "--out-dir", "x", "--rattle-dir", "r", "--proofbench-dir", "p", "--rat-sdk-dir", "s"]
        arguments += ["--antt-bin", "a", "--tokenizer-path", "t", "--dev-summaries", *[str(path)] * 3]
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(run_s3_round.main(arguments), 2)

    def test_the_rule_ends_s3_before_anything_is_sampled(self):
        summaries = []
        for i, passed in enumerate((60, 61, 62)):
            summaries.append(self.root / f"{i}.json")
            summaries[-1].write_text(json.dumps({"run": {"benchmark": "dev_150"}, "scores": {"final": {"passed": passed, "total": 90}}}))
        arguments = ["--round", "3", "--pool", "x", "--out-dir", "x", "--rattle-dir", "r", "--proofbench-dir", "p", "--rat-sdk-dir", "s"]
        arguments += ["--antt-bin", "a", "--tokenizer-path", "t", "--dev-summaries", *map(str, summaries)]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run_s3_round.main(arguments), run_s3_round.RULE_SAYS_STOP)

    def test_replay_keeps_the_shares_of_s1(self):
        chosen = replay_anchor([row | {"id": f"{row['id']}/{i}"} for i in range(20) for row in self.replay], 100)
        self.assertEqual(Counter(row["bucket"] for row in chosen), {"pure_antt": 40, "rattle_proof": 40, "error_fix": 15, "v1_replay": 5})


def side(prompt: list[int], answer: list[int]) -> TokenizedConversation:
    return TokenizedConversation([*prompt, *answer], [IGNORE_INDEX] * len(prompt) + answer, [(len(prompt), len(prompt) + len(answer))])


def tiny_pairs() -> list[train_dpo.Pair]:
    prompts = [[3 + (7 * i * i + seed) % 120 for i in range(length)] for seed, length in enumerate((30, 9, 14, 21))]
    return [
        train_dpo.Pair(str(i), side(prompt, [40 + i, 41, 1]), side(prompt, [80 + i, 81, 82, 83, 1])) for i, prompt in enumerate(prompts)
    ]


@needs_torch
class LossTest(unittest.TestCase):
    def test_dpo_by_hand(self):
        import torch

        chosen, rejected = torch.tensor([-4.0, -9.0], requires_grad=True), torch.tensor([-6.0, -3.0], requires_grad=True)
        loss = train_dpo.dpo_loss(chosen, rejected, torch.tensor([-5.0, -8.0]), torch.tensor([-5.5, -4.0]), beta=0.5)
        margins = [(-4 + 6) - (-5 + 5.5), (-9 + 3) - (-8 + 4)]
        torch.testing.assert_close(loss, torch.tensor([math.log(1 + math.exp(-0.5 * margin)) for margin in margins]))
        loss.sum().backward()
        self.assertTrue((chosen.grad < 0).all() and (rejected.grad > 0).all())
        torch.testing.assert_close(chosen.grad, torch.tensor([-0.5 / (1 + math.exp(0.5 * margin)) for margin in margins]))

    def test_dpo_starts_at_log_two(self):
        import torch

        same = torch.tensor([-3.0])
        self.assertAlmostEqual(float(train_dpo.dpo_loss(same, same - 7, same, same - 7, 0.1)), math.log(2), places=6)

    def test_orpo_by_hand(self):
        import torch

        chosen, rejected = torch.tensor([-0.3], dtype=torch.float64), torch.tensor([-1.7], dtype=torch.float64)
        odds = lambda logp: math.exp(logp) / (1 - math.exp(logp))
        ratio = odds(-0.3) / odds(-1.7)
        self.assertAlmostEqual(float(train_dpo.orpo_loss(chosen, rejected, 0.25)), 0.3 - 0.25 * math.log(ratio / (1 + ratio)), places=10)
        extreme = torch.tensor([0.0, -1e-9, -80.0], requires_grad=True)
        train_dpo.orpo_loss(extreme, extreme.flip(0), 0.1).sum().backward()
        self.assertTrue(torch.isfinite(extreme.grad).all())


class Switchable:
    """The part of PEFT's interface that the trainer uses, over a plain model: "off" puts the first weights back."""

    def __init__(self, model) -> None:
        self.model = model
        self.trained = {name: p for name, p in model.named_parameters() if name.endswith("mlp.down_proj.weight")}
        for name, parameter in model.named_parameters():
            parameter.requires_grad = name in self.trained
        self.first = {name: p.detach().clone() for name, p in self.trained.items()}
        self.switched_off = 0

    def __getattr__(self, name):
        return getattr(self.model, name)

    def get_base_model(self):
        return self.model

    @contextlib.contextmanager
    def disable_adapter(self):
        self.switched_off += 1
        now = {name: p.data for name, p in self.trained.items()}
        for name, p in self.trained.items():
            p.data = self.first[name]
        try:
            yield
        finally:
            for name, p in self.trained.items():
                p.data = now[name]
                p.requires_grad_(False)  # the trainer must not count on the library to undo this


@needs_torch
@unittest.skipUnless(HAVE_TRANSFORMERS, "transformers is not installed")
class DpoTrainerTest(unittest.TestCase):
    def setUp(self):
        from test_train import tiny_model

        self.model = Switchable(tiny_model())
        self.pairs = tiny_pairs()
        self.cfg = train.load_config(train_dpo.CONFIG) | {
            "max_length": 40, "max_tokens_per_batch": 160, "oom_fallback_lengths": [30, 20], "lr": 3e-3, "epochs": 6,
            "max_batch_size": 4, "gradient_accumulation_steps": 1,
        }

    def train(self, **options) -> train_dpo.DpoState:
        return train_dpo.train_pairs(self.model, self.pairs, self.cfg, device="cpu", pad_token_id=0, report=lambda line: None, **options)

    def logps(self, sides, **options):
        return train_dpo.answer_logps(self.model, sides, pad_token_id=0, device="cpu", **options)

    def test_log_probabilities_of_the_answer_alone(self):
        import torch

        self.model.eval()
        sides = [pair.rejected for pair in self.pairs]
        with torch.no_grad():
            found = self.logps(sides)
            expected = []
            for one in sides:
                full = self.model.model(input_ids=torch.tensor([one.input_ids])).logits[0].log_softmax(-1)
                start, end = one.assistant_spans[0]
                expected.append(sum(full[i - 1, one.input_ids[i]] for i in range(start, end)))
            torch.testing.assert_close(found, torch.stack(expected), rtol=1e-4, atol=1e-4)
            with mock.patch.object(torch.nn.functional, "cross_entropy", wraps=torch.nn.functional.cross_entropy) as entropy:
                torch.testing.assert_close(self.logps(sides, chunk_size=3), found)
        self.assertEqual([len(call.args[1]) for call in entropy.call_args_list], [3, 3, 3, 3, 3, 3, 2])  # 20 answer tokens

    def test_one_side_after_the_other_gives_the_same_gradient(self):
        import torch

        def gradient(max_tokens: int) -> list:
            sides = [self.pairs[0].chosen, self.pairs[0].rejected]
            parts = train_dpo.forward_passes(sides, train.BatchLimits(40, max_tokens, 4))
            self.assertEqual(len(parts), 1 if max_tokens > 60 else 2)
            chosen, rejected = torch.cat([self.logps(part) for part in parts])
            train_dpo.dpo_loss(chosen, rejected, torch.tensor(-20.0), torch.tensor(-25.0), 0.1).backward()
            found = [p.grad.clone() for p in self.model.trained.values()]
            self.model.model.zero_grad(set_to_none=True)
            return found

        for together, apart in zip(gradient(1000), gradient(40)):
            self.assertGreater(float(together.abs().max()), 0)
            torch.testing.assert_close(together, apart, rtol=1e-3, atol=1e-6)

    def test_dpo_learns_from_the_reference_without_the_adapter(self):
        import torch

        with torch.no_grad():
            wanted = {pair.id: self.logps([pair.chosen, pair.rejected]).tolist() for pair in self.pairs}
            for p in self.model.trained.values():  # as after `--resume-adapter`: the policy is no longer the base model
                p.data = p.data + 0.05 * torch.randn_like(p)
        state = self.train(reference="base")
        self.assertEqual(self.model.switched_off, 1)
        for name, values in wanted.items():
            torch.testing.assert_close(torch.tensor(state.reference[name]), torch.tensor(values), rtol=1e-3, atol=1e-3)
        self.assertGreater(state.history[-1]["margin"], state.history[0]["margin"])
        self.assertLess(state.history[-1]["loss"], state.history[0]["loss"])
        self.assertTrue(self.model.training)

    def test_the_reference_is_the_starting_policy(self):
        import torch

        with torch.no_grad():
            for p in self.model.trained.values():
                p.data = p.data + 0.05 * torch.randn_like(p)
            wanted = {pair.id: self.logps([pair.chosen, pair.rejected]).tolist() for pair in self.pairs}
        state = self.train(max_steps=1)
        self.assertEqual((self.model.switched_off, state.reference.keys()), (0, wanted.keys()))
        for name, values in wanted.items():
            torch.testing.assert_close(torch.tensor(state.reference[name]), torch.tensor(values), rtol=1e-3, atol=1e-3)
        self.assertAlmostEqual(state.history[0]["margin"], 0, places=3)
        self.assertAlmostEqual(state.history[0]["loss"], math.log(2), places=3)

    def test_orpo_takes_no_reference(self):
        state = self.train(objective="orpo")
        self.assertEqual((self.model.switched_off, state.reference), (0, {}))
        self.assertLess(state.history[-1]["loss"], state.history[0]["loss"])

    def test_the_reference_is_taken_in_eval_mode(self):
        import torch

        for reference in train_dpo.REFERENCES:
            with self.subTest(reference):
                modes = []

                def watched(model, sides, **options):
                    modes.append((torch.is_grad_enabled(), model.training))
                    return original(model, sides, **options)

                original = train_dpo.answer_logps
                with mock.patch.object(train_dpo, "answer_logps", watched):
                    self.train(reference=reference, max_steps=2)
                self.assertEqual(set(modes), {(True, True), (False, False)})
                self.assertEqual(modes[-1], (True, True))
                self.assertTrue(self.model.training)

    def out_of_memory(self, fails):
        """`answer_logps` that runs out of memory where `fails(sides)` says so."""
        import torch

        original = train_dpo.answer_logps

        def run(model, sides, **options):
            if fails(sides):
                raise torch.OutOfMemoryError("simulated")
            return original(model, sides, **options)

        return mock.patch.object(train_dpo, "answer_logps", run)

    def test_batches_shrink_before_a_pair_is_dropped(self):
        with self.out_of_memory(lambda sides: len(sides) > 1):
            state = self.train(max_steps=2)
        self.assertEqual(state.limits, train.BatchLimits(40, 40, 1))
        self.assertEqual([(limits["max_length"], limits["max_batch_size"]) for limits in state.oom_fallbacks], [(40, 4), (40, 2)])
        self.assertEqual((state.dropped_by_oom_fallback, len(state.reference), state.step), (0, 4, 2))
        self.assertEqual(state.gradient_accumulation_steps, 2)  # two pairs for each update, as before

    def test_long_pairs_go_last(self):
        with self.out_of_memory(lambda sides: max(len(one.input_ids) for one in sides) > 30):
            state = self.train(max_steps=2)
        tried = [(limits["max_length"], limits["max_batch_size"]) for limits in state.oom_fallbacks]
        self.assertEqual((tried, state.limits.max_length), ([(40, 4), (40, 2), (40, 1)], 30))
        self.assertEqual((state.dropped_by_oom_fallback, len(state.reference), state.step), (1, 3, 2))
        with self.out_of_memory(lambda sides: True), self.assertRaisesRegex(train.TrainError, "out of memory at every setting"):
            self.train()

    def test_the_real_limits_shrink_in_order(self):
        cfg = train.load_config(train_dpo.CONFIG)
        lengths = [limits.max_length for limits in train_dpo.memory_ladder(cfg)]
        self.assertEqual(lengths[-3:], [6144, 4096, 3072])
        sizes = [limits.max_batch_size for limits in train_dpo.memory_ladder(cfg) if limits.max_length == 6144]
        self.assertEqual((sizes, sizes[-1]), (sorted(sizes, reverse=True), 1))

    def test_out_of_memory_anywhere_before_the_first_update(self):
        import torch

        before = {name: p.detach().clone() for name, p in self.model.trained.items()}
        failed = []

        def once_without_gradients(sides) -> bool:  # while the reference is taken
            if not torch.is_grad_enabled() and not failed:
                failed.append(True)
                return True
            return False

        with self.out_of_memory(once_without_gradients):
            state = self.train(reference="base", max_steps=2)
        self.assertEqual((len(state.oom_fallbacks), state.step, len(state.history)), (1, 2, 2))
        self.assertTrue(self.model.training)
        self.assertTrue(any(not torch.equal(p, before[name]) for name, p in self.model.trained.items()))

        clip = torch.nn.utils.clip_grad_norm_
        with mock.patch.object(torch.nn.utils, "clip_grad_norm_", side_effect=[torch.OutOfMemoryError("simulated"), None, None]):
            state = self.train(max_steps=2)  # at the end of the first window
        self.assertIs(torch.nn.utils.clip_grad_norm_, clip)
        self.assertEqual((len(state.oom_fallbacks), state.step, len(state.history)), (1, 2, 2))

    def test_no_restart_after_the_first_update(self):
        import torch

        lines = []
        with mock.patch.object(torch.nn.utils, "clip_grad_norm_", side_effect=[None, torch.OutOfMemoryError("simulated")]) as clip:
            with self.assertRaisesRegex(train.TrainError, "after update 1 had started.* not restarted"):
                train_dpo.train_pairs(self.model, self.pairs, self.cfg, device="cpu", pad_token_id=0, report=lines.append)
        self.assertEqual((clip.call_count, len(lines)), (2, 1))
        with mock.patch.object(torch.optim.AdamW, "step", side_effect=torch.OutOfMemoryError("simulated")):
            with self.assertRaisesRegex(train.TrainError, "after update 1 had started"):  # some weights may have moved
                self.train()

    def test_memory_is_saved_with_a_loaded_adapter_on_every_backend(self):
        import torch
        from torch.utils.checkpoint import checkpoint

        for backend in ("hf", "unsloth"):
            with self.subTest(backend):
                from test_train import tiny_model

                loaded = tiny_model()
                loaded.model.visual.to = mock.Mock()
                # The installed transformers also lets the inputs carry gradients here. Not every version does.
                loaded.gradient_checkpointing_enable = lambda gradient_checkpointing_kwargs: loaded._set_gradient_checkpointing(
                    True, functools.partial(checkpoint, **gradient_checkpointing_kwargs)
                )
                peft = types.SimpleNamespace(get_peft_model=None, PeftModel=mock.Mock())
                peft.PeftModel.from_pretrained = lambda model, path, is_trainable: Switchable(model)
                original, fine = train_dpo.train_pairs, mock.Mock()
                on_the_cpu = lambda *args, **options: original(*args, **(options | {"device": "cpu", "amp_dtype": None}))
                arguments = ["--pairs-file", "x", "--out-dir", "x", "--resume-adapter", "adapter", "--backend", backend, "--max-steps", "1"]
                with (
                    mock.patch.dict(sys.modules, {"peft": peft, "unsloth": types.ModuleType("unsloth")}),
                    mock.patch.object(train, "verify_adapter_safetensors", fine), mock.patch.object(train, "verify_adapter_keys", fine),
                    mock.patch.object(train_dpo, "load_base_model", return_value=loaded),
                    mock.patch.object(train_dpo, "load_tokenizer", return_value=types.SimpleNamespace(pad_token_id=0)),
                    mock.patch.object(train_dpo, "prepare_pairs", return_value=train_dpo.PreparedPairs(self.pairs)),
                    mock.patch.object(train_dpo, "train_pairs", on_the_cpu), mock.patch.object(train_dpo, "save_adapter", return_value={}),
                    mock.patch.multiple(
                        torch.cuda, is_available=lambda: True, get_device_capability=lambda device: (8, 9), empty_cache=lambda: None,
                        get_device_name=lambda device: "none", max_memory_allocated=lambda: 0,
                    ),
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()),
                ):
                    report = train_dpo.run_training(self.cfg, train_dpo.parse_args(arguments), [])
                loaded.model.visual.to.assert_called_with("cpu")
                layers = [module for module in loaded.modules() if hasattr(module, "gradient_checkpointing")]
                self.assertTrue(layers and all(module.gradient_checkpointing for module in layers))
                self.assertTrue(loaded.get_input_embeddings()(torch.tensor([[5]])).requires_grad)
                self.assertEqual((report["visual_offloaded_to_cpu"], report["gradient_checkpointing"]), (True, True))
                self.assertEqual((report["backend"], report["optimizer_steps"], report["max_batch_size_used"]), (backend, 1, 4))
                json.dumps(report)

    def test_the_vision_tower_is_never_asked(self):
        import torch

        with mock.patch.object(torch.cuda, "empty_cache"):
            self.assertTrue(train_dpo.offload_visual(self.model, "hf"))
        self.model.model.model.visual.forward = mock.Mock(side_effect=AssertionError("the vision tower ran"))
        self.assertEqual(self.train(max_steps=1).step, 1)


class SmokeTest(Toy):
    def setUp(self):
        super().setUp()
        tokenizer_path()  # skips without transformers
        attempts = [accepted(RIGHT), refused("first_of (p q)", "TacticRefused"), refused("by simp", "Scope")]
        self.pairs = [pair for name in ("shift-law", "swap-law") for pair in harvest_dpo_pairs(self.problem(name), attempts)]

    def smoke(self, rows: list[dict], *extra: str) -> tuple[int, dict, str]:
        path, out, err = self.root / "pairs.jsonl", self.root / "dpo", io.StringIO()
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        arguments = ["--smoke-local", "--pairs-file", str(path), "--out-dir", str(out), "--tokenizer-path", str(tokenizer_path()), *extra]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            code = train_dpo.main(arguments)
        return code, json.loads((out / "dpo-report.json").read_text()) if code == 0 else {}, err.getvalue()

    def test_the_data_path_without_weights(self):
        long = self.pairs[0] | {"id": "long", "chosen_text": "right " * 7000}
        code, report, _ = self.smoke([*self.pairs, long])
        self.assertEqual((code, report["objective"], report["reference"], report["mode"]), (0, "dpo", "start", "local_smoke_no_weights"))
        data = report["data"]
        self.assertEqual((data["pairs_kept"], data["dropped_overlong_ids"], data["answers_mask_verified"]), (4, ["long"], 8))
        self.assertEqual(data["reasons"], {"first_of": 2, "lean_syntax": 2})
        self.assertLessEqual(report["largest_forward_pass_tokens"], report["config"]["max_tokens_per_batch"])
        self.assertEqual((report["config"]["r"], report["config"]["alpha"], len(report["config"]["target_modules"])), (32, 64, 12))
        self.assertEqual(self.smoke(self.pairs, "--objective", "orpo")[1]["reference"], None)
        self.assertEqual(self.smoke(self.pairs, "--reference", "base")[1]["reference"], "base")

    def test_defaults(self):
        args = train_dpo.parse_args(["--pairs-file", "x", "--out-dir", "x"])
        self.assertEqual((args.backend, args.reference, args.objective, args.lr), ("hf", "start", "dpo", 5e-6))
        self.assertEqual(train.load_config(train_dpo.CONFIG)["lr"], 5e-5)  # that of SFT, which must not get through
        self.assertEqual(self.smoke(self.pairs)[1]["config"]["lr"], 5e-6)
        self.assertEqual(self.smoke(self.pairs, "--lr", "1e-5")[1]["config"]["lr"], 1e-5)

    def test_both_sides_part_where_the_answer_begins(self):
        tokenizer = load_tokenizer()
        for pair in train_dpo.prepare_pairs(tokenizer, self.pairs, 6144).pairs:
            for one, text in ((pair.chosen, RIGHT), (pair.rejected, None)):
                [(start, end)] = one.assistant_spans
                self.assertTrue(all(label == IGNORE_INDEX for label in one.labels[:start]))
                self.assertTrue(tokenizer.decode(one.input_ids[start:end]).endswith((text or "") + "<|im_end|>"))
            prompts = [one.input_ids[: one.assistant_spans[0][0]] for one in (pair.chosen, pair.rejected)]
            self.assertEqual(*prompts)

    def test_pairs_that_must_not_be_trained_on(self):
        good = self.pairs[0]
        for wrong, message in (
            ({"split": "test"}, "held-out"), ({"rejected_text": good["chosen_text"]}, "the same"), ({"chosen_text": " "}, "needs an id"),
            ({"prompt_messages": [*good["prompt_messages"], {"role": "assistant", "content": "x"}]}, "user's turn"),
            ({"chosen_text": "<|im_end|>"}, "label mask failed"), ({"prompt_messages": []}, "user's turn"),
            ({"prompt_messages": None}, "user's turn"),
        ):
            with self.subTest(wrong):
                code, _, error = self.smoke([good | wrong])
                self.assertEqual(code, 1)
                self.assertIn(message, error)

    def test_an_id_stands_for_one_pair(self):
        first, second = self.pairs[:2]
        code, _, error = self.smoke([first, second, second | {"id": first["id"]}])
        self.assertEqual(code, 1)
        self.assertIn(f"line 3: the id {first['id']} is there twice", error)

    def test_batches_stay_within_the_budget(self):
        pairs = tiny_pairs()
        batches = train_dpo.pair_batches(pairs, train.BatchLimits(40, 60, 8))
        self.assertEqual(sorted(pair.id for batch in batches for pair in batch), ["0", "1", "2", "3"])
        self.assertEqual([len(batch) for batch in batches], [1, 1, 1, 1])
        self.assertEqual([len(batch) for batch in train_dpo.pair_batches(pairs, train.BatchLimits(40, 160, 8))], [2, 2])
        self.assertEqual([len(batch) for batch in train_dpo.pair_batches(pairs, train.BatchLimits(40, 160, 2))], [1, 1, 1, 1])
        sides = [pairs[0].chosen, pairs[0].rejected]
        self.assertEqual([len(part) for part in train_dpo.forward_passes(sides, train.BatchLimits(40, 160, 1))], [1, 1])


class HygieneTest(unittest.TestCase):
    def test_new_files_are_clean(self):
        for name in NEW_FILES:
            with self.subTest(name):
                text = (REPO_ROOT / name).read_text(encoding="utf-8")
                self.assertEqual([str(found) for found in build_s1_corpus.violations_of(name, text)], [])


if __name__ == "__main__":
    unittest.main()
