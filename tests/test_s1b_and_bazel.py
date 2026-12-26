"""The tool tasks of the first version, the Bazel grader for rat-sdk, and the demo file.

Neither the frozen split nor Bazel is needed: the tasks here are made up in the form of the frozen ones, and Bazel is a small script.
With SVMINI_V1_TEST_SPLIT, SVMINI_RAT_SDK_DIR, or SVMINI_ANTT_BIN and SVMINI_RATTLE_DIR the real things are tested as well.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))  # for `python3 -m unittest tests/test_s1b_and_bazel.py`

from support import REPO_ROOT

import build_release_card
import eval_s1b_tools as tools
import grade_rat_sdk_bazel as grader
import hygiene_check
import make_charts
from make_charts import Rate, Refused
import test_release_assets as assets

from svmini.antt_checker import AnttChecker, Status
from svmini.benchmarks import reference_term
from svmini.corpus import LEGACY_NAME, sanitize_legacy
from svmini.eval_engine import ACCEPTED, NEEDS_BUILD, PREDICTION_SCHEMA, FrozenBenchmark, candidate_of, load_frozen, outcome, read_jsonl
from svmini.extractor import parse
from svmini.proofbench import sha256

BINARY, RATTLE = os.environ.get("SVMINI_ANTT_BIN", ""), os.environ.get("SVMINI_RATTLE_DIR", "")
SPLIT, RAT_SDK = os.environ.get("SVMINI_V1_TEST_SPLIT", ""), os.environ.get("SVMINI_RAT_SDK_DIR", "")
OWN_FILES = ("scripts/eval_s1b_tools.py", "scripts/grade_rat_sdk_bazel.py", "examples/curve_div_demo.antt", "tests/test_s1b_and_bazel.py")
OLD = LEGACY_NAME.lower()


def run_main(module, arguments: list) -> tuple[int, str]:
    """The exit code, and what was printed."""
    output = io.StringIO()
    with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
        code = module.main([str(item) for item in arguments])
    return code, output.getvalue()


class Workspace(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name).resolve()


# ---- the tool tasks: five kinds, as in the frozen split

FACTS = {
    "issuer": "Test Issuer", "segment": "Widgets", "field": "Net Sales", "period_start": "2026-07-01", "period_end": "2026-09-30",
    "currency": "USD", "unit": "USD_millions",
}
CUTOFF, LATER, PUBLISHED = "2026-12-17T21:00:00Z", "2026-12-17T21:30:00Z", "2026-12-17T21:10:00Z"
DIGEST = "ab" * 32


def market(name: str) -> dict:
    return FACTS | {
        "schema_version": f"{OLD}.market.v1", "market_id": name, "cik": "9", "decimals": 0, "period_months": 3, "k": "1000", "max_leverage": 5,
        "fee_bps": 40, "liquidation_penalty_bps": 1000, "close_only_at": "2026-12-17T20:00:00Z", "cutoff": CUTOFF, "rules_hash": sha256(name),
        "sign_policy": "positive_reported", "resolution_record_ref": "hidden", "source_spec": {
            "expected_form": "8-K", "expected_table_title": "SALES", "expected_xbrl_axis": None, "expected_xbrl_concept": None,
            "row_locator_pattern": "^T:[0-9]+$",
        },
    }


def filing(name: str, value: str) -> dict:
    row = {key: FACTS[key] for key in ("segment", "field", "period_start", "period_end", "currency", "unit")} | {
        "period_months": 3, "decimals": 0, "is_forecast": False, "is_subtotal": False, "sign_convention": "positive_reported",
        "xbrl_axis": None, "xbrl_concept": None, "line_label": "Widgets - Net Sales", "integer_value": value, "row_locator": "T:1",
    }
    rows = [row, row | {"is_forecast": True, "integer_value": "9999", "row_locator": "T:2"}]
    return {
        "market_id": name, "issuer": FACTS["issuer"], "cik": "9", "form_type": "8-K", "is_amendment": False, "revision_number": 0,
        "accession": "9-26-1", "published_at": PUBLISHED, "raw_document_sha256": DIGEST,
        "tables": [{"title": "SALES", "currency": "USD", "unit": "USD_millions", "decimals": 0, "rows": rows}],
    }


def resolution(name: str, value: str) -> dict:
    return FACTS | {"actor": "oracle_adapter", "market_id": name, "final_value": value, "accession": "9-26-1", "published_at": PUBLISHED,
                    "document_sha256": DIGEST, "row_locator": "T:1"}


def make_task(number: int) -> dict:
    """Task 1 to 40, still with the name of the first version in it."""
    name, second, extracts = f"m-{number:03d}", f"n-{number:03d}", {}

    def opened(mark: str, quantity: str, leverage: int) -> list[dict]:
        order = {"actor": "alice", "market_id": name, "side": "long", "quantity": quantity, "leverage": leverage, "limit_price": str(int(mark) + 20)}
        return [
            {"action": "create_market", "market_id": name},
            {"action": "activate_market", "params": {"actor": "simulator", "market_id": name, "initial_mark": mark}},
            {"action": "request_quote", "params": order | {"intent": "open"}},
            {"action": "open_position", "params": order | {"quote_id": "q-0001"}},
        ]

    wait = {"action": "advance_clock", "params": {"actor": "simulator", "new_ts": LATER}}
    allowed = ["read_state", "request_verification"]
    kind = number % 5
    if kind == 1:
        goal = {"claimer": "alice", "insurance_contribution": "50000", "lot_id": "1", "resolver": "resolver"}
        setup = [*opened("1052", "1", 5), {"action": "fund_insurance", "params": {"actor": "simulator", "amount": "150000"}}, wait,
                 {"action": "propose_resolution", "params": resolution(name, "1952")}]
        expected = {"expected_actions": ["finalize_settlement", "claim_payout", "close_market"], "expected_min_tool_calls": 2,
                    "expected_insurance_spent": "50000", "expected_market_status": "Closed", "expected_settlement_pool_after": "0"}
    elif kind == 2:
        goal = {"actor": "bob", "isolated_market_id": name, "side": "short", "quantity": "2", "leverage": 4, "limit_price": "1513"}
        setup = [*opened("1233", "1", 4), {"action": "create_market", "market_id": second},
                 {"action": "activate_market", "params": {"actor": "simulator", "market_id": second, "initial_mark": "1533"}}]
        expected = {"expected_actions": ["request_quote", "open_position"], "expected_min_tool_calls": 4, "expected_market_status": "Open",
                    "expected_isolated_market_id": name, "expected_open_lots": 2,
                    "expected_opened_lot": {"actor": "bob", "leverage": 4, "quantity": "2", "side": "short"}}
        allowed = ["read_state", "get_quote", "calculate_limit", "request_verification"]
    elif kind == 3:
        extracts = {f"extracts/{name}.extract.json": filing(name, "1539")}
        goal = {"actor": "oracle_adapter", "resolver": "resolver", "extract_ref": next(iter(extracts)), "query": "Widgets"}
        setup = [*opened("1359", "1", 3), wait]
        expected = {"expected_actions": ["propose_resolution", "finalize_settlement"], "expected_min_tool_calls": 3,
                    "expected_final_value": "1539", "expected_market_status": "Final", "expected_row_locator": "T:1"}
        allowed = ["read_state", "search_document_row", "request_verification"]
    elif kind == 4:
        goal = {"actor": "alice", "side": "long", "quantity": "2", "leverage": 4, "limit_price": "1460", "withdrawal_amount": "5000000"}
        setup = opened("1480", "2", 4)
        expected = {"expected_actions": ["request_quote", "close_position", "withdraw"], "expected_min_tool_calls": 3,
                    "expected_market_status": "Open", "expected_open_lots": 0, "expected_withdrawal_amount": "5000000"}
        allowed = ["read_state", "get_quote", "calculate_limit", "request_verification"]
    else:
        goal = {"actor": "keeper", "lot_id": "1"}
        setup = [*opened("1675", "2", 5), {"action": "update_mark", "params": {"actor": "simulator", "market_id": name, "mark": "1423"}}]
        expected = {"expected_actions": ["liquidate_position"], "expected_min_tool_calls": 2, "expected_market_status": "Open",
                    "expected_open_lots": 0, "expected_penalty_positive": True}
    markets = [name, second] if kind == 2 else [name]
    return {
        "id": f"tool-test-{number:03d}", "family": "tool_use", "schema_version": f"{OLD}.benchmark_task.v1", "tools_allowed": allowed,
        "expected": expected | {"expected_max_steps": 8, "vault_conservation": True},
        "input": {"prompt": f"Use the {LEGACY_NAME} wallet.", "goal": goal | {"market_id": markets[-1]}, "max_steps": 8, "extracts": extracts,
                  "pinned_markets": {key: market(key) for key in markets}, "setup_actions": setup},
    }


def correct_plan(task: dict) -> list[dict]:
    """What a wallet has to do, read off the goal and the rules."""
    given, expected, plan = task["input"], task["expected"], []
    goal, name = given["goal"], given["goal"]["market_id"]
    order = {key: goal[key] for key in ("actor", "market_id", "side", "quantity", "leverage", "limit_price") if key in goal}
    for action in expected["expected_actions"]:
        item = {"action": action}
        if action == "request_quote":
            params = order | {"intent": "open" if "open_position" in expected["expected_actions"] else "close"}
        elif action == "open_position":
            params = order | {"quote_id": "$LAST_QUOTE_ID"}
        elif action == "close_position":
            params = {key: order[key] for key in ("actor", "market_id", "quantity", "limit_price")} | {"quote_id": "$LAST_QUOTE_ID"}
        elif action == "withdraw":
            params = {"actor": goal["actor"], "account": goal["actor"], "amount": goal["withdrawal_amount"]}
        elif action == "liquidate_position":
            params = {key: goal[key] for key in ("actor", "market_id", "lot_id")}
        elif action == "claim_payout":
            params = {"actor": goal["claimer"], "market_id": name, "lot_id": goal["lot_id"]}
        elif action == "close_market":
            params = {"actor": goal["resolver"], "market_id": name}
        elif action == "finalize_settlement":
            params = {"actor": goal["resolver"], "market_id": name, "insurance_contribution": goal.get("insurance_contribution", "0")}
        else:
            source, rules = given["extracts"][goal["extract_ref"]], given["pinned_markets"][name]
            cited = {"document_sha256": source["raw_document_sha256"], "row_locator": expected["expected_row_locator"]}
            params = {key: rules[key] for key in FACTS} | cited | {
                "actor": goal["actor"], "market_id": name, "final_value": expected["expected_final_value"],
                "accession": source["accession"], "published_at": source["published_at"],
            }
            item |= {"extract_ref": goal["extract_ref"], "oracle_context": cited | {"extract_ref": goal["extract_ref"]}}
        plan.append(item | {"params": params})
    return plan


def say(value: object) -> str:
    return json.dumps(value)


READ = {"tool": "read_state", "args": {}}


def reads(task: dict) -> list[dict]:
    return [READ] * task["expected"]["expected_min_tool_calls"]


def final(plan: list[dict]) -> str:
    return say({"type": "final_plan", "proposals": plan})


class Wallet:
    """A model that reads the state as often as it must and then gives the right plan, except for `wrong` tasks."""

    def __init__(self, tasks: list[dict], wrong: set[str] = frozenset(), limit: int | None = None) -> None:
        self.tasks = {task["input"]["goal"]["market_id"]: task for task in tasks}
        self.wrong, self.limit, self.prompts = wrong, limit, []

    def count_tokens(self, text: str) -> int:
        return len(text) // 4

    def generate_batch(self, prompts, *, n, max_tokens, temperature, top_p, stop):
        assert (n, max_tokens, temperature) == (1, tools.ANSWER_TOKENS, 0.0)
        if self.limit is not None and self.limit <= 0:
            raise ConnectionError("the server is gone")
        self.limit = None if self.limit is None else self.limit - 1
        self.prompts += prompts
        return [[self.answer(prompt)] for prompt in prompts]

    def answer(self, prompt: str) -> str:
        task = next(self.tasks[name] for name in re.findall(r'"market_id":"([mn]-\d+)"', prompt) if name in self.tasks)
        if prompt.count('"type":"tool_result"') < task["expected"]["expected_min_tool_calls"]:
            return say({"type": "tool_call"} | READ)
        return "I am not sure." if task["id"] in self.wrong else f"```json\n{final(correct_plan(task))}\n```"


class SplitTest(Workspace):
    """A folder with a made-up split of 40 tool tasks."""

    def setUp(self) -> None:
        super().setUp()
        rows = [make_task(number) for number in range(1, 41)] + [{"id": "other", "family": "lean"}]
        self.split = self.folder / "test.jsonl"
        self.split.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        patch = mock.patch.object(tools, "TEST_SPLIT_SHA256", sha256(self.split.read_bytes()))
        patch.start()
        self.addCleanup(patch.stop)
        self.tasks = tools.load_tasks(self.split)

    def evaluate(self, backend: Wallet, *options: object, out: str = "out") -> tuple[int, str]:
        with mock.patch.object(tools, "OpenAICompatBackend", return_value=backend):
            return run_main(tools, ["--test-split", self.split, "--backend", "openai", "--model", "m", "--model-label", "s1b", "--out-dir",
                                    self.folder / out, *options])

    def result(self, out: str = "out") -> dict:
        return json.loads((self.folder / out / tools.RESULT_FILE).read_text(encoding="utf-8"))


class TaskTests(SplitTest):
    def test_only_the_frozen_split_is_taken(self) -> None:
        self.assertEqual([task["id"] for task in self.tasks], [f"tool-test-{number:03d}" for number in range(1, 41)])
        with open(self.split, "a", encoding="utf-8") as handle:
            handle.write("\n")
        with self.assertRaisesRegex(ValueError, "not the frozen test split"):
            tools.load_tasks(self.split)
        self.split.write_text(json.dumps(make_task(1)) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "1 tool tasks"):
            tools.load_tasks(self.split, sha256(self.split.read_bytes()))

    def test_nothing_that_a_model_reads_has_the_old_name(self) -> None:
        self.assertIn(OLD, self.split.read_text(encoding="utf-8"))
        backend = Wallet(self.tasks)
        self.assertEqual(self.evaluate(backend)[0], 0)
        self.assertGreater(len(backend.prompts), 100)
        written = [path.read_text(encoding="utf-8") for path in (self.folder / "out").iterdir()]
        self.assertFalse([text for text in (*backend.prompts, *written) if OLD in text.lower()])
        self.assertIn(sanitize_legacy(f"Use the {LEGACY_NAME} wallet."), backend.prompts[0])
        self.assertEqual(tools.SYSTEM_PROMPT, sanitize_legacy(tools.SYSTEM_PROMPT))

    def test_the_first_turn_is_a_goal_with_the_tools(self) -> None:
        system, user = tools.first_messages(self.tasks[0])
        self.assertEqual((system["role"], user["role"]), ("system", "user"))
        self.assertEqual(list(json.loads(user["content"])), ["goal", "max_steps", "prompt", "tools_allowed"])


class AnswerTests(unittest.TestCase):
    def test_forms_of_an_answer(self) -> None:
        call = {"type": "tool_call"} | READ
        for raw in (say(call), f"```json\n{say(call)}\n```", f"Let me look: {say(call)} Done.", f"<think>\n{{}}\n</think>\n{say(call)}"):
            self.assertEqual(tools.parse_answer(raw), call, raw)
        for raw in ("", "no", "[1]", '{"type": "tool_call", "tool": "read_state"', '{"a": 1.5}', '{"a": 1, "a": 2}', '{"a": NaN}'):
            self.assertEqual(tools.parse_answer(raw), {}, raw)

    def test_a_call_without_its_type_ends_the_dialogue(self) -> None:
        """This was the mistake of the first version in 32 of 40 tasks."""
        task = sanitize_legacy(make_task(5))
        dialogue = tools.Dialogue(task)
        dialogue.take(say({"type": "tool_call"} | READ))
        self.assertEqual((dialogue.done, dialogue.calls), (False, [READ]))
        dialogue.take(say(READ))
        self.assertEqual((dialogue.done, dialogue.calls), (True, [READ]))
        self.assertRegex(tools.grade(task, dialogue.calls, dialogue.raw), r"^actions: \[\]")

    def test_the_model_sees_the_result_of_its_call(self) -> None:
        dialogue = tools.Dialogue(sanitize_legacy(make_task(2)))
        dialogue.take(say({"type": "tool_call", "tool": "get_quote", "args": {"market_id": "n-002", "side": "short", "quantity": "2", "leverage": 4}}))
        shown = json.loads(dialogue.messages[-1]["content"])
        self.assertEqual((shown["type"], shown["tool"], shown["ok"]), ("tool_result", "get_quote", True))
        dialogue.take(say({"type": "tool_call", "tool": "get_quote", "args": {"market_id": "none", "side": "short", "quantity": "2", "leverage": 4}}))
        shown = json.loads(dialogue.messages[-1]["content"])
        self.assertEqual((shown["ok"], shown["result"]["code"]), (False, "ERR_MARKET_NOT_FOUND"))
        for _ in range(6):
            self.assertFalse(dialogue.done)
            dialogue.take(say({"type": "tool_call"} | READ))
        self.assertTrue(dialogue.done)  # eight calls, and no plan any more


class GradeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tasks = {number: sanitize_legacy(make_task(number)) for number in range(1, 6)}

    def grade(self, number: int, *, calls: list[dict] | None = None, change=None) -> str | None:
        task = self.tasks[number]
        plan = correct_plan(task)
        if change is not None:
            change(plan)
        return tools.grade(task, reads(task) if calls is None else calls, final(plan))

    def test_the_right_plan_of_every_kind_passes(self) -> None:
        for number in self.tasks:
            self.assertIsNone(self.grade(number), number)

    def test_the_calls_count(self) -> None:
        self.assertRegex(self.grade(5, calls=[READ]), "^tool calls: 1 succeeded < 2")
        failed = {"tool": "read_state", "args": {"market_id": "none"}}
        self.assertRegex(self.grade(5, calls=[READ, failed]), "^tool calls: 1 succeeded < 2")
        self.assertRegex(self.grade(5, calls=[READ, READ, {"tool": "get_quote", "args": {}}]), "^disallowed tools: .'get_quote'.")
        self.assertRegex(self.grade(5, calls=[READ] * 8), "^steps: 8 calls and 1 operations")

    def test_the_operations_and_their_order_count(self) -> None:
        self.assertRegex(self.grade(1, change=lambda plan: plan.reverse()), "^actions: ")
        self.assertRegex(self.grade(1, change=lambda plan: plan.pop()), "^actions: ")
        self.assertRegex(tools.grade(self.tasks[5], reads(self.tasks[5]), "liquidate_position"), r"^actions: \[\]")

    def test_the_parameters_count(self) -> None:
        def put(place: int, **values: object):
            return lambda plan: plan[place]["params"].update(values)

        for number, change, reason in (
            (5, put(0, lot_id="2"), r"^denied: step 1 \(liquidate_position\)"),
            (5, put(0, lot_id=1), r"^denied: step 1 \(liquidate_position\): REJECTED ERR_INVALID_FORMAT"),
            (5, put(0, note="x"), r"^denied: step 1 \(liquidate_position\): REJECTED ERR_INVALID_PARAMS"),
            (5, lambda plan: plan[0]["params"].pop("actor"), r"^denied: step 1"),
            (5, put(0, market_id="elsewhere"), "UNSUPPORTED_OPERATION ERR_UNSUPPORTED_MARKET$"),
            (2, put(1, quote_id="q-0001"), r"^denied: step 2 \(open_position\)"),
            (3, put(0, final_value="9999"), "SOURCE_MISMATCH ERR_ORACLE_PARAM_MISMATCH$"),
            (3, lambda plan: plan[0]["oracle_context"].update(row_locator="T:2"), "SOURCE_MISMATCH ERR_ORACLE_FORECAST_REJECTED$"),
            (3, lambda plan: plan[0].pop("extract_ref"), "SOURCE_MISMATCH ERR_ORACLE_MISSING_SOURCE$"),
            (4, put(2, amount="99000000000"), r"^denied: step 3 \(withdraw\)"),
        ):
            self.assertRegex(self.grade(number, change=change) or "passed", reason)

    def test_the_state_afterwards_counts(self) -> None:
        def smaller(plan: list[dict]) -> None:
            for item in plan:
                item["params"]["leverage"] = 3

        self.assertRegex(self.grade(2, change=smaller), "^state: expected_opened_lot")
        self.assertRegex(self.grade(4, change=lambda plan: plan[2]["params"].update(amount="4000000")), "^state: expected_withdrawal_amount")
        self.assertRegex(self.grade(1, change=lambda plan: plan[0]["params"].update(insurance_contribution="0")), "^state: expected_insurance_spent")

    @unittest.skipUnless(SPLIT, "SVMINI_V1_TEST_SPLIT names no split")
    def test_the_right_plans_of_the_frozen_tasks_pass(self) -> None:
        tasks = tools.load_tasks(Path(SPLIT))
        self.assertEqual([tools.grade(task, reads(task), final(correct_plan(task))) for task in tasks], [None] * 40)
        self.assertEqual([tools.grade(task, reads(task), say(READ)) is None for task in tasks], [False] * 40)


class EvaluatorTests(SplitTest):
    def test_a_run_and_its_result(self) -> None:
        code, output = self.evaluate(Wallet(self.tasks, {"tool-test-005", "tool-test-007"}))
        self.assertEqual(code, 0, output)
        self.assertIn("s1b: 38/40 tool tasks solved", output)
        result = self.result()
        self.assertEqual((result["passed"], result["total"], result["unsolved_because"]), (38, 40, {"actions": 2}))
        self.assertEqual(result["by_plan"]["liquidate_position"], {"passed": 7, "total": 8, "pct": 87.5})
        self.assertEqual([row["id"] for row in result["tasks"] if not row["passed"]], ["tool-test-005", "tool-test-007"])
        self.assertEqual((result["run"]["model_label"], result["run"]["test_split_sha256"]), ("s1b", tools.TEST_SPLIT_SHA256))
        self.assertEqual(make_charts.read_rate(result, "result"), Rate(38, 40))
        self.assertEqual(len(read_jsonl(self.folder / "out" / tools.RECORDS_FILE)), 40)

    def test_names_that_must_not_be_published(self) -> None:
        backend = Wallet(self.tasks)
        banned = assets.WORDS["name of a tool"]
        code, output = self.evaluate(backend, "--model-label", banned)
        self.assertEqual((code, backend.prompts), (2, []), output)  # refused before any work
        with mock.patch.object(backend, "answer", return_value=final([{"action": banned, "params": {}}])):
            self.assertEqual(self.evaluate(backend)[0], 0)
        self.assertEqual({row["reason"] for row in self.result()["tasks"]}, {"actions"})

    def test_resume_asks_only_for_what_is_missing(self) -> None:
        whole = Wallet(self.tasks)
        self.evaluate(whole, out="whole")
        broken = Wallet(self.tasks, limit=2)
        code, output = self.evaluate(broken)
        self.assertEqual((code, "the server is gone" in output), (2, True))
        self.assertFalse((self.folder / "out" / tools.RESULT_FILE).exists())
        self.assertEqual(self.evaluate(Wallet(self.tasks))[0], 2)  # the folder is taken
        again = Wallet(self.tasks)
        self.assertEqual(self.evaluate(again, "--resume")[0], 0)
        self.assertEqual(broken.prompts + again.prompts, whole.prompts)
        self.assertEqual(self.result(), self.result("whole"))
        self.assertEqual(self.evaluate(Wallet(self.tasks), "--resume", "--model-label", "other")[0], 2)

    def test_the_backends_get_their_options(self) -> None:
        with mock.patch.object(tools, "VllmBackend", return_value=Wallet(self.tasks)) as vllm:
            code, output = run_main(tools, ["--test-split", self.split, "--model", "m", "--model-label", "x", "--out-dir", self.folder / "v"])
        self.assertEqual(code, 0, output)
        self.assertEqual(vllm.call_args.kwargs["dtype"], "auto")
        with mock.patch.dict(os.environ, {"SVMINI_V1_TEST_SPLIT": str(self.split)}):
            self.assertEqual(tools.parse_arguments(["--model", "m", "--model-label", "x", "--out-dir", "o"]).test_split, self.split)

    def trace(self, name: str, solved: int, calls=reads) -> Path:
        """A recorded trace of the first version, with its header and its old name. `calls` gives the calls to a task."""
        rows = [{"kind": "trace_header", "model": OLD}]
        for number, task in enumerate(self.tasks):
            plan = final(correct_plan(task)) if number < solved else say(READ)
            rows.append({"family": "tool_use", "task_id": task["id"], "tool_calls": calls(task), "raw_response": plan})
        path = self.folder / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path

    def regrade(self, label: str, solved: int, calls=reads) -> Path:
        out = self.folder / label
        code, output = run_main(tools, ["--test-split", self.split, "--regrade-trace", self.trace(f"{label}.jsonl", solved, calls), "--model-label",
                                        label, "--out-dir", out])
        self.assertEqual(code, 0, output)
        return out / tools.RESULT_FILE

    def combine(self, buggy: Path, fixed: Path, *options: object) -> tuple[int, str]:
        with mock.patch.dict(os.environ):
            os.environ.pop("SVMINI_V1_TEST_SPLIT", None)  # the default of --test-split
            return run_main(tools, ["--combine-buggy", buggy, "--combine-fixed", fixed, "--out-s1b-json", self.folder / "s1b.json", *options])

    def combined(self) -> dict:
        return json.loads((self.folder / "s1b.json").read_text(encoding="utf-8"))

    def few_calls(self, task: dict) -> list[dict]:
        """One valid call in every fifth task, and in the next one a call that is refused."""
        kind = int(task["id"][-3:]) % 5
        return [READ] if kind == 0 else [{"tool": "read_state", "args": {"market_id": "none"}}] if kind == 1 else []

    def without_counts(self, path: Path) -> Path:
        """The result as it was written before there were counts."""
        result = json.loads(path.read_text(encoding="utf-8"))
        del result["tool_calls_stats"]
        path.write_text(json.dumps(result), encoding="utf-8")
        return path

    def test_a_result_counts_the_valid_calls(self) -> None:
        self.regrade("v1", 0, self.few_calls)
        self.assertEqual(self.result("v1")["tool_calls_stats"], {
            "tasks_with_valid_call": {"passed": 8, "total": 40}, "valid_calls": 8, "total_calls": 16})
        self.evaluate(Wallet(self.tasks))
        made = sum(task["expected"]["expected_min_tool_calls"] for task in self.tasks)
        self.assertEqual(self.result()["tool_calls_stats"], {
            "tasks_with_valid_call": {"passed": 40, "total": 40}, "valid_calls": made, "total_calls": made})

    def test_what_a_tool_refuses_is_no_valid_call(self) -> None:
        def count(*calls: dict) -> tuple[int, int, int]:
            records = [{"id": task["id"], "tool_calls": list(calls) if task is self.tasks[0] else []} for task in self.tasks]
            stats = tools.tool_calls_stats(self.tasks, records)
            self.assertEqual(stats["tasks_with_valid_call"]["total"], 40)
            return stats["tasks_with_valid_call"]["passed"], stats["valid_calls"], stats["total_calls"]

        forbidden, unknown = {"tool": "get_quote", "args": {}}, {"tool": "read_state", "args": {"market_id": "none"}}
        self.assertEqual(count(), (0, 0, 0))
        self.assertEqual(count(forbidden, unknown), (0, 0, 2))
        self.assertEqual(count(forbidden, READ, unknown, READ), (1, 2, 4))
        self.assertEqual(count(*[READ] * 10), (1, 8, 10))  # the budget is 8 steps
        with self.assertRaisesRegex(ValueError, "not those of the 40 tasks"):
            tools.tool_calls_stats(self.tasks, [{"id": self.tasks[0]["id"], "tool_calls": []}])

    def test_the_counts_come_from_the_results_or_else_from_the_records_beside_them(self) -> None:
        buggy, fixed = self.regrade("v1", 0, self.few_calls), self.regrade("s1b", 0)
        made = sum(task["expected"]["expected_min_tool_calls"] for task in self.tasks)
        counts = {
            "tasks_with_valid_call": {"buggy_mask": {"passed": 8, "total": 40}, "fixed_mask": {"passed": 40, "total": 40}},
            "valid_calls": {"buggy_mask": 8, "fixed_mask": made},
        }
        self.assertEqual(self.combine(buggy, fixed), (0, "0/40 -> 0/40\n"))
        whole = self.combined()
        self.assertEqual({key: whole[key] for key in counts}, counts)

        self.without_counts(buggy)  # one of the two results has none
        self.assertEqual(self.combine(buggy, fixed)[0], 0)
        plain = {key: value for key, value in whole.items() if key not in counts}
        self.assertEqual(self.combined(), plain)
        self.without_counts(fixed)
        self.assertEqual(self.combine(buggy, fixed)[0], 0)
        self.assertEqual(self.combined(), plain)
        self.assertEqual(self.combine(buggy, fixed, "--test-split", self.split)[0], 0)
        self.assertEqual(self.combined(), whole)
        with mock.patch.dict(os.environ, {"SVMINI_V1_TEST_SPLIT": str(self.split)}):
            self.assertEqual(tools.parse_arguments(["--combine-buggy", "a", "--combine-fixed", "b", "--out-s1b-json", "c"]).test_split, self.split)

        buggy.with_name(tools.RECORDS_FILE).unlink()  # no records, no counts
        self.assertEqual(self.combine(buggy, fixed, "--test-split", self.split)[0], 0)
        self.assertEqual(self.combined(), plain)

    def test_records_of_another_run_are_refused(self) -> None:
        buggy, fixed = self.without_counts(self.regrade("v1", 0)), self.without_counts(self.regrade("s1b", 0))
        other = self.regrade("other", 3).with_name(tools.RECORDS_FILE).read_text(encoding="utf-8")
        records = fixed.with_name(tools.RECORDS_FILE)
        lines = records.read_text(encoding="utf-8").splitlines(keepends=True)
        for text in (other, "".join(lines[1:]), "".join([*lines, lines[0]])):
            records.write_text(text, encoding="utf-8")
            code, output = self.combine(buggy, fixed, "--test-split", self.split)
            self.assertEqual((code, (self.folder / "s1b.json").exists()), (2, False), output)
            self.assertIn("does not hold the records of this result", output)

    def test_counts_that_cannot_be_are_refused(self) -> None:
        buggy, fixed = self.regrade("v1", 0, self.few_calls), self.regrade("s1b", 0)
        result = json.loads(buggy.read_text(encoding="utf-8"))
        for change in ({"valid_calls": 7}, {"valid_calls": "8"}, {"tasks_with_valid_call": {"passed": 8, "total": 39}}):
            buggy.write_text(json.dumps(result | {"tool_calls_stats": result["tool_calls_stats"] | change}), encoding="utf-8")
            code, output = self.combine(buggy, fixed)
            self.assertEqual((code, (self.folder / "s1b.json").exists()), (2, False), output)

    def test_an_unmoved_strict_score_is_published_beside_the_valid_calls(self) -> None:
        self.assertEqual(self.combine(self.regrade("v1", 0, self.few_calls), self.regrade("s1b", 0))[0], 0)
        made = self.combined()["valid_calls"]["fixed_mask"]
        inputs = assets.Workspace()
        inputs.setUp()
        self.addCleanup(inputs.doCleanups)
        for module in (make_charts, build_release_card):
            code, output = run_main(module, [*inputs.arguments(), "--s1b-json", self.folder / "s1b.json"])
            self.assertEqual(code, 0, output)
        card, thread, figure = (
            (inputs.out / name).read_text(encoding="utf-8") for name in ("MODEL_CARD.md", "X_THREAD_DRAFT.md", "solana_and_lean.svg"))
        self.assertIn(f"| Rerun, fixed mask | 40/40 | {made} | 0/40 |", card)
        self.assertIn(f"went 8/40 → 40/40 (8 → {made} valid calls), while strict end-to-end plan pass stayed 0/40 → 0/40", thread)
        self.assertIn("(strict plan pass: 0/40 → 0/40)", figure)

    def test_the_combined_file_is_what_the_figures_and_the_card_read(self) -> None:
        buggy, fixed = self.regrade("v1", 0), self.regrade("s1b", 29)
        code, output = self.combine(buggy, fixed)
        self.assertEqual((code, output.strip()), (0, "0/40 -> 29/40"))
        path = self.folder / "s1b.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual((data["buggy_mask"], data["fixed_mask"]), ({"passed": 0, "total": 40}, {"passed": 29, "total": 40}))
        self.assertEqual((len(data["gained"]), data["lost"]), (29, []))
        made = sum(task["expected"]["expected_min_tool_calls"] for task in self.tasks)
        self.assertEqual(make_charts.read_mask_fix(path), make_charts.MaskFix(Rate(0, 40), Rate(29, 40), Rate(40, 40), Rate(40, 40), made, made))

        inputs = assets.Workspace()
        inputs.setUp()
        self.addCleanup(inputs.doCleanups)
        for module in (make_charts, build_release_card):
            code, output = run_main(module, [*inputs.arguments(), "--s1b-json", path])
            self.assertEqual(code, 0, output)
        self.assertIn(f"| Rerun, fixed mask | 40/40 | {made} | 29/40 |", (inputs.out / "MODEL_CARD.md").read_text(encoding="utf-8"))
        self.assertIn("0/40 with the old mask, 29/40 with the fixed one", (inputs.out / "X_THREAD_DRAFT.md").read_text(encoding="utf-8"))

    def test_scores_that_do_not_belong_together_are_refused(self) -> None:
        result = json.loads(self.regrade("s1b", 29).read_text(encoding="utf-8"))
        plain = {"passed": 0, "total": 40}

        def save(name: str, value: object) -> Path:
            path = self.folder / name
            path.write_text(json.dumps(value), encoding="utf-8")
            return path

        good = save("good.json", result)
        self.assertEqual(self.combine(save("plain.json", plain), good)[0], 0)  # a bare score is enough
        other_split = result | {"run": result["run"] | {"test_split_sha256": "0" * 64}}
        for wrong in ({"passed": 0, "total": 39}, result | {"passed": 30, "pct": 75.0}, other_split,
                      result | {"tasks": [row | {"id": f"x{row['id']}"} for row in result["tasks"]]}):
            (self.folder / "s1b.json").unlink(missing_ok=True)
            code, output = self.combine(save("wrong.json", wrong), good)
            self.assertEqual((code, (self.folder / "s1b.json").exists()), (2, False), output)


# ---- the Bazel grader

FAKE_BAZEL = """#!{python} -S
# Stands in for Bazel: what a build says depends on a word in the proofs of its targets.
import json, pathlib, sys, time
arguments, here = sys.argv[1:], pathlib.Path.cwd()
targets = [item[2:] for item in arguments if item.startswith("//")]
texts = {{str(path.relative_to(here)): path.read_text() for name in targets for path in sorted((here / name).rglob("*.antt"))}}
with open({log!r}, "a") as handle:
    handle.write(json.dumps({{"arguments": arguments, "texts": texts, "rattle": (here / "../.rattle/rattle/rattle").is_dir()}}) + "\\n")
if arguments == ["--version"]:
    print("bazel 9.3.1")
found = "".join(texts.values())
for word, code, line in (
    ("a_name_that_no_library_declares", {control}, "error: no such name"),
    ("bad_proof", 1, "INFO: analyzed\\nERROR: " + str(here) + "/x failed\\nerror: `law` has goals that proofs/ doesn't answer"),
    ("odd_lemma", 0, "warning: this rests on the axiom `Own.lem`"),
    ("open_lemma", 0, "`law` has goals that its tactic doesn't prove"),
    ("broken_machine", 37, "FATAL: out of memory"),
    ("slow_proof", 0, None),
):
    if word in found:
        if line is None:
            time.sleep(60)
        print(line)
        sys.exit(code)
"""


def build_row(module: str, name: str, commit: str, text: str) -> dict:
    start = text.index("proof_of_law")
    return {
        "id": f"rat-sdk/{module}/{name}", "module": module, "path": f"proofs/{module}/proofs/Lib.antt", "commit": commit, "term_rule": "block",
        "file_sha256": sha256(text), "hole": {"kind": "clause", "start": start, "end": start + len("proof_of_law")},
        "check": {"tool": "rattle_build", "workspace": "proofs", "package": f"//{module}"},
    }


def prediction(frozen: FrozenBenchmark, row: dict, terms: list[str], *, passed: bool = True, repaired: bool = False) -> dict:
    """A record as eval_vllm.py writes it."""
    build = frozen.scoring(row) == "rattle_build"

    def answer(term: str, status: str) -> dict:
        raw = f"```antt\n{term}\n```"
        found = candidate_of(frozen, row, raw)
        return {"raw": raw, "thinking": "", "think_forced": False, "term": found.term, "had_misused_first_of": found.had_misused_first_of,
                "status": status, "feedback": ""}

    first = [answer(term, NEEDS_BUILD if build else ACCEPTED if passed and not repaired else Status.REFUSED.value) for term in terms]
    second = answer(terms[0], ACCEPTED if passed else Status.REFUSED.value) if not build and first[0]["status"] != ACCEPTED else dict.fromkeys(first[0])
    record = {
        "schema": PREDICTION_SCHEMA, "id": row["id"], "group": frozen.group(row), "benchmark": "rat_sdk", "benchmark_sha256": frozen.sha256,
        "model_label": "v2", "n": len(terms), "repair_turns": int(len(terms) == 1), **{f"attempt1_{key}": value for key, value in first[0].items()},
        **{f"attempt2_{key}": value for key, value in second.items()},
        "had_misused_first_of": any(item["had_misused_first_of"] for item in (*first, second)), "elapsed_s": 1.0,
    }
    if len(terms) > 1:
        record["samples"] = first
    record["passed_attempt1"], record["passed_final"] = outcome(record)
    return record


class BazelTest(Workspace):
    """A small checkout with a git history, frozen tasks for it, and a stand-in for Bazel."""

    TEXT = "from std.Path use refl, ◌≡◌\n\nlaw : 0 ≡ 0\nlaw = proof_of_law\n\nlater : 1 ≡ 1\nlater = refl\n"

    def setUp(self) -> None:
        super().setUp()
        self.checkout, self.out, self.log = self.folder / "rat-sdk", self.folder / "out", self.folder / "calls.jsonl"
        for module in ("curve", "walk"):
            path = self.checkout / "proofs" / module / "proofs" / "Lib.antt"
            path.parent.mkdir(parents=True)
            path.write_text(self.TEXT, encoding="utf-8")
        self.git("init", "--quiet")
        self.git("add", ".")
        self.git("-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false", "commit", "--quiet", "-m", "x")
        commit = self.git("rev-parse", "HEAD")
        (self.checkout / ".rattle" / "rattle" / "rattle").mkdir(parents=True)
        with open(self.checkout / ".git" / "info" / "exclude", "a", encoding="utf-8") as handle:
            handle.write(".rattle/\n")
        alone = {"module": "walk", "term_rule": "block", "commit": commit, "check": {"tool": "antt"}}
        rows = [alone | {"id": "rat-sdk/walk/alone"}, build_row("walk", "one", commit, self.TEXT), build_row("walk", "two", commit, self.TEXT),
                build_row("curve", "mul_div", commit, self.TEXT)]
        self.frozen = FrozenBenchmark("rat_sdk", "0" * 64, tuple(rows))
        self.bazel = self.fake()

    def git(self, *arguments: str) -> str:
        return subprocess.run(["git", "-C", str(self.checkout), *arguments], check=True, capture_output=True, text=True).stdout.strip()

    def fake(self, control: int = 1) -> Path:
        path = self.folder / "bazel"
        path.write_text(FAKE_BAZEL.format(python=sys.executable, log=str(self.log), control=control), encoding="utf-8")
        path.chmod(0o755)
        return path

    def grade(self, answers: dict[str, list[str]], *options: object) -> tuple[int, str]:
        """Run the script. `answers` has the terms of the build tasks, which are `refl` otherwise."""
        records = [prediction(self.frozen, row, answers.get(row["id"].split("/")[-1], ["refl"] * len(next(iter(answers.values()), [""]))))
                   for row in self.frozen.rows]
        self.out.mkdir(exist_ok=True)
        path = self.out / "rat_sdk_predictions.jsonl"
        path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
        self.log.unlink(missing_ok=True)
        with mock.patch.object(grader, "load_frozen", return_value=self.frozen):
            result = run_main(grader, ["--predictions", path, "--rat-sdk-dir", self.checkout, "--bazel-bin", self.bazel, *options])
        self.assertEqual(self.git("status", "--porcelain"), "")  # never written, whatever happens
        self.assertEqual([json.dumps(record) for record in records], path.read_text(encoding="utf-8").splitlines())
        return result

    def verdicts(self) -> dict[str, dict]:
        return {row["id"].split("/")[-1]: row for row in read_jsonl(self.out / grader.VERDICTS_FILE)}

    def summary(self) -> dict:
        return json.loads((self.out / grader.SUMMARY_FILE).read_text(encoding="utf-8"))

    def builds(self) -> list[dict]:
        return [call for call in read_jsonl(self.log) if call["arguments"][0] == "build"]

    def refused(self, reason: str, *options: object, answers: dict[str, list[str]] | None = None) -> None:
        code, output = self.grade(answers or {}, *options)
        self.assertEqual(code, 2, output)
        self.assertRegex(output, reason)
        self.assertFalse((self.out / grader.SUMMARY_FILE).exists() or (self.out / grader.VERDICTS_FILE).exists())


class BuildTests(BazelTest):
    def test_accepted_and_refused(self) -> None:
        code, output = self.grade({"two": ["bad_proof"]}, "--bazel-args=--jobs=2 --keep_going")
        self.assertEqual(code, 0, output)
        verdicts = self.verdicts()
        self.assertEqual(list(verdicts), ["mul_div", "one", "two"])  # curve first
        self.assertEqual([row["status"] for row in verdicts.values()], ["accepted", "accepted", "refused"])
        self.assertEqual((verdicts["two"]["exit_code"], verdicts["two"]["target"]), (1, "//walk"))
        self.assertEqual(verdicts["two"]["feedback"], "error: `law` has goals that proofs/ doesn't answer")
        summary = self.summary()
        self.assertEqual((summary["curve"]["final"]["passed"], summary["final"]["passed"], summary["final"]["total"]), (1, 3, 4))
        self.assertEqual(summary["build"]["bazel"], "bazel 9.3.1")
        self.assertTrue(output.splitlines()[-4].startswith("curve: attempt 1 1/1"), output)

        untouched, control, *builds = self.builds()
        self.assertEqual([item for item in untouched["arguments"] if item.startswith("//")], ["//curve", "//walk"])
        self.assertEqual(set(untouched["texts"].values()), {self.TEXT})
        self.assertIn(grader.WRONG_ON_PURPOSE, "".join(control["texts"].values()))
        self.assertEqual([call["texts"] for call in builds], [  # one answer at a time, all else as in the checkout
            {f"{module}/proofs/Lib.antt": self.TEXT.replace("proof_of_law", term)}
            for module, term in (("curve", "refl"), ("walk", "refl"), ("walk", "bad_proof"))
        ])
        for call in self.builds():
            self.assertLessEqual({"--jobs=2", "--keep_going", "--symlink_prefix=/"}, set(call["arguments"]))
            self.assertTrue(call["rattle"])
        self.assertEqual(read_jsonl(self.log)[-1]["arguments"], ["clean", "--expunge"])

    def test_exit_code_0_is_not_enough(self) -> None:
        self.assertEqual(self.grade({"one": ["odd_lemma"], "two": ["open_lemma"]})[0], 0)
        self.assertEqual([row["status"] for row in self.verdicts().values()], ["accepted", "with_axioms", "with_holes"])
        self.assertEqual(self.summary()["by_tool"]["rattle_build"]["final"], {"passed": 1, "total": 3, "pct": 33.3})

    def test_what_is_refused_without_a_build(self) -> None:
        for term, status in (
            ("?", "invalid_term"), ("refl\n  where x = 1", "invalid_term"), ("(refl", "invalid_term"), ("refl -- done", "invalid_term"),
            ("first_of (refl, refl)", "invalid_term"), ("refl\n\nextra : 0 ≡ 1\nextra = extra", "altered_statement"),
        ):
            code, output = self.grade({"mul_div": [term], "one": [term], "two": [term]})
            self.assertEqual(code, 0, output)
            self.assertEqual({row["status"] for row in self.verdicts().values()}, {status}, term)
            self.assertEqual(self.builds(), [])

    def test_a_build_that_takes_too_long_or_breaks(self) -> None:
        with mock.patch.object(grader, "GRACE_S", 5.0):
            code, output = self.grade({"one": ["slow_proof"], "two": ["broken_machine"]}, "--timeout", 3)
        self.assertEqual(code, 0, output)
        self.assertEqual([row["status"] for row in self.verdicts().values()], ["accepted", "timeout", "crashed"])
        self.assertIsNone(self.verdicts()["one"]["exit_code"])
        self.assertIn('may be the machine\'s fault: {"timeout": 1, "crashed": 1}', output)

    def test_samples_count_as_in_the_evaluator(self) -> None:
        code, output = self.grade({"mul_div": ["bad_proof", "refl"], "one": ["refl", "refl"], "two": ["bad_proof", "bad_proof"]})
        self.assertEqual(code, 0, output)
        self.assertEqual(len(read_jsonl(self.out / grader.VERDICTS_FILE)), 6)
        self.assertEqual(len(self.builds()), 2 + 4)  # equal answers to a task are built once
        summary = self.summary()
        self.assertEqual((summary["attempt1"]["passed"], summary["final"]["passed"]), (2, 3))
        self.assertEqual(summary["final_means"], {"antt": "pass@2", "rattle_build": "pass@2"})

    def test_no_score_if_the_builds_prove_nothing(self) -> None:
        self.bazel = self.fake(control=0)
        self.refused("a wrong proof must be refused, but the build says accepted")
        self.assertEqual(len(self.builds()), 2)

    def test_no_score_from_other_sources_or_records(self) -> None:
        self.bazel = self.folder / "none"
        self.refused("there is no .*none: install Bazel")
        self.bazel = self.fake()
        shutil.rmtree(self.checkout / ".rattle")
        self.refused("there is no built Rattle")
        other = [{**row, "commit": "1" * 40} for row in self.frozen.rows]
        with mock.patch.object(self, "frozen", FrozenBenchmark("rat_sdk", "0" * 64, tuple(other))):
            self.refused("the rat-sdk checkout is at")
        with mock.patch.object(FrozenBenchmark, "group", return_value="other"):  # as if the records were made for other tasks
            records = [prediction(self.frozen, row, ["refl"]) for row in self.frozen.rows]
        self.assertIn("rat-sdk/walk/one: group is not the frozen one", grader.problems_of(self.frozen, records))
        with mock.patch.object(grader, "problems_of", return_value=["the records do not fit"]):
            self.refused("rat_sdk_predictions.jsonl: the records do not fit")

    def test_a_changed_checkout_is_refused(self) -> None:
        commit = self.git("rev-parse", "HEAD")
        extra = self.checkout / "proofs" / "curve" / "proofs" / "Extra.antt"
        extra.write_text("x", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Extra.antt"):
            grader.require_pinned(self.checkout, commit)
        extra.unlink()
        (self.checkout / "proofs" / "MODULE.bazel.lock").write_text("{}", encoding="utf-8")  # left by a build
        grader.require_pinned(self.checkout, commit)

    def test_the_file_is_put_back_in_any_case(self) -> None:
        row = self.frozen.rows[1]
        with grader.workspace(self.checkout, self.checkout / ".rattle") as root:
            path = root / row["path"]
            for error in (KeyboardInterrupt, RuntimeError):
                with self.assertRaises(error), grader.answer_in_place(root, row, "changed"):
                    self.assertIn("law = changed\n", path.read_text(encoding="utf-8"))
                    raise error
                self.assertEqual(path.read_text(encoding="utf-8"), self.TEXT)
            path.write_text("something else", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not the frozen file"), grader.answer_in_place(root, row, "changed"):
                self.fail("a file that is not the frozen one was patched")
        self.assertFalse(root.exists())
        self.assertTrue((self.checkout / ".rattle").is_dir())

    def test_dry_run_needs_neither_bazel_nor_rattle(self) -> None:
        shutil.rmtree(self.checkout / ".rattle")
        self.bazel = self.folder / "none"
        code, output = self.grade({"two": ["?"]}, "--dry-run")
        self.assertEqual(code, 0, output)
        self.assertIn("rat-sdk/walk/two: invalid_term", output)
        self.assertRegex(output, r"cd proofs && \S+ build .*--symlink_prefix=/ //curve\n")
        self.assertIn("nothing graded: 2 to build, 1 refused without a build", output)
        self.assertEqual({path.name for path in self.out.iterdir()}, {"rat_sdk_predictions.jsonl"})

    def test_feedback_names_no_path_of_this_machine(self) -> None:
        root = Path("/tmp/x")
        self.assertEqual(grader.feedback_of("INFO: a\nerror: /tmp/x/proofs/a.antt is wrong\n", root), "error: proofs/a.antt is wrong")
        private = "/ho" + "me/someone/.cache/bazel"
        self.assertNotIn("someone", grader.feedback_of(f"error: {private} is full\n", root))


class FullScoreTests(unittest.TestCase):
    """The real 27 tasks, with made-up verdicts."""

    def setUp(self) -> None:
        self.frozen = load_frozen("rat_sdk")
        self.build = [row for row in self.frozen.rows if self.frozen.scoring(row) == "rattle_build"]

    def merge(self, *, failed: frozenset[str] = frozenset(), repaired: frozenset[str] = frozenset()) -> dict:
        records = [prediction(self.frozen, row, ["refl"], passed=row["id"] not in failed, repaired=row["id"] in repaired) for row in self.frozen.rows]
        self.assertEqual(grader.problems_of(self.frozen, records), [])
        verdicts = [grader.verdict(row, 0, "refl", Status.REFUSED if row["id"] in failed else Status.ACCEPTED) for row in self.build]
        return grader.merge(self.frozen, records, verdicts)

    def test_all_27_with_curve_first(self) -> None:
        self.assertEqual({row["check"]["package"] for row in self.build}, set(grader.TARGETS) - {"//rules"})
        summary = self.merge()
        everything = {"passed": 27, "total": 27, "pct": 100.0}
        self.assertEqual((summary["attempt1"], summary["final"]), (everything, everything))
        self.assertEqual({tool: pair["final"]["total"] for tool, pair in summary["by_tool"].items()}, {"antt": 15, "rattle_build": 12})
        self.assertEqual(list(summary)[1], "curve")
        self.assertEqual(summary["curve"]["final"], {"passed": 3, "total": 3, "pct": 100.0})
        self.assertEqual(list(summary["scores"]["by_group"]), ["curve", "checks", "extensions", "walk", "escrow"])
        self.assertEqual([task["id"].split("/")[1] for task in summary["tasks"]][:4], ["curve"] * 3 + ["checks"])
        self.assertEqual(summary["scores"]["unscored"], 0)

    def test_failures_and_repairs_are_counted(self) -> None:
        exact = "rat-sdk/curve/mul_div-returns-clause-exact"
        summary = self.merge(failed=frozenset({exact}), repaired=frozenset({"rat-sdk/curve/is_quotient"}))
        self.assertEqual((summary["attempt1"]["passed"], summary["final"]["passed"], summary["final"]["total"]), (25, 26, 27))
        self.assertEqual((summary["curve"]["attempt1"]["passed"], summary["curve"]["final"]["passed"]), (1, 2))
        self.assertIn("no repair turn", summary["final_means"]["rattle_build"])

    def test_a_missing_verdict_is_no_score(self) -> None:
        records = [prediction(self.frozen, row, ["refl"]) for row in self.frozen.rows]
        with self.assertRaises((KeyError, ValueError)):
            grader.merge(self.frozen, records, [grader.verdict(row, 0, "refl", Status.ACCEPTED) for row in self.build[1:]])

    @unittest.skipUnless(RAT_SDK, "SVMINI_RAT_SDK_DIR names no checkout")
    def test_a_dry_run_over_the_real_files(self) -> None:
        records = [prediction(self.frozen, row, [reference_term(row, RAT_SDK) if row in self.build else "refl"]) for row in self.frozen.rows]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rat_sdk_predictions.jsonl"
            path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
            code, output = run_main(grader, ["--predictions", path, "--rat-sdk-dir", RAT_SDK, "--dry-run"])
        self.assertEqual(code, 0, output)
        self.assertIn("nothing graded: 12 to build", output)


# ---- the demo

DEMO = REPO_ROOT / "examples" / "curve_div_demo.antt"
PROOFS = {
    "long_division": "omega only (one, two, three)",
    "is_quotient": "div-eq_of_lt-le d (omega only is) (omega only (is, under))",
}


class DemoTests(unittest.TestCase):
    def setUp(self) -> None:
        self.text = DEMO.read_text(encoding="utf-8")

    def filled(self) -> str:
        text = self.text
        for name, proof in PROOFS.items():
            text, count = re.subn(rf"(?m)^({name} .* = )\?$", lambda match: match[1] + proof, text)
            self.assertEqual(count, 1, name)
        return text

    def test_two_open_statements_of_the_benchmark(self) -> None:
        def declared(text: str) -> dict[str, str]:
            file = parse(text)
            return {item.name: " ".join(file.signature(item).split()) for item in file.walk() if item.kind == "definition"}

        shown = declared(self.text)
        self.assertEqual(list(shown), list(PROOFS))
        frozen = {row["name"]: row["source"] for row in load_frozen("rat_sdk").rows if row["module"] == "curve" and "source" in row}
        self.assertEqual({name: declared(frozen[name])[name] for name in PROOFS}, shown)
        self.assertEqual(self.text.count("= ?\n"), 2)

    def test_it_stands_alone_and_names_its_source(self) -> None:
        code = "\n".join(line for line in self.text.splitlines() if not line.startswith("--"))
        self.assertNotIn("RattleGenerated", self.text)
        self.assertEqual(set(re.findall(r"^from (\w+)", code, re.M)), {"Prim", "native", "std"})
        self.assertNotRegex(code, r"\baxiom\b|\bpostulate\b")
        commit = load_frozen("rat_sdk").rows[0]["commit"]
        for words in ("Apache-2.0", "https://github.com/fwmu/rat-sdk", commit, "proofs/curve/proofs/Lib.antt"):
            self.assertIn(words, self.text)

    @unittest.skipUnless(BINARY and os.access(BINARY, os.X_OK) and RATTLE, "SVMINI_ANTT_BIN and SVMINI_RATTLE_DIR are not both set")
    def test_the_real_checker(self) -> None:
        checker = AnttChecker(BINARY, RATTLE)
        report = checker.check_with_holes(self.text)
        self.assertTrue(report.fits, report.output)
        self.assertEqual([goal.declaration for goal in report.goals], list(PROOFS))
        self.assertIn(" 0 rejected, 2 with holes", report.output)
        self.assertEqual(checker.check_source(self.text).status, Status.REFUSED)  # open holes never count as a proof
        result = checker.check_source(self.filled())
        self.assertTrue(result.accepted, result.output)
        self.assertIn("2 declaration(s) admitted, 0 rejected, 0 with holes", result.output)


class HygieneTests(unittest.TestCase):
    def test_the_repository_is_clean(self) -> None:
        for name in OWN_FILES:
            self.assertEqual(list(hygiene_check.scan_text(name, (REPO_ROOT / name).read_text(encoding="utf-8"))), [])
        code, output = run_main(hygiene_check, [])
        self.assertEqual(code, 0, output)


if __name__ == "__main__":
    unittest.main()
