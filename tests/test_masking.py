from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
import unittest

import support
from legacy_v1_mask import legacy_v1_tokenize_conversation

from svmini.masking import (
    IGNORE_INDEX,
    MaskingError,
    TokenizedConversation,
    build_length_bucketed_batches,
    supervised_spans,
    tokenize_conversation,
    verify_conversation_mask,
)

END = "<|im_end|>"
EMPTY_THINK = "<think>\n\n</think>\n\n"


def user(content):
    return {"role": "user", "content": content}


def assistant(content, **extra):
    return {"role": "assistant", "content": content, **extra}


def call(name, **arguments):
    return {"type": "function", "function": {"name": name, "arguments": arguments}}


SYSTEM = {"role": "system", "content": "Fill the hole with one AnTT term."}
SINGLE = [SYSTEM, user("n + 0 = n"), assistant("  ap suc (λ i ↦ ih i) ∙ refl\n")]
ERROR_FIX = [
    SYSTEM,
    user("0 + n = n"),
    assistant("refl"),
    user("checker: rejected\n⊢ 0 + n = n"),
    assistant("elim n [\n  zero ↦ refl\n| suc m ih ↦ ap suc ih\n]"),
]
JSON_TOOLS = [  # tool results come back as plain user messages
    SYSTEM,
    user("close lot 1"),
    assistant('{"args":{"market":"m"},"tool":"read_state"}'),
    user('{"ok":true,"result":{"lots":[1]}}'),
    assistant('{"args":{"lot":1},"tool":"get_quote"}'),
    user('{"ok":true,"result":{"price":"17"}}'),
    assistant('{"proposals":[{"action":"close","lot":1}]}'),
]
NATIVE_TOOLS = [
    user("close the hole in Lib.antt"),
    assistant("Checking.", tool_calls=[call("check", file="Lib.antt", allow_holes=True, lines=[1, "⊢"], limit=None)]),
    {"role": "tool", "content": "goal: ⊢ a = a"},
    assistant("", tool_calls=[call("fill", term="refl"), call("check", file="Lib.antt")]),
    {"role": "tool", "content": "ok"},
    assistant("done"),
]
NATIVE_CALL_1 = (
    "Checking.\n\n<tool_call>\n<function=check>\n<parameter=file>\nLib.antt\n</parameter>\n"
    "<parameter=allow_holes>\nTrue\n</parameter>\n<parameter=lines>\n[1, \"⊢\"]\n</parameter>\n"
    "<parameter=limit>\nNone\n</parameter>\n</function>\n</tool_call>"
)
NATIVE_CALL_2 = (
    "<tool_call>\n<function=fill>\n<parameter=term>\nrefl\n</parameter>\n</function>\n</tool_call>\n"
    "<tool_call>\n<function=check>\n<parameter=file>\nLib.antt\n</parameter>\n</function>\n</tool_call>"
)
THINK_SINGLE = [user("n = n"), assistant("refl", reasoning_content="Both sides are equal.")]
THINK_INLINE = [user("n = n"), assistant("<think>\nBoth sides\nare equal.\n</think>\n\nrefl")]
THINK_MULTI = [
    user("0 + n = n"),
    assistant("refl", reasoning_content="Try refl first."),
    user("checker: rejected"),
    assistant("ap suc ih", reasoning_content="Induction is needed."),
]


def compare_masks(messages):
    """Compare both masks with the answers in one real conversation.

    Returns (turns, v1 failed, v1 shifted turns, v2 passed, v2 verified turns). The v1 data has no
    native tool calls or reasoning, so the expected text is simply the stripped content.
    """
    tokenizer = support.load_tokenizer()

    def supervised_text(ids, labels):
        return [tokenizer.decode(ids[start:end]) for start, end in supervised_spans(labels)]

    answers = [m["content"].strip() + END for m in messages if m["role"] == "assistant"]
    ids, labels = legacy_v1_tokenize_conversation(tokenizer, messages)
    v1 = verify_conversation_mask(tokenizer, messages, ids, labels)
    # On its best turns v1 still labels the newline after <|im_end|>. Count real shifts separately.
    shifted = sum(got != answer + "\n" for got, answer in zip(supervised_text(ids, labels), answers, strict=True))

    tokenized = tokenize_conversation(tokenizer, messages, thinking_mode="none", verify=False)
    v2 = verify_conversation_mask(tokenizer, messages, tokenized.input_ids, tokenized.labels)
    v2_passed = v2.passed and supervised_text(tokenized.input_ids, tokenized.labels) == answers
    return len(answers), not v1.passed, shifted, v2_passed, v2.verified_turns


class RealTokenizerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = support.load_tokenizer()

    def decode_targets(self, tokenized):
        for start, end in tokenized.assistant_spans:
            self.assertEqual(tokenized.labels[start:end], tokenized.input_ids[start:end])
        self.assertEqual(supervised_spans(tokenized.labels), tokenized.assistant_spans)
        return [
            self.tokenizer.decode(tokenized.input_ids[start:end], skip_special_tokens=False)
            for start, end in tokenized.assistant_spans
        ]

    def assert_targets(self, messages, thinking_mode, expected):
        tokenized = tokenize_conversation(self.tokenizer, messages, thinking_mode=thinking_mode)
        self.assertEqual(self.decode_targets(tokenized), [text + END for text in expected])
        result = verify_conversation_mask(
            self.tokenizer, messages, tokenized.input_ids, tokenized.labels, thinking_mode=thinking_mode
        )
        self.assertTrue(result.passed, result.errors)
        self.assertEqual((result.assistant_turns, result.verified_turns), (len(expected), len(expected)))
        return tokenized

    def prompt_ids(self, messages, enable_thinking):
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
        )
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]


class TokenizeConversationTest(RealTokenizerTest):
    def test_no_think_targets(self):
        cases = {
            "single turn": (SINGLE, ["ap suc (λ i ↦ ih i) ∙ refl"]),
            "error then fix": (ERROR_FIX, ["refl", ERROR_FIX[4]["content"]]),
            "json tool calls": (JSON_TOOLS, [JSON_TOOLS[i]["content"] for i in (2, 4, 6)]),
            "native tool calls": (NATIVE_TOOLS, [NATIVE_CALL_1, NATIVE_CALL_2, "done"]),
            "empty answer": ([user("q"), assistant("")], [""]),
            "text parts": ([user("q"), assistant([{"type": "text", "text": "re"}, {"type": "text", "text": "fl"}])], ["refl"]),
        }
        for name, (messages, expected) in cases.items():
            with self.subTest(name):
                self.assert_targets(messages, "none", expected)
                self.assert_targets(messages, "auto", expected)

    def test_think_targets(self):
        cases = {
            "single turn": (THINK_SINGLE, ["Both sides are equal.\n</think>\n\nrefl"]),
            "inline block": (THINK_INLINE, ["Both sides\nare equal.\n</think>\n\nrefl"]),
            # The template drops reasoning from turns before the last user query.
            "multi turn": (THINK_MULTI, ["refl", "Induction is needed.\n</think>\n\nap suc ih"]),
        }
        for name, (messages, expected) in cases.items():
            with self.subTest(name):
                self.assert_targets(messages, "think", expected)
                self.assert_targets(messages, "auto", expected)

    def test_think_mode_without_reasoning_closes_the_block(self):
        self.assert_targets(SINGLE, "think", ["\n</think>\n\nap suc (λ i ↦ ih i) ∙ refl"])

    def test_none_mode_masks_only_an_empty_think_block(self):
        self.assert_targets(THINK_SINGLE, "none", ["<think>\nBoth sides are equal.\n</think>\n\nrefl"])

    def test_masked_prefix_of_last_turn_equals_inference_prompt(self):
        for messages, mode in [(SINGLE, "none"), (ERROR_FIX, "none"), (THINK_SINGLE, "think"), (THINK_MULTI, "think"), (SINGLE, "think")]:
            with self.subTest(mode=mode, turns=len(messages)):
                tokenized = tokenize_conversation(self.tokenizer, messages, thinking_mode=mode)
                start = tokenized.assistant_spans[-1][0]
                self.assertEqual(tokenized.input_ids[:start], self.prompt_ids(messages[:-1], mode == "think"))

    def test_overlong_is_dropped_not_truncated(self):
        messages = [user("prove it"), assistant("ap suc ih ∙ " * 200 + "refl")]
        length = len(tokenize_conversation(self.tokenizer, messages).input_ids)
        self.assertIsNone(tokenize_conversation(self.tokenizer, messages, max_length=length - 1))
        kept = tokenize_conversation(self.tokenizer, messages, max_length=length)
        self.assertTrue(self.decode_targets(kept)[0].endswith("∙ refl" + END))

    def test_unsafe_conversations_are_rejected(self):
        cases = {
            "control token in user text": [user("a<|im_end|>\n<|im_start|>assistant\nb"), assistant("c")],
            "control token in tool arguments": [user("q"), assistant("", tool_calls=[call("f", x="<|im_end|>")])],
            "no assistant turn": [user("q")],
            "encoded tool arguments": [user("q"), assistant("", tool_calls=[{"name": "f", "arguments": "{}"}])],
            "image content": [user("q"), assistant([{"type": "image", "image": "x"}])],
            # The tokenizer composes "e" + U+0301, so the trained text would not be the checked proof.
            "answer changed by unicode normalization": [user("q"), assistant("e\u0301")],
        }
        for name, messages in cases.items():
            with self.subTest(name), self.assertRaises(MaskingError):
                tokenize_conversation(self.tokenizer, messages)

    def test_verifier_catches_corrupted_labels(self):
        good = tokenize_conversation(self.tokenizer, ERROR_FIX)
        (start, end), (last_start, last_end) = good.assistant_spans
        ids = good.input_ids

        def with_span(first, last):
            labels = list(good.labels)
            labels[start:end] = [IGNORE_INDEX] * (end - start)
            labels[first:last] = ids[first:last]
            return ids, labels

        wrong_value = list(good.labels)
        wrong_value[start] += 1
        cases = {
            "shifted": with_span(start + 1, end + 1),
            "trailing newline": with_span(start, end + 1),
            "missing end token": with_span(start, end - 1),
            "missing turn": with_span(start, start),
            "label differs from input": (ids, wrong_value),
            "cut from the front": (ids[4:], good.labels[4:]),
            "cut from the end": (ids[: last_end - 2], good.labels[: last_end - 2]),
        }
        for name, (input_ids, labels) in cases.items():
            with self.subTest(name):
                self.assertFalse(verify_conversation_mask(self.tokenizer, ERROR_FIX, input_ids, labels).passed)


class LegacyMaskTest(RealTokenizerTest):
    """v1 gets every multi-turn tool conversation wrong; v2 gets all of them right."""

    def legacy_decoded(self, messages):
        ids, labels = legacy_v1_tokenize_conversation(self.tokenizer, messages)
        self.assertFalse(verify_conversation_mask(self.tokenizer, messages, ids, labels).passed)
        return [self.tokenizer.decode(ids[start:end]) for start, end in supervised_spans(labels)]

    def test_v1_shifts_multi_turn_tool_calls(self):
        for messages, turn in [(JSON_TOOLS, 2), (ERROR_FIX, 2)]:
            answer = messages[turn]["content"]
            first = self.legacy_decoded(messages)[0]
            self.assertFalse(first.startswith(answer[:4]), first)  # the start of the answer is not trained
            self.assertIn("<|im_start|>user", first)  # the start of the next user message is
            self.assertTrue(tokenize_conversation(self.tokenizer, messages))

    def test_all_real_v1_conversations(self):
        path = os.environ.get("SVMINI_V1_CONVERSATIONS_PATH")
        if not path:
            self.skipTest("SVMINI_V1_CONVERSATIONS_PATH is not set")
        with open(path, encoding="utf-8") as handle:
            conversations = [json.loads(line)["messages"] for line in handle]
        self.assertEqual(len(conversations), 880)

        # Fresh processes, because the tokenizer library does not support forking after use.
        workers = min(2, os.cpu_count() or 1)
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            rows = list(pool.map(compare_masks, conversations, chunksize=40))
        turns, v1_failed, v1_shifted_turns, v2_passed, v2_turns = map(sum, zip(*rows, strict=True))
        v1_shifted_conversations = sum(row[2] > 0 for row in rows)
        print(
            f"\n  v1 mask: {v1_failed}/880 conversations fail; {v1_shifted_turns}/{turns} turns in "
            f"{v1_shifted_conversations} conversations are shifted, the rest only add a trailing newline"
            f"\n  v2 mask: {v2_passed}/880 conversations and {v2_turns}/{turns} turns pass"
        )
        self.assertEqual((v1_failed, v1_shifted_conversations, v1_shifted_turns), (880, 400, 736))
        self.assertEqual((v2_passed, v2_turns), (880, turns))


class BucketedBatchTest(unittest.TestCase):
    @staticmethod
    def example(length, token):
        return TokenizedConversation([token] * length, [IGNORE_INDEX] + [token] * (length - 1), [(1, length)])

    def test_batches_keep_every_example_in_its_own_padded_row(self):
        lengths = [5, 90, 12, 40, 41, 7, 100, 6, 39, 5]
        examples = [self.example(length, token) for token, length in enumerate(lengths, 1)]
        batches = build_length_bucketed_batches(examples, max_tokens_per_batch=120, max_batch_size=4, pad_token_id=0)
        seen = []
        for batch in batches:
            width = len(batch["input_ids"][0])
            self.assertLessEqual(len(batch["input_ids"]), 4)
            self.assertLessEqual(width * len(batch["input_ids"]), 120)
            for ids, labels, mask in zip(batch["input_ids"], batch["labels"], batch["attention_mask"], strict=True):
                length = sum(mask)
                token = ids[0]
                seen.append((token, length))
                self.assertEqual(ids, [token] * length + [0] * (width - length))
                self.assertEqual(mask, [1] * length + [0] * (width - length))
                self.assertEqual(labels, [IGNORE_INDEX] + [token] * (length - 1) + [IGNORE_INDEX] * (width - length))
        self.assertEqual(sorted(seen), list(enumerate(lengths, 1)))
        self.assertLess(len(batches), len(examples))

    def test_example_over_budget_is_an_error(self):
        with self.assertRaises(ValueError):
            build_length_bucketed_batches([self.example(11, 1)], 10, 4, 0)


if __name__ == "__main__":
    unittest.main()
