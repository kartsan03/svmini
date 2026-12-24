"""Qwen3.5 chat tokenization with exact assistant-only labels.

The chat template renders an assistant turn in one of two ways. Turns after the last user query
get a `<think>` block, earlier turns do not. Computing label positions from re-rendered prefixes
therefore drifts by the length of the empty think block on every earlier turn. Here the whole
conversation is rendered once and labels come from character offsets in that single string.

A conversation is only usable if every supervised span decodes back to the exact answer plus
`<|im_end|>`. Anything else raises: a silently shifted label is worse than a missing example.

An assistant message with `"supervise": false` is context without labels. The refused first attempt of an
error-and-repair conversation is one: the model must read it, and must not learn to write it.
"""
from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import json
from typing import Any
import unicodedata

from svmini.constants import DEFAULT_MAX_LENGTH

IGNORE_INDEX = -100
THINKING_MODES = ("none", "think", "auto")

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
ASSISTANT_HEADER = f"{IM_START}assistant\n"
EMPTY_THINK = "<think>\n\n</think>\n\n"
CONTROL_TOKENS = (IM_START, IM_END, "<|endoftext|>")

# Longer than any masked prompt prefix (header plus empty think block is 7 tokens).
_PROMPT_WINDOW = 16


class MaskingError(ValueError):
    """The conversation cannot be tokenized with provably correct labels."""


@dataclass(frozen=True)
class TokenizedConversation:
    input_ids: list[int]
    labels: list[int]
    assistant_spans: list[tuple[int, int]]  # token ranges [start, end) of supervised text


@dataclass(frozen=True)
class MaskVerificationResult:
    passed: bool
    assistant_turns: int
    verified_turns: int
    errors: tuple[str, ...]


@dataclass(frozen=True)
class AssistantTurn:
    message_index: int
    prompt: str  # masked text from <|im_start|> up to the first supervised character
    target: str  # supervised text, including the closing <|im_end|>
    supervised: bool = True  # False if the message says `"supervise": false`


def _text(content: Any) -> str:
    """Message content as the template renders it, for text-only conversations."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence):
        parts = []
        for part in content:
            if not isinstance(part, Mapping) or not isinstance(part.get("text"), str):
                raise MaskingError("only text content is supported")
            parts.append(part["text"])
        return "".join(parts)
    raise MaskingError(f"unsupported content type {type(content).__name__}")


def _strings(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield from _strings(key)
            yield from _strings(item)
    elif isinstance(value, Sequence):
        for item in value:
            yield from _strings(item)


def _reject_control_tokens(messages: Sequence[Mapping[str, Any]]) -> None:
    for index, message in enumerate(messages):
        for text in _strings(message):
            for token in CONTROL_TOKENS:
                if token in text:
                    raise MaskingError(f"message {index} contains the control token {token}")


def _last_query_index(messages: Sequence[Mapping[str, Any]]) -> int:
    for index in range(len(messages) - 1, -1, -1):
        if messages[index].get("role") == "user":
            text = _text(messages[index].get("content")).strip()
            if not (text.startswith("<tool_response>") and text.endswith("</tool_response>")):
                return index
    raise MaskingError("conversation has no user query")


def _split_reasoning(message: Mapping[str, Any]) -> tuple[str, str]:
    content = _text(message.get("content")).strip()
    reasoning = message.get("reasoning_content")
    if not isinstance(reasoning, str):
        reasoning = ""
        if "</think>" in content:
            reasoning = content.split("</think>")[0].rstrip("\n").split("<think>")[-1].lstrip("\n")
            content = content.split("</think>")[-1].lstrip("\n")
    return reasoning.strip(), content


def _render_tool_calls(message: Mapping[str, Any], content: str) -> str:
    rendered = []
    for index, call in enumerate(message.get("tool_calls") or ()):
        call = call.get("function", call)
        if index:
            rendered.append("\n")
        elif content.strip():
            rendered.append("\n\n")
        rendered.append(f"<tool_call>\n<function={call['name']}>\n")
        arguments = call.get("arguments", {})
        if not isinstance(arguments, Mapping):
            raise MaskingError("tool call arguments must be a mapping, not an encoded string")
        for name, value in arguments.items():
            if isinstance(value, (Mapping, list, tuple)):
                value = json.dumps(value, ensure_ascii=False)
            rendered.append(f"<parameter={name}>\n{value}\n</parameter>\n")
        rendered.append("</function>\n</tool_call>")
    return "".join(rendered)


def resolve_thinking_mode(messages: Sequence[Mapping[str, Any]], thinking_mode: str) -> str:
    if thinking_mode not in THINKING_MODES:
        raise ValueError(f"thinking_mode must be one of {THINKING_MODES}, got {thinking_mode!r}")
    if thinking_mode != "auto":
        return thinking_mode
    for message in messages:
        if message.get("role") == "assistant":
            reasoning = message.get("reasoning_content")
            if (isinstance(reasoning, str) and reasoning.strip()) or "</think>" in _text(message.get("content")):
                return "think"
    return "none"


def expected_assistant_turns(messages: Sequence[Mapping[str, Any]], thinking_mode: str) -> list[AssistantTurn]:
    """Expected prompt and target of every assistant turn, built from the messages alone.

    This mirrors the template instead of reading its output, so tokenization and verification
    both fail if the template and this module ever disagree.
    """
    mode = resolve_thinking_mode(messages, thinking_mode)
    last_query = _last_query_index(messages)
    turns = []
    for index, message in enumerate(messages):
        if message.get("role") != "assistant":
            continue
        reasoning, content = _split_reasoning(message)
        body = content + _render_tool_calls(message, content)
        prompt = ASSISTANT_HEADER
        if index > last_query:
            if mode == "think":
                prompt += "<think>\n"
                body = f"{reasoning}\n</think>\n\n{body}"
            elif reasoning:
                # Only an empty think block is part of the no-think prompt; real reasoning stays supervised.
                body = f"<think>\n{reasoning}\n</think>\n\n{body}"
            else:
                prompt += EMPTY_THINK
        turns.append(AssistantTurn(index, prompt, body + IM_END, message.get("supervise", True) is not False))
    if not any(turn.supervised for turn in turns):
        raise MaskingError("conversation has no supervised assistant turn")
    return turns


def _locate_targets(full_text: str, turns: Sequence[AssistantTurn]) -> list[tuple[int, int]]:
    """Character range of every target. Control tokens are banned in messages, so headers are unambiguous."""
    spans = []
    cursor = 0
    for turn in turns:
        header = full_text.find(ASSISTANT_HEADER, cursor)
        if header < 0 or not full_text.startswith(turn.prompt + turn.target + "\n", header):
            raise MaskingError(f"message {turn.message_index}: rendered text differs from the expected turn")
        start = header + len(turn.prompt)
        cursor = start + len(turn.target)
        spans.append((start, cursor))
    if full_text.find(ASSISTANT_HEADER, cursor) >= 0:
        raise MaskingError("rendered text has more assistant turns than the conversation")
    return spans


def _encode(tokenizer: Any, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    return list(encoded["input_ids"]), [tuple(pair) for pair in encoded["offset_mapping"]]


def _encode_with_cuts(tokenizer: Any, text: str, cuts: set[int]) -> tuple[list[int], list[tuple[int, int]]]:
    """Encode `text`, splitting it only at cuts that would otherwise fall inside a token.

    With empty reasoning, `<think>\\n` + `\\n</think>` would merge into one "\\n\\n" token. At
    inference the prompt ends after the first newline and the model emits the second one, so the
    training sequence needs two separate newline tokens there.
    """
    ids, offsets = _encode(tokenizer, text)
    inside = sorted(c for start, end in offsets for c in range(start + 1, end) if c in cuts)
    if not inside:
        return ids, offsets
    ids, offsets = [], []
    bounds = [0, *dict.fromkeys(inside), len(text)]
    for start, end in zip(bounds, bounds[1:]):
        part_ids, part_offsets = _encode(tokenizer, text[start:end])
        ids += part_ids
        offsets += [(a + start, b + start) for a, b in part_offsets]
    return ids, offsets


def tokenize_conversation(
    tokenizer: Any,
    messages: Sequence[Mapping[str, Any]],
    *,
    max_length: int = DEFAULT_MAX_LENGTH,
    thinking_mode: str = "none",
    verify: bool = True,
) -> TokenizedConversation | None:
    """Tokenize a conversation and label only assistant answers.

    Returns None if the conversation is longer than `max_length`. Proofs are never truncated.
    Raises MaskingError if labels cannot be placed exactly.
    """
    if not getattr(tokenizer, "is_fast", False):
        raise MaskingError("a fast tokenizer is required for offset mapping")
    _reject_control_tokens(messages)
    turns = expected_assistant_turns(messages, thinking_mode)
    full_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    char_spans = _locate_targets(full_text, turns)
    input_ids, offsets = _encode_with_cuts(tokenizer, full_text, {c for span in char_spans for c in span})
    if len(input_ids) > max_length:
        return None

    labels = [IGNORE_INDEX] * len(input_ids)
    starts = [start for start, _ in offsets]
    token_spans = []
    for turn, (char_start, char_end) in zip(turns, char_spans):
        if not turn.supervised:
            continue
        first, last = bisect_left(starts, char_start), bisect_left(starts, char_end)
        if (first and offsets[first - 1][1] > char_start) or offsets[last - 1][1] > char_end:
            raise MaskingError("a token crosses the boundary of a supervised span")
        labels[first:last] = input_ids[first:last]
        token_spans.append((first, last))

    if verify:
        result = verify_conversation_mask(tokenizer, messages, input_ids, labels, thinking_mode=thinking_mode)
        if not result.passed:
            raise MaskingError("; ".join(result.errors))
    return TokenizedConversation(input_ids, labels, token_spans)


def supervised_spans(labels: Sequence[int]) -> list[tuple[int, int]]:
    """Contiguous token ranges with labels."""
    spans = []
    start = None
    for index, label in enumerate(labels):
        if label != IGNORE_INDEX and start is None:
            start = index
        elif label == IGNORE_INDEX and start is not None:
            spans.append((start, index))
            start = None
    if start is not None:
        spans.append((start, len(labels)))
    return spans


def _shorten(text: str, limit: int = 60) -> str:
    return repr(text if len(text) <= 2 * limit else f"{text[:limit]} ... {text[-limit:]}")


def verify_conversation_mask(
    tokenizer: Any,
    messages: Sequence[Mapping[str, Any]],
    input_ids: Sequence[int],
    labels: Sequence[int],
    *,
    thinking_mode: str = "none",
) -> MaskVerificationResult:
    """Check that labels decode to exactly the expected answers, turn by turn."""

    def decode(ids: Sequence[int]) -> str:
        return tokenizer.decode(list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False)

    turns = [turn for turn in expected_assistant_turns(messages, thinking_mode) if turn.supervised]
    spans = supervised_spans(labels)
    errors = []
    if len(labels) != len(input_ids):
        errors.append(f"{len(labels)} labels for {len(input_ids)} tokens")
    if len(spans) != len(turns):
        errors.append(f"{len(spans)} supervised spans for {len(turns)} assistant turns")
    full_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    if decode(input_ids) != unicodedata.normalize("NFC", full_text):  # the tokenizer applies NFC
        errors.append("tokens do not decode to the rendered conversation")

    verified = 0
    for turn, (start, end) in zip(turns, spans):
        where = f"message {turn.message_index}"
        decoded = decode(input_ids[start:end])
        if list(labels[start:end]) != list(input_ids[start:end]):
            errors.append(f"{where}: labels differ from input tokens")
        elif decoded != turn.target:
            errors.append(f"{where}: supervised {_shorten(decoded)}, expected {_shorten(turn.target)}")
        elif not decode(input_ids[max(0, start - _PROMPT_WINDOW) : start]).endswith(turn.prompt):
            errors.append(f"{where}: supervised text does not follow the expected prompt")
        else:
            verified += 1
    return MaskVerificationResult(not errors and verified == len(turns), len(turns), verified, tuple(errors))


def build_length_bucketed_batches(
    examples: Sequence[TokenizedConversation],
    max_tokens_per_batch: int,
    max_batch_size: int,
    pad_token_id: int,
) -> list[dict[str, list[list[int]]]]:
    """Group examples of similar length into right-padded batches, longest first.

    Each row holds one conversation. Rows are never concatenated, because the recurrent DeltaNet
    state would carry over from one conversation into the next. `max_tokens_per_batch` counts padding.
    """
    if max_batch_size < 1:
        raise ValueError("max_batch_size must be at least 1")
    ordered = sorted(examples, key=lambda example: len(example.input_ids), reverse=True)
    if ordered and len(ordered[0].input_ids) > max_tokens_per_batch:
        raise ValueError(
            f"longest example has {len(ordered[0].input_ids)} tokens, over max_tokens_per_batch={max_tokens_per_batch}"
        )
    batches = []
    position = 0
    while position < len(ordered):
        width = len(ordered[position].input_ids)
        rows = ordered[position : position + min(max_batch_size, max_tokens_per_batch // width)]
        position += len(rows)
        batch: dict[str, list[list[int]]] = {"input_ids": [], "labels": [], "attention_mask": []}
        for row in rows:
            padding = width - len(row.input_ids)
            batch["input_ids"].append(row.input_ids + [pad_token_id] * padding)
            batch["labels"].append(row.labels + [IGNORE_INDEX] * padding)
            batch["attention_mask"].append([1] * len(row.input_ids) + [0] * padding)
        batches.append(batch)
    return batches
