"""REGRESSION REFERENCE ONLY. This is the broken v1 label mask. Never use it for training.

v1 measured each assistant turn by re-rendering two conversation prefixes and subtracting their
token counts. The prefix before a turn ends with an empty think block, but the full conversation has
no such block on turns before the last user query. Labels on those turns start and end too late: they
miss the first tokens of the answer and include the start of the next message.
"""
from __future__ import annotations

from typing import Any


def legacy_v1_tokenize_conversation(
    tokenizer: Any, messages: list[dict[str, Any]], max_length: int = 6144
) -> tuple[list[int], list[int]] | None:
    def render(part: list[dict[str, Any]], add_generation_prompt: bool) -> str:
        return tokenizer.apply_chat_template(
            part, enable_thinking=False, tokenize=False, add_generation_prompt=add_generation_prompt
        )

    def count(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False))

    full_ids = tokenizer.encode(render(messages, False), add_special_tokens=False)
    if len(full_ids) > max_length or not full_ids:
        return None
    labels = [-100] * len(full_ids)
    for index, message in enumerate(messages):
        if message.get("role") != "assistant":
            continue
        start = count(render(messages[:index], True))
        end = min(count(render(messages[: index + 1], False)), len(full_ids))
        labels[start:end] = full_ids[start:end]
    if all(label == -100 for label in labels):
        return None
    return full_ids, labels
