import re
from collections.abc import Mapping, Sequence
from typing import Any

THINK_PATTERN = re.compile(r"<think>\s*(.*?)\s*</think>", re.DOTALL | re.IGNORECASE)
ANSWER_PATTERN = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)
FULL_PATTERN = re.compile(
    r"^\s*<think>\s*.+?\s*</think>\s*<answer>\s*.+?\s*</answer>\s*$",
    re.DOTALL | re.IGNORECASE,
)
TOOL_PATTERN = re.compile(r"\btool(?:\s*id)?\s*(?:#|:|-)?\s*(\d+)\b", re.IGNORECASE)
NUMBER_PATTERN = re.compile(r"\b(\d+)\b")


def normalize_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        if "content" in value:
            return normalize_text(value["content"])
        if "text" in value:
            return normalize_text(value["text"])
        return ""
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return " ".join(part for item in value if (part := normalize_text(item))).strip()
    return str(value) if value is not None else ""


def extract_reasoning_and_answer(value: Any) -> tuple[str, str]:
    text = normalize_text(value)
    think_match = THINK_PATTERN.search(text)
    answer_match = ANSWER_PATTERN.search(text)
    reasoning = think_match.group(1).strip() if think_match else ""
    answer = answer_match.group(1).strip() if answer_match else ""
    return reasoning, answer


def extract_tool_id(value: Any) -> int | None:
    text = normalize_text(value)
    match = TOOL_PATTERN.search(text) or NUMBER_PATTERN.search(text)
    return int(match.group(1)) if match else None


def has_valid_response_format(value: Any) -> bool:
    return bool(FULL_PATTERN.fullmatch(normalize_text(value)))


def conversation_value(value: Any) -> str:
    if isinstance(value, str):
        return value.replace("<image>", "").strip()
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return " ".join(normalize_text(item) for item in value if item != "<image>").strip()
    return normalize_text(value).strip()
