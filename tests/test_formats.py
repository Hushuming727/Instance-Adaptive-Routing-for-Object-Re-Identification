from icmr_router.formats import (
    conversation_value,
    extract_reasoning_and_answer,
    extract_tool_id,
    has_valid_response_format,
    normalize_text,
)
from icmr_router.metrics import routing_score


class FixedVector:
    def __matmul__(self, other: object) -> float:
        return 1.0


class FixedEncoder:
    def encode(self, values: list[str], normalize_embeddings: bool) -> list[FixedVector]:
        return [FixedVector() for _ in values]


def test_extract_reasoning_and_answer() -> None:
    reasoning, answer = extract_reasoning_and_answer("<think>infrared vehicle</think><answer>Tool ID: 5</answer>")
    assert reasoning == "infrared vehicle"
    assert answer == "Tool ID: 5"


def test_invalid_legacy_think_tag_is_rejected() -> None:
    reasoning, _ = extract_reasoning_and_answer("think>wrongthink><answer>Tool 5</answer>")
    assert reasoning == ""


def test_extract_tool_id() -> None:
    assert extract_tool_id("Tool #8") == 8
    assert extract_tool_id("no tool") is None


def test_response_format() -> None:
    assert has_valid_response_format("<think>x</think>\n<answer>Tool 1</answer>")
    assert not has_valid_response_format("<answer>Tool 1</answer>")


def test_normalize_conversational_completion() -> None:
    value = [{"role": "assistant", "content": [{"type": "text", "text": "Tool 3"}]}]
    assert normalize_text(value) == "Tool 3"


def test_conversation_value_removes_image_marker() -> None:
    assert conversation_value("<image>\nWhich tool?") == "Which tool?"


def test_missing_tool_ids_are_not_correct() -> None:
    score = routing_score(
        "<think>x</think><answer>none</answer>",
        "<think>x</think><answer>none</answer>",
        model=FixedEncoder(),
    )
    assert score["tool_correct"] is False
