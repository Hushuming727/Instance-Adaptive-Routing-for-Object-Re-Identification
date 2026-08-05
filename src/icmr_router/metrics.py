from typing import Any

from icmr_router.formats import extract_reasoning_and_answer, extract_tool_id, has_valid_response_format

_SEMANTIC_MODELS: dict[str, Any] = {}


def get_semantic_model(model_name: str) -> Any:
    if model_name not in _SEMANTIC_MODELS:
        from sentence_transformers import SentenceTransformer

        _SEMANTIC_MODELS[model_name] = SentenceTransformer(model_name)
    return _SEMANTIC_MODELS[model_name]


def semantic_similarity(
    predicted: str,
    expected: str,
    model_name: str = "paraphrase-multilingual-MiniLM-L12-v2",
    model: Any | None = None,
) -> float:
    if not predicted or not expected:
        return 0.0
    encoder = model or get_semantic_model(model_name)
    vectors = encoder.encode([predicted, expected], normalize_embeddings=True)
    score = float(vectors[0] @ vectors[1])
    return max(0.0, min(1.0, (score + 1.0) / 2.0))


def routing_score(prediction: Any, target: Any, model: Any | None = None) -> dict[str, float | bool | int | None]:
    predicted_reasoning, predicted_answer = extract_reasoning_and_answer(prediction)
    target_reasoning, target_answer = extract_reasoning_and_answer(target)
    predicted_tool = extract_tool_id(predicted_answer)
    target_tool = extract_tool_id(target_answer)
    tool_correct = predicted_tool is not None and target_tool is not None and predicted_tool == target_tool
    similarity = semantic_similarity(predicted_reasoning, target_reasoning, model=model)
    format_score = 1.0 if has_valid_response_format(prediction) else 0.0
    reward = 0.2 * format_score + 0.8 * (0.3 * similarity + 0.7 * float(tool_correct))
    return {
        "semantic_similarity": similarity,
        "tool_correct": tool_correct,
        "predicted_tool": predicted_tool,
        "target_tool": target_tool,
        "format_score": format_score,
        "reward": reward,
    }
