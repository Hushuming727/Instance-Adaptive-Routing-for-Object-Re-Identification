import argparse
import json
from pathlib import Path
from typing import Any

from icmr_router.config import OUTPUTS_DIR, require_directory, require_file
from icmr_router.formats import conversation_value
from icmr_router.metrics import get_semantic_model, routing_score

DEFAULT_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"


def load_model(adapter_path: str | Path, model_name: str = DEFAULT_MODEL) -> tuple[Any, Any]:
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    adapter = require_directory(adapter_path)
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    use_fp16 = torch.cuda.is_available() and not use_bf16
    dtype = torch.bfloat16 if use_bf16 else torch.float16 if use_fp16 else torch.float32
    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_name, dtype=dtype, device_map="auto")
    model = PeftModel.from_pretrained(base_model, str(adapter))
    processor = AutoProcessor.from_pretrained(str(adapter), padding_side="left")
    model.eval()
    return model, processor


def generate_response(
    model: Any,
    processor: Any,
    image_path: str | Path,
    question: str,
    max_new_tokens: int = 256,
) -> str:
    import torch
    from PIL import Image

    image_file = require_file(image_path)
    with Image.open(image_file) as source:
        image = source.convert("RGB")
    messages = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": question}],
        }
    ]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt], images=[image], return_tensors="pt").to(model.device)
    with torch.inference_mode():
        outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    generated_ids = outputs[:, inputs["input_ids"].shape[1] :]
    return processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()


def read_test_records(json_path: str | Path) -> tuple[Path, list[dict[str, Any]]]:
    source = require_file(json_path)
    with source.open("r", encoding="utf-8") as stream:
        records = json.load(stream)
    if not isinstance(records, list) or not records:
        raise ValueError("Evaluation data must be a non-empty JSON list")
    return source, records


def extract_turns(record: dict[str, Any], index: int) -> tuple[str, str]:
    conversations = record.get("conversations")
    if not isinstance(conversations, list):
        raise ValueError(f"Missing conversations at index {index}")
    question = ""
    target = ""
    for message in conversations:
        if message.get("from") == "human" and not question:
            question = conversation_value(message.get("value", ""))
        if message.get("from") == "gpt" and not target:
            target = conversation_value(message.get("value", ""))
    if not question or not target:
        raise ValueError(f"Missing question or target at index {index}")
    return question, target


def evaluate(
    model: Any,
    processor: Any,
    test_json: str | Path,
    errors_json: str | Path,
    failures_json: str | Path,
    semantic_model_name: str = "paraphrase-multilingual-MiniLM-L12-v2",
    max_new_tokens: int = 256,
) -> dict[str, Any]:
    source, records = read_test_records(test_json)
    errors_path = Path(errors_json).expanduser().resolve()
    failures_path = Path(failures_json).expanduser().resolve()
    errors_path.parent.mkdir(parents=True, exist_ok=True)
    failures_path.parent.mkdir(parents=True, exist_ok=True)
    semantic_model = get_semantic_model(semantic_model_name)
    errors = []
    failures = []
    semantic_scores = []
    correct_tools = 0
    for index, record in enumerate(records):
        try:
            image_value = record.get("image")
            if not isinstance(image_value, str):
                raise ValueError("Missing image")
            image_path = require_file(image_value, source.parent)
            question, target = extract_turns(record, index)
            prediction = generate_response(model, processor, image_path, question, max_new_tokens)
            if not prediction:
                raise ValueError("Empty model response")
            score = routing_score(prediction, target, model=semantic_model)
            semantic_scores.append(float(score["semantic_similarity"]))
            correct_tools += int(bool(score["tool_correct"]))
            if not score["tool_correct"]:
                errors.append(
                    {
                        "index": index,
                        "image": str(image_path),
                        "question": question,
                        "target": target,
                        "prediction": prediction,
                        "metrics": score,
                    }
                )
        except Exception as error:
            failures.append({"index": index, "image": record.get("image", ""), "error": str(error)})
    with errors_path.open("w", encoding="utf-8") as stream:
        json.dump(errors, stream, ensure_ascii=False, indent=2)
    with failures_path.open("w", encoding="utf-8") as stream:
        json.dump(failures, stream, ensure_ascii=False, indent=2)
    processed = len(semantic_scores)
    return {
        "total": len(records),
        "processed": processed,
        "failures": len(failures),
        "average_semantic_similarity": sum(semantic_scores) / processed if processed else 0.0,
        "tool_selection_accuracy": correct_tools / processed if processed else 0.0,
        "tool_correct": correct_tools,
        "tool_errors": len(errors),
        "errors_json": str(errors_path),
        "failures_json": str(failures_path),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a Qwen2.5-VL routing adapter")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--test-json", type=Path, required=True)
    parser.add_argument("--model-name", default=DEFAULT_MODEL)
    parser.add_argument("--errors-json", type=Path, default=OUTPUTS_DIR / "evaluation" / "tool_errors.json")
    parser.add_argument("--failures-json", type=Path, default=OUTPUTS_DIR / "evaluation" / "failures.json")
    parser.add_argument("--semantic-model", default="paraphrase-multilingual-MiniLM-L12-v2")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    model, processor = load_model(args.adapter, args.model_name)
    metrics = evaluate(
        model=model,
        processor=processor,
        test_json=args.test_json,
        errors_json=args.errors_json,
        failures_json=args.failures_json,
        semantic_model_name=args.semantic_model,
        max_new_tokens=args.max_new_tokens,
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
