import argparse
import json
from pathlib import Path
from typing import Any

from icmr_router.config import OUTPUTS_DIR, require_directory, require_file
from icmr_router.formats import has_valid_response_format, normalize_text
from icmr_router.metrics import routing_score

DEFAULT_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
SYSTEM_PROMPT = (
    "Select the best re-identification tool for the image. Return the reasoning and tool selection as "
    "<think>...</think><answer>Tool ID: ...</answer>."
)


def load_grpo_dataset(json_path: str | Path, max_image_size: int = 1024) -> Any:
    from datasets import Dataset, Image as DatasetImage
    from PIL import Image

    source = require_file(json_path)
    with source.open("r", encoding="utf-8") as stream:
        records = json.load(stream)
    if not isinstance(records, list) or not records:
        raise ValueError("GRPO data must be a non-empty JSON list")
    rows = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"Invalid record at index {index}")
        image_value = record.get("image")
        problem = normalize_text(record.get("problem")).strip()
        solution = normalize_text(record.get("solution")).strip()
        if not isinstance(image_value, str) or not problem or not solution:
            raise ValueError(f"GRPO record {index} requires image, problem, and solution")
        if not has_valid_response_format(solution):
            raise ValueError(f"GRPO solution {index} must contain think and answer tags")
        image_path = require_file(image_value, source.parent)
        with Image.open(image_path) as image:
            width, height = image.size
        if width > max_image_size or height > max_image_size:
            continue
        rows.append(
            {
                "image": str(image_path),
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": problem},
                ],
                "solution": solution,
            }
        )
    if not rows:
        raise ValueError("No GRPO samples remain after image validation")
    return Dataset.from_list(rows).cast_column("image", DatasetImage())


def grpo_reward(completions: list[Any], solution: list[Any] | None = None, solutions: list[Any] | None = None, **_: Any) -> list[float]:
    targets = solution if solution is not None else solutions
    if targets is None:
        raise ValueError("Reward targets are missing")
    rewards = []
    for completion, target in zip(completions, targets, strict=True):
        try:
            rewards.append(float(routing_score(completion, target)["reward"]))
        except Exception:
            rewards.append(-1.0)
    return rewards


def train(
    data_json: str | Path,
    sft_adapter: str | Path,
    output_dir: str | Path,
    model_name: str = DEFAULT_MODEL,
    epochs: float = 1.0,
    learning_rate: float = 2e-5,
    batch_size: int = 1,
    gradient_accumulation_steps: int = 8,
    num_generations: int = 2,
) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from trl import GRPOConfig, GRPOTrainer

    adapter = require_directory(sft_adapter)
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    use_fp16 = torch.cuda.is_available() and not use_bf16
    dtype = torch.bfloat16 if use_bf16 else torch.float16 if use_fp16 else torch.float32
    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_name, dtype=dtype)
    model = PeftModel.from_pretrained(base_model, str(adapter), is_trainable=True)
    processor = AutoProcessor.from_pretrained(str(adapter), padding_side="left")
    model.config.use_cache = False
    training_args = GRPOConfig(
        output_dir=str(output),
        num_train_epochs=epochs,
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        num_generations=num_generations,
        max_completion_length=256,
        logging_steps=1,
        save_strategy="epoch",
        save_total_limit=2,
        gradient_checkpointing=True,
        bf16=use_bf16,
        fp16=use_fp16,
        report_to="none",
        log_completions=True,
    )
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=grpo_reward,
        args=training_args,
        train_dataset=load_grpo_dataset(data_json),
        processing_class=processor,
    )
    trainer.train()
    trainer.save_model(str(output))
    processor.save_pretrained(str(output))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Refine the Qwen2.5-VL routing policy with GRPO")
    parser.add_argument("--data-json", type=Path, required=True)
    parser.add_argument("--sft-adapter", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR / "router_grpo")
    parser.add_argument("--model-name", default=DEFAULT_MODEL)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--num-generations", type=int, default=2)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    train(
        data_json=args.data_json,
        sft_adapter=args.sft_adapter,
        output_dir=args.output_dir,
        model_name=args.model_name,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_generations=args.num_generations,
    )


if __name__ == "__main__":
    main()
