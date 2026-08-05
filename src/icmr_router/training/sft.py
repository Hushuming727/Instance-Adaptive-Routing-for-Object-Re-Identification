import argparse
import json
from pathlib import Path
from typing import Any

from icmr_router.config import OUTPUTS_DIR, require_file
from icmr_router.formats import conversation_value

DEFAULT_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"


def load_sft_dataset(json_path: str | Path) -> Any:
    from datasets import Dataset, Image as DatasetImage

    source = require_file(json_path)
    with source.open("r", encoding="utf-8") as stream:
        records = json.load(stream)
    if not isinstance(records, list) or not records:
        raise ValueError("SFT data must be a non-empty JSON list")
    rows = []
    for index, record in enumerate(records):
        if not isinstance(record, dict) or not isinstance(record.get("conversations"), list):
            raise ValueError(f"Invalid conversations at index {index}")
        image_value = record.get("image")
        if not isinstance(image_value, str):
            raise ValueError(f"Missing image at index {index}")
        image_path = require_file(image_value, source.parent)
        messages = []
        image_added = False
        for conversation in record["conversations"]:
            role_value = conversation.get("from")
            text = conversation_value(conversation.get("value", ""))
            if role_value == "human":
                content = []
                if not image_added:
                    content.append({"type": "image"})
                    image_added = True
                content.append({"type": "text", "text": text})
                messages.append({"role": "user", "content": content})
            elif role_value == "gpt":
                messages.append({"role": "assistant", "content": [{"type": "text", "text": text}]})
        if not image_added or not any(message["role"] == "assistant" for message in messages):
            raise ValueError(f"Incomplete conversation at index {index}")
        rows.append({"image": str(image_path), "messages": messages})
    return Dataset.from_list(rows).cast_column("image", DatasetImage())


def train(
    data_json: str | Path,
    output_dir: str | Path,
    model_name: str = DEFAULT_MODEL,
    epochs: float = 3.0,
    learning_rate: float = 2e-4,
    batch_size: int = 1,
    gradient_accumulation_steps: int = 8,
) -> None:
    import torch
    from peft import LoraConfig, TaskType
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from trl import SFTConfig, SFTTrainer

    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    use_fp16 = torch.cuda.is_available() and not use_bf16
    dtype = torch.bfloat16 if use_bf16 else torch.float16 if use_fp16 else torch.float32
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_name, dtype=dtype)
    processor = AutoProcessor.from_pretrained(model_name, padding_side="right")
    model.config.use_cache = False
    peft_config = LoraConfig(
        r=64,
        lora_alpha=128,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type=TaskType.CAUSAL_LM,
    )
    training_args = SFTConfig(
        output_dir=str(output),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=2,
        max_length=None,
        packing=False,
        remove_unused_columns=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=use_bf16,
        fp16=use_fp16,
        report_to="none",
    )
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=load_sft_dataset(data_json),
        processing_class=processor,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model(str(output))
    processor.save_pretrained(str(output))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the Qwen2.5-VL routing policy with SFT")
    parser.add_argument("--data-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR / "router_sft")
    parser.add_argument("--model-name", default=DEFAULT_MODEL)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    train(
        data_json=args.data_json,
        output_dir=args.output_dir,
        model_name=args.model_name,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
    )


if __name__ == "__main__":
    main()
