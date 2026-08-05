import argparse
from pathlib import Path
from typing import Any

from icmr_router.config import require_directory, require_file


class LlavaRunner:
    def __init__(self, model_path: str | Path, model_name: str = "llava-v1.5-13b", device: str = "cuda") -> None:
        self.model_path = require_directory(model_path)
        self.model_name = model_name
        self.device = device
        self.tokenizer: Any | None = None
        self.model: Any | None = None
        self.image_processor: Any | None = None

    def load(self) -> None:
        if self.model is not None:
            return
        from llava.model.builder import load_pretrained_model
        from llava.utils import disable_torch_init

        disable_torch_init()
        self.tokenizer, self.model, self.image_processor, _ = load_pretrained_model(
            str(self.model_path),
            model_base=None,
            model_name=self.model_name,
            device_map=self.device,
        )

    def generate(
        self,
        image_path: str | Path,
        prompt: str,
        temperature: float = 0.2,
        top_p: float = 1.0,
        max_new_tokens: int = 512,
    ) -> str:
        import torch
        from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
        from llava.conversation import SeparatorStyle, conv_templates
        from llava.mm_utils import tokenizer_image_token
        from PIL import Image

        self.load()
        path = require_file(image_path)
        with Image.open(path) as source:
            image = source.convert("RGB")
        image_tensor = self.image_processor.preprocess(image, return_tensors="pt")["pixel_values"]
        image_tensor = image_tensor.to(device=self.model.device, dtype=self.model.dtype)
        conversation = conv_templates["llava_v1"].copy()
        conversation.append_message(conversation.roles[0], f"{DEFAULT_IMAGE_TOKEN}\n{prompt}")
        conversation.append_message(conversation.roles[1], None)
        rendered_prompt = conversation.get_prompt()
        input_ids = tokenizer_image_token(
            rendered_prompt,
            self.tokenizer,
            IMAGE_TOKEN_INDEX,
            return_tensors="pt",
        ).unsqueeze(0).to(self.model.device)
        with torch.inference_mode():
            output_ids = self.model.generate(
                inputs=input_ids,
                images=image_tensor,
                do_sample=temperature > 0,
                temperature=temperature if temperature > 0 else None,
                top_p=top_p,
                max_new_tokens=max_new_tokens,
                use_cache=True,
            )
        generated_ids = output_ids[:, input_ids.shape[1] :]
        text = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        stop = conversation.sep if conversation.sep_style != SeparatorStyle.TWO else conversation.sep2
        return text.removesuffix(stop).strip()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the local LLaVA baseline")
    parser.add_argument("image", type=Path)
    parser.add_argument("prompt")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--model-name", default="llava-v1.5-13b")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    runner = LlavaRunner(args.model_path, args.model_name, args.device)
    print(runner.generate(args.image, args.prompt, max_new_tokens=args.max_new_tokens))


if __name__ == "__main__":
    main()
