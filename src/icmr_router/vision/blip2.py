import argparse
from pathlib import Path
from typing import Any

DEFAULT_QUESTIONS = (
    "Is the lighting sufficient or low-light?",
    "What is the main subject?",
    "Is the scene captured during the day or at night?",
    "Is the viewpoint frontal, ground-level, or top-down?",
    "Is the target occluded?",
    "Is the modality RGB, infrared, text, or sketch?",
)


class Blip2KeywordExtractor:
    def __init__(
        self,
        model_name: str = "blip2_t5",
        model_type: str = "pretrain_flant5xl",
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.model_type = model_type
        self.device_name = device
        self.model: Any | None = None
        self.visual_processors: Any | None = None
        self.device: Any | None = None

    def load(self) -> None:
        if self.model is not None:
            return
        import torch
        from lavis.models import load_model_and_preprocess

        selected_device = self.device_name or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(selected_device)
        self.model, self.visual_processors, _ = load_model_and_preprocess(
            name=self.model_name,
            model_type=self.model_type,
            is_eval=True,
            device=self.device,
        )

    def prepare_image(self, image_path: str | Path) -> Any:
        from PIL import Image

        self.load()
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        return self.visual_processors["eval"](image).unsqueeze(0).to(self.device)

    def ask(self, image_tensor: Any, question: str) -> str:
        self.load()
        result = self.model.generate({"image": image_tensor, "prompt": f"Question: {question} Answer:"})
        if isinstance(result, (list, tuple)):
            return " ".join(str(item) for item in result).strip()
        return str(result).strip()

    def extract(self, image_path: str | Path, questions: tuple[str, ...] = DEFAULT_QUESTIONS) -> str:
        image_tensor = self.prepare_image(image_path)
        pairs = [f"Q: {question}\nA: {self.ask(image_tensor, question)}" for question in questions]
        return "\n".join(pairs)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract routing attributes from an image with BLIP-2")
    parser.add_argument("image", type=Path)
    parser.add_argument("--model-name", default="blip2_t5")
    parser.add_argument("--model-type", default="pretrain_flant5xl")
    parser.add_argument("--device")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    extractor = Blip2KeywordExtractor(args.model_name, args.model_type, args.device)
    print(extractor.extract(args.image))


if __name__ == "__main__":
    main()
