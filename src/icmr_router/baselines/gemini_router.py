import argparse
import base64
import json
import mimetypes
import re
from pathlib import Path
from typing import Any

from icmr_router.config import require_file
from icmr_router.routing.catalog import catalog_prompt, tool_names


def image_data_url(image_path: str | Path) -> str:
    path = require_file(image_path)
    mime_type = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def parse_selection(value: Any) -> str:
    text = str(value).strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1)
    payload = json.loads(text)
    name = payload.get("tool_name")
    if name not in tool_names() and name != "none":
        raise ValueError(f"Unknown tool name: {name}")
    return name


def select_tool(image_path: str | Path, task: str, model: str = "gemini-2.5-pro") -> str:
    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_google_genai import ChatGoogleGenerativeAI

    allowed = (*tool_names(), "none")
    system = (
        f"Select exactly one tool from {allowed}. Return only JSON in the form "
        '{"tool_name":"selected_name"}.\n' + catalog_prompt()
    )
    messages = [
        SystemMessage(content=system),
        HumanMessage(
            content=[
                {"type": "text", "text": task},
                {"type": "image_url", "image_url": {"url": image_data_url(image_path)}},
            ]
        ),
    ]
    response = ChatGoogleGenerativeAI(model=model, temperature=0).invoke(messages)
    return parse_selection(response.content)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Route an image with the Gemini baseline")
    parser.add_argument("image", type=Path)
    parser.add_argument("task")
    parser.add_argument("--model", default="gemini-2.5-pro")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    print(json.dumps({"tool_name": select_tool(args.image, args.task, args.model)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
