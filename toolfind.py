from __future__ import annotations
from typing import Dict, Any
import os, io, json, base64, textwrap, re
from dataclasses import dataclass
from PIL import Image
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
# -----------------------------
# 0) 输入与加载
# -----------------------------
class ImageInput(BaseModel):
    image_path: str = Field(description="Local file path to the image")

def load_pil_image(data: ImageInput) -> Image.Image:
    """从本地路径加载图像（不转换为 RGB）"""
    if not os.path.exists(data.image_path):
        raise FileNotFoundError(f"Image file not found: {data.image_path}")
    try:
        return Image.open(data.image_path)
    except Exception as e:
        raise ValueError(f"Failed to open image: {e}")

def _image_path_to_data_url(path: str) -> str:
    """将本地图片编码为 data URL,供多模态消息使用。默认按 jpeg 发送，必要时可自行判断 MIME。"""
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"

# -----------------------------
# 1) 工具实现（在 runner 中填你的业务逻辑）
# -----------------------------

def tool_otherprojects_impl(img: Image.Image) -> str:
    return f"[otherprojects] image={img.size}"

def tool_persondaytimeRGB_impl(img: Image.Image) -> str:
    return f"[person_daytime_rgb] image={img.size}"

def tool_personnighttimeRGB_impl(img: Image.Image) -> str:
    return f"[person_night_rgb] image={img.size}"

def tool_IR_impl(img: Image.Image) -> str:
    return f"[infrared] image={img.size}"

def tool_occluded_impl(img: Image.Image) -> str:
    return f"[occluded] image={img.size}"

def tool_text_impl(img: Image.Image) -> str:
    return f"[text] image={img.size}"

def tool_sketch_impl(img: Image.Image) -> str:
    return f"[sketch] image={img.size}"

def tool_personUAV_impl(img: Image.Image) -> str:
    return f"[person_uav_topdown] image={img.size}"

def tool_vehicleUAV_impl(img: Image.Image) -> str:
    return f"[vehicle_uav_topdown] image={img.size}"

def tool_vehiclenighttimeRGB_impl(img: Image.Image) -> str:
    return f"[vehicle_night_rgb] image={img.size}"

# -----------------------------
# 2) 工具目录（名称 -> 描述、执行器）
# -----------------------------

TOOLS_CATALOG: Dict[str, Dict[str, Any]] = {
    "tool_otherprojects": {
        "desc": textwrap.dedent("""\
            Uncommon-object re-identification across views/cameras.
            Use when: the target is NOT a person or a vehicle (e.g., animal, plant, fruit, tool).
            Do not use when: person/vehicle/face-only/OCR/barcode tasks.
            Examples: a backpack across cameras, a pet across scenes.
        """),
        "runner": tool_otherprojects_impl
    },
    "tool_persondaytimeRGB": {
        "desc": textwrap.dedent("""\
            Person ReID in daytime RGB scenes (high illumination).
            Use when: target is a person, modality is RGB, illumination is high.
            Do not use when: non-RGB, low-light/night, or non-person.
            Examples: person walking outdoors in daylight.
        """),
        "runner": tool_persondaytimeRGB_impl
    },
    "tool_personnighttimeRGB": {
        "desc": textwrap.dedent("""\
            Person ReID in nighttime RGB scenes (low illumination).
            Use when: target is a person, modality is RGB, illumination is low (night).
            Do not use when: daytime or non-person.
            Examples: person under street lights at night.
        """),
        "runner": tool_personnighttimeRGB_impl
    },
    "tool_IR": {
        "desc": textwrap.dedent("""\
            Person/vehicle ReID in infrared (IR/thermal) images.
            Use when: modality is IR, target is a person or a vehicle.
            Do not use when: RGB-only scenes.
            Examples: thermal person/vehicle at night.
        """),
        "runner": tool_IR_impl
    },
    "tool_occluded": {
        "desc": textwrap.dedent("""\
            Occluded person/vehicle ReID.
            Use when: the target is partially blocked/occluded.
            Do not use when: the target is fully visible without occlusion.
            Examples: person behind other people, vehicle partially blocked by objects.
        """),
        "runner": tool_occluded_impl
    },
    "tool_text": {
        "desc": textwrap.dedent("""\
            Text-centric image processing (text presence / text-only).
            Use when: the image mainly contains text or the task is text extraction/matching.
            Do not use when: no visible text.
            Examples: signboard, receipt, poster with text.
        """),
        "runner": tool_text_impl
    },
    "tool_sketch": {
        "desc": textwrap.dedent("""\
            Sketch image ReID.
            Use when: the image is a hand-drawn/outlined sketch.
            Do not use when: natural photos.
            Examples: sketch-based ReID.
        """),
        "runner": tool_sketch_impl
    },
    "tool_personUAV": {
        "desc": textwrap.dedent("""\
            Person ReID from UAV top-down (bird's-eye) perspective.
            Use when: top-down view and target is a person.
            Do not use when: not top-down or not a person.
            Examples: UAV-captured person from overhead.
        """),
        "runner": tool_personUAV_impl
    },
    "tool_vehicleUAV": {
        "desc": textwrap.dedent("""\
            Vehicle ReID from UAV top-down (bird's-eye) perspective.
            Use when: top-down view and target is a vehicle.
            Do not use when: not top-down or not a vehicle.
            Examples: UAV-captured vehicle from overhead.
        """),
        "runner": tool_vehicleUAV_impl
    },
    "tool_vehiclenighttimeRGB": {
        "desc": textwrap.dedent("""\
            Vehicle ReID in nighttime RGB scenes (low illumination).
            Use when: target is a vehicle, modality is RGB, illumination is low.
            Do not use when: daytime or non-vehicle.
            Examples: car at night with headlights.
        """),
        "runner": tool_vehiclenighttimeRGB_impl
    },
}

# -----------------------------
# 3) 路由 + 执行
# -----------------------------

def _strip_md_fences(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        # 提取 ```...``` 中的内容，并去掉可选的 'json'
        m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", s, re.S | re.I)
        if m:
            return m.group(1).strip()
    return s

def _robust_json_loads(raw: str) -> Dict[str, Any]:
    """容错 JSON 解析：去围栏、换行、单引号、尾逗号等常见问题。"""
    t = _strip_md_fences(raw)
    try:
        return json.loads(t)
    except Exception:
        cleaned = t.replace("\n", " ").replace("\r", " ")
        cleaned = re.sub(r",\s*([}\]])", r"\1", cleaned)  # 去尾逗号
        # 优先不动双引号；若确实没有双引号而有单引号，则做一次替换
        if '"' not in cleaned and "'" in cleaned:
            cleaned = cleaned.replace("'", '"')
        return json.loads(cleaned)

def choose_tool_and_execute(key_info: str, image: ImageInput) -> str:
    """让 LLM 基于 key_info + 图片 + 工具描述，选择 EXACTLY ONE 工具并执行。"""
    allowed = list(TOOLS_CATALOG.keys())
    tools_text = "\n".join([f"- {name}: {meta['desc'].strip()}" for name, meta in TOOLS_CATALOG.items()])

    SYSTEM = (
        "You are a STRICT tool router. "
        f"Choose EXACTLY ONE tool from this set: {allowed!r}. "
        "Return ONLY valid JSON: {\"tool_name\": <one of the allowed names>} . "
        "If none fits, return {\"tool_name\": \"none\"}. No extra fields, no explanations."
    )

    # 让模型“看见”图片
    data_url = _image_path_to_data_url(image.image_path)

    messages = [
        SystemMessage(content=SYSTEM + "\n\nTool descriptions:\n" + tools_text),
        HumanMessage(content=[
            {"type": "text", "text": f"Key information:\n{key_info}\n\nSelect the best tool for this image."},
            {"type": "image_url", "image_url": {"url": data_url}},
        ])
    ]

    llm = llm = ChatGoogleGenerativeAI(model="gemini-2.5-pro", temperature=0)
    resp = llm.invoke(messages)
    decision = _robust_json_loads(resp.content)

    tool_name = decision.get("tool_name")
    if tool_name not in TOOLS_CATALOG:
        return f"No suitable tool found or invalid tool: {tool_name}"

    try:
        img = load_pil_image(image)
    except Exception as e:
        return f"Failed to load image: {e}"

    runner = TOOLS_CATALOG[tool_name]["runner"]
    try:
        result = runner(img)
    except Exception as e:
        return f"Tool '{tool_name}' execution error: {e}"

    return f"[{tool_name}] {result}"

# -----------------------------
# 4) 便利函数
# -----------------------------

def process_image(image_path: str, task_description: str) -> str:
    try:
        image = ImageInput(image_path=image_path)
        return choose_tool_and_execute(task_description, image)
    except Exception as e:
        return f"Error processing image: {e}"

# -----------------------------
# 5) DEMO
# -----------------------------

if __name__ == "__main__":
    # 请替换为你的真实图片路径
    key_info_a = "Task: Re-identify a person at night in RGB; possible occlusion; street scene."
    image_a = ImageInput(image_path="/path/to/your/person.jpg")
    print("\n=== DEMO A ===")
    print(choose_tool_and_execute(key_info_a, image_a))

    print("\n=== 便利函数示例 ===")
    print(process_image("/path/to/your/vehicle.jpg", "Vehicle at night, RGB, low illumination"))
