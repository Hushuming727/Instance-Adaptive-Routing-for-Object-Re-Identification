import torch
from PIL import Image
from lavis.models import load_model_and_preprocess

# 设置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 载入模型和预处理器
model, vis_processors, _ = load_model_and_preprocess(
    name="blip2_t5", 
    model_type="pretrain_flant5xl",  # 推荐更轻的模型以便实际运行
    is_eval=True, 
    device=device
)

# 加载并预处理图片
def load_image(image_path):
    raw_image = Image.open(image_path).convert("RGB")
    return vis_processors["eval"](raw_image).unsqueeze(0).to(device)

# 提问函数
def ask_question(image_tensor, question: str):
    prompt = f"Question: {question} Answer:"
    answer = model.generate({"image": image_tensor, "prompt": prompt})
    return answer

# 图片路径
def get_demo_text_and_image(image_path: str):
    """返回 demo_text 和 demo_image"""
    image_tensor = load_image(image_path)

    questions = [
        "Is the lighting in this image sufficient or bright enough?",
        "What is the main subject or focus of this image?",
        "Is it day or night?",
        "Is this image taken from a frontal or top-down view?",
        "Does this image contain any occlusion or blocked areas?",
        "Is this image RGB or IR or sketch?"
    ]

    qa_pairs = []
    for q in questions:
        ans = ask_question(image_tensor, q)
        qa_pairs.append(f"Q: {q}\nA: {ans}")

    demo_text = "\n".join(qa_pairs)
    demo_image = image_path

    return demo_text, demo_image
