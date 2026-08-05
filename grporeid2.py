from datasets import load_dataset
from datasets import Dataset
import torch
from transformers import AutoProcessor
from transformers import Qwen2_5_VLForConditionalGeneration  # 👈 移除了 BitsAndBytesConfig
from peft import LoraConfig
import re
from trl import GRPOConfig
from trl import GRPOTrainer
from sentence_transformers import SentenceTransformer
from scipy.spatial.distance import cosine
from PIL import Image
from peft import PeftModel

train_dataset = Dataset.from_json('/home/smhu/qianwenmodel/lorareid3.json')
model_name = "Qwen/Qwen2.5-VL-3B-Instruct"
processor = AutoProcessor.from_pretrained("/home/smhu/qianwenmodel/qwenlora_output", padding_side="left")

# ✅ 修正 1: 修复 SYSTEM_PROMPT 中的标签格式错误
SYSTEM_PROMPT = (
    "You are a helpful AI Assistant that provides well-reasoned and detailed responses. "
    "You first think about the reasoning process as an internal monologue and then provide the user with the answer. "
    "Respond in the following format:  <think>...</think><answer>...</answer>"
)

def make_conversation(example):
    prompt = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": example["problem"]},  # 只有文本
    ]
    return {
        "prompt": prompt,
        "image": example["image"],
        "solution": example["solution"],
    }

train_dataset = train_dataset.map(make_conversation)
def filter_big_images(example):
    try:
        image = Image.open(example["image"])
        return image.size[0] < 1024 and image.size[1] < 1024
    except:
        return False

def convert_to_rgb(example):
    try:
        image = Image.open(example["image"])
        if image.mode != "RGB":
            image = image.convert("RGB")
        return example
    except:
        return example

train_dataset = train_dataset.filter(filter_big_images)
train_dataset = train_dataset.map(convert_to_rgb)

# ✅ 关键修改：移除 4-bit 量化，使用 FP16
base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_name,
    torch_dtype=torch.float16,  # 👈 显式指定 FP16
    device_map="auto"
)

model = PeftModel.from_pretrained(base_model, "/home/smhu/qianwenmodel/qwenlora_output")

peft_config = LoraConfig(
    r=8,
    lora_alpha=32,
    lora_dropout=0.1,
    target_modules=["q_proj", "v_proj"],
)

MODEL = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

# ✅ 修正 2: 修复 extract_think_answer 正则表达式
def extract_think_answer(text):
    """从文本中提取<think>和<answer>部分"""
    if not isinstance(text, str):
        return "", ""
    
    think_match = re.search(r'(thinks?>.*?think>)', text, re.DOTALL)
    answer_match = re.search(r'(<answer>.*?</answer>)', text, re.DOTALL)
    think_content = think_match.group(1) if think_match else ""
    answer_content = answer_match.group(1) if answer_match else ""
    return think_content, answer_content

def extract_tool_number(tool_str):
    """从工具描述中提取工具编号"""
    if not isinstance(tool_str, str):
        return None
    match = re.search(r'(\d+)', tool_str)
    return int(match.group(1)) if match else None

def calculate_semantic_similarity(pred_think, true_think):
    """计算两个think内容的语义相似度"""
    if not pred_think or not true_think:
        return 0.0
    try:
        embedding_pred = MODEL.encode(pred_think)
        embedding_true = MODEL.encode(true_think)
        similarity = 1 - cosine(embedding_pred, embedding_true)
        return max(0, (similarity + 1) / 2)
    except Exception as e:
        print(f"语义相似度计算错误: {e}")
        return 0.0

# ✅ 修正 3: 提高工具选择正确的奖励权重
def grpo_reward(completions, solution, **kwargs):
    rewards = []
    
    for completion, solution in zip(completions, solution):
        try:
            if not isinstance(completion, str):
                completion = str(completion)
            if not isinstance(solution, str):
                solution = str(solution)
            
            pred_think, pred_answer = extract_think_answer(completion)
            true_think, true_answer = extract_think_answer(solution)
            
            if not true_think or not true_answer:
                rewards.append(-1.0)
                continue
            
            semantic_sim = calculate_semantic_similarity(pred_think, true_think)
            pred_tool = extract_tool_number(pred_answer)
            true_tool = extract_tool_number(true_answer)
            tool_correct = 1.0 if pred_tool == true_tool else 0.0
            
            # ✅ 修正 4: 提高工具选择的奖励权重（从 0.4 → 0.8）
            semantic_reward = semantic_sim * 0.1  # 降低语义相似度权重
            tool_reward = tool_correct * 0.8      # 提高工具正确性权重
            length_penalty = max(0, (200 - len(completion)) / 200) * 0.1
            total_reward = semantic_reward + tool_reward + length_penalty
            rewards.append(total_reward)
            
        except Exception as e:
            print(f"奖励计算错误: {e}")
            rewards.append(-1.0)
    
    return rewards

# ✅ 修正 5: 提高学习率（从 4e-5 → 1e-4）
output_dir = "Qwen2.5-VL-3B-Instruct-trl-grpo"

training_args = GRPOConfig(
    learning_rate=2e-4,  # 👈 提高学习率
    num_train_epochs=1,
    per_device_train_batch_size=4,
    max_completion_length=256,
    num_generations=2,
    bf16=False,
    fp16=False,
    output_dir=output_dir,
    logging_steps=1,
    report_to="none",
    push_to_hub=False,
    log_completions=True
)

trainer = GRPOTrainer(
    model=model,
    reward_funcs=grpo_reward,
    args=training_args,
    train_dataset=train_dataset
)

gpu_stats = torch.cuda.get_device_properties(0)
start_gpu_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
max_memory = round(gpu_stats.total_memory / 1024 / 1024 / 1024, 3)

print(f"GPU = {gpu_stats.name}. Max memory = {max_memory} GB.")
print(f"{start_gpu_memory} GB of memory reserved.")

trainer_stats = trainer.train()

used_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
used_memory_for_lora = round(used_memory - start_gpu_memory, 3)
used_percentage = round(used_memory / max_memory * 100, 3)
lora_percentage = round(used_memory_for_lora / max_memory * 100, 3)

print(f"{trainer_stats.metrics['train_runtime']} seconds used for training.")
print(f"{round(trainer_stats.metrics['train_runtime']/60, 2)} minutes used for training.")
print(f"Peak reserved memory = {used_memory} GB.")
print(f"Peak reserved memory for training = {used_memory_for_lora} GB.")
print(f"Peak reserved memory % of max memory = {used_percentage} %.")
print(f"Peak reserved memory for training % of max memory = {lora_percentage} %.")

trainer.save_model(output_dir)