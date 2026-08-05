import json
import os
from pathlib import Path
from PIL import Image
from datasets import Dataset
from transformers import (
    AutoProcessor,
    Qwen3VLForConditionalGeneration,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, get_peft_model, TaskType
import torch

# ==============================
# 1. 配置路径和参数
# ==============================
DATA_JSON = "/home/smhu/Qwen3-VL/qwen-vl-finetune/demo/single_images.json"          # 你的 JSON 文件路径
MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"   # Qwen-VL 3
OUTPUT_DIR = "/home/smhu/Qwen3-VL/qianwenmodel/qwenlora_output"

# 确保路径存在
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==============================
# 2. 加载模型和处理器
# ==============================
model = Qwen3VLForConditionalGeneration.from_pretrained(
    "Qwen/Qwen3-VL-2B-Instruct", 
    dtype="auto", 
    device_map="auto"  
)
processor = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-2B-Instruct")
# ==============================
# 3. 配置 LoRA（推荐设置）
# ==============================
lora_config = LoraConfig(
    r=64,
    lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    task_type=TaskType.CAUSAL_LM,
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# ==============================
# 4. 加载 JSON 数据
# ==============================
with open(DATA_JSON, "r", encoding="utf-8") as f:
    raw_data = json.load(f)

print(f"✅ 加载了 {len(raw_data)} 条训练样本")

# 检查数据格式
sample = raw_data[0]
if "conversations" not in sample:
    raise ValueError("❌ JSON 格式错误！请确保使用 conversations 格式")

print(f"✅ 数据格式正确: {list(sample.keys())}")

# ==============================
# 5. 构造 Dataset
# ==============================
dataset = Dataset.from_list(raw_data)

# ==============================
# 6. 数据预处理（✅ 修正版 - 正确处理图像标记）
# ==============================
def preprocess_function(example):
    # 构造消息格式 - 保持原始格式，让 processor 自动处理图像标记
    messages = []
    for conv in example["conversations"]:
        if conv["from"] == "human":
            # 保留 <image> 标记，让 processor 处理
            messages.append({
                "role": "user",
                "content": conv["value"]  # 保持原始值，包含 <image>
            })
        elif conv["from"] == "gpt":
            messages.append({
                "role": "assistant", 
                "content": conv["value"]
            })
    
    # 构造文本（包含对话模板）
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False
    )
    
    # 加载图像
    image_path = example["image"]
    if not os.path.isabs(image_path):
        image_path = os.path.join(os.path.dirname(DATA_JSON), image_path)
    
    image = Image.open(image_path)
    if image.mode != "RGB":
        image = image.convert("RGB")
    
    # ✅ 正确的处理方式：processor 会自动处理图像标记
    inputs = processor(
        text=text,
        images=[image],  # 传入图像
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=2048,
    )
    
    inputs = {k: v.squeeze(0) for k, v in inputs.items()}
    
    # 设置 labels（简化版）
    inputs["labels"] = inputs["input_ids"].clone()
    
    return inputs

# ==============================
# 7. 预处理数据集
# ==============================
tokenized_dataset = dataset.map(
    preprocess_function,
    batched=False,
    remove_columns=dataset.column_names,
    num_proc=1,  # 调试时用单进程
    load_from_cache_file=False,
)

# ==============================
# 8. 训练配置
# ==============================
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=2e-4,
    num_train_epochs=3,
    logging_steps=10,
    save_strategy="epoch",
    save_total_limit=2,
    fp16=True,
    bf16=False,
    gradient_checkpointing=False,  # 暂时关闭，避免复杂性
    dataloader_num_workers=2,
    remove_unused_columns=False,
    report_to="none",
    dataloader_pin_memory=True,
)

# ==============================
# 9. 启动训练
# ==============================
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
)

print("🚀 开始训练...")
trainer.train()

# ==============================
# 10. 保存最终模型
# ==============================
model.save_pretrained(OUTPUT_DIR)
processor.save_pretrained(OUTPUT_DIR)
print(f"✅ 模型已保存至 {OUTPUT_DIR}")