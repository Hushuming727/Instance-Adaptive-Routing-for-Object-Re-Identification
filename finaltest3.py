import json
import torch
from PIL import Image
from pathlib import Path
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from peft import PeftModel
from sentence_transformers import SentenceTransformer
from scipy.spatial.distance import cosine
import re

# 初始化语义模型
SEMANTIC_MODEL = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

def load_sft_model(sft_model_path):
    """加载 SFT 后的单轮 LoRA 模型（不使用 4-bit 量化）"""
    print("正在加载基础模型...")
    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen2.5-VL-3B-Instruct",
        torch_dtype=torch.float16,
        device_map="auto"
    )
    
    print("正在加载 LoRA 权重...")
    model = PeftModel.from_pretrained(base_model, sft_model_path)
    # 👇 关键：从 LoRA 目录加载 processor
    processor = AutoProcessor.from_pretrained(sft_model_path)
    
    return model, processor

def extract_text_from_value(value):
    """安全地从 value 中提取文本，兼容 str 和 list 格式"""
    if isinstance(value, str):
        return value
    elif isinstance(value, list):
        text_parts = [item for item in value if item != "<image>"]
        return " ".join(str(item) for item in text_parts).strip()
    else:
        return str(value)

def extract_think_answer(text):
    """从文本中提取<think>和<answer>部分（保留标签）"""
    if not isinstance(text, str):
        return "", ""
    
    think_content = ""
    answer_content = ""
    
    think_match = re.search(r'(thinks?>.*?think>)', text, re.DOTALL)
    if think_match:
        think_content = think_match.group(1)
    
    answer_match = re.search(r'(<answer>.*?</answer>)', text, re.DOTALL)
    if answer_match:
        answer_content = answer_match.group(1)
    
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
        embedding_pred = SEMANTIC_MODEL.encode(pred_think)
        embedding_true = SEMANTIC_MODEL.encode(true_think)
        similarity = 1 - cosine(embedding_pred, embedding_true)
        return max(0.0, min(1.0, (similarity + 1) / 2))
    except Exception as e:
        return 0.0

def test_single_image(model, processor, image_path, question="应该使用什么工具"):
    """测试单张图片（使用 Qwen2.5-VL 正确格式）"""
    image = Image.open(image_path).convert("RGB")
    
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": question}
            ]
        }
    ]
    
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(
        text=[text],
        images=[image],
        return_tensors="pt"
    ).to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=True,
            temperature=0.7,
            top_p=0.9
        )
    
    response = processor.decode(outputs[0], skip_special_tokens=True)
    input_text = processor.decode(inputs['input_ids'][0], skip_special_tokens=True)
    generated = response[len(input_text):].strip()
    
    return generated

def sequential_test_with_error_logging(
    model, 
    processor, 
    test_json_path,
    output_json=None,
    error_log_file="error_images.txt"
):
    """
    逐张顺序测试，只保存工具选择错误的结果
    """
    with open(test_json_path, 'r', encoding='utf-8') as f:
        test_data = json.load(f)
    
    # 用于统计
    semantic_scores = []
    tool_correct_count = 0
    total_samples = len(test_data)
    
    # 只保存错误结果
    error_results = []
    
    # 清空错误日志文件
    with open(error_log_file, 'w', encoding='utf-8') as f:
        f.write("# 错误图片地址日志\n")
    
    print(f"开始逐张顺序测试，共 {total_samples} 个样本...")
    
    for i, item in enumerate(test_data):
        image_path = item["image"]
        conversations = item["conversations"]
        
        print(f"\n[{i+1}/{total_samples}] 正在处理: {Path(image_path).name}")
        
        # 提取 ground truth
        gt_response = ""
        for msg in conversations:
            if msg["from"] == "gpt":
                gt_response = extract_text_from_value(msg["value"])
                break
        
        if not gt_response:
            print(f"  ⚠️ 跳过: 未找到 ground truth")
            with open(error_log_file, 'a', encoding='utf-8') as f:
                f.write(f"# 样本 {i}: 未找到 ground truth\n{image_path}\n\n")
            continue
        
        # 提取问题
        question = ""
        for msg in conversations:
            if msg["from"] == "human":
                question = extract_text_from_value(msg["value"])
                break
        
        if not question:
            question = "应该使用什么工具"
        
        # 测试模型
        try:
            model_response = test_single_image(model, processor, image_path, question)
            
            if not model_response.strip():
                print(f"  ⚠️ 跳过: 模型返回空响应")
                with open(error_log_file, 'a', encoding='utf-8') as f:
                    f.write(f"# 样本 {i}: 模型返回空响应\n{image_path}\n\n")
                continue
            
            pred_think, pred_answer = extract_think_answer(model_response)
            gt_think, gt_answer = extract_think_answer(gt_response)
            
            # 计算语义相似度
            semantic_sim = float(calculate_semantic_similarity(pred_think, gt_think))
            semantic_scores.append(semantic_sim)
            
            # 检查工具是否正确
            pred_tool = extract_tool_number(pred_answer)
            gt_tool = extract_tool_number(gt_answer)
            tool_correct = bool(gt_tool is not None and pred_tool is not None and gt_tool == pred_tool)
            
            if tool_correct:
                tool_correct_count += 1
                status = "✅"
            else:
                status = "❌"
                # 👇 只有工具错误才保存到结果
                result_item = {
                    "image_path": image_path,
                    "question": question,
                    "ground_truth": {
                        "full_text": gt_response,
                        "think": gt_think,
                        "answer": gt_answer,
                        "tool": gt_tool
                    },
                    "model_response": {
                        "full_text": model_response,
                        "think": pred_think,
                        "answer": pred_answer,
                        "tool": pred_tool
                    },
                    "metrics": {
                        "semantic_similarity": semantic_sim,
                        "tool_correct": tool_correct
                    }
                }
                error_results.append(result_item)
            
            print(f"  {status} 工具正确, 语义相似度: {semantic_sim:.3f}")
            print(f"  模型输出: {model_response[:100]}...")
            
        except Exception as e:
            error_msg = str(e)
            print(f"  ❌ 出错: {error_msg}")
            
            with open(error_log_file, 'a', encoding='utf-8') as f:
                f.write(f"# 样本 {i}: {error_msg}\n{image_path}\n\n")
            
            torch.cuda.empty_cache()
            continue
    
    # 计算最终指标（基于所有成功处理的样本）
    total_processed = len(semantic_scores)
    avg_semantic_sim = float(sum(semantic_scores) / len(semantic_scores)) if semantic_scores else 0.0
    tool_accuracy = float(tool_correct_count / total_processed) if total_processed > 0 else 0.0
    
    # 保存错误结果（只包含工具选择错误的样本）
    if output_json and error_results:
        with open(output_json, 'w', encoding='utf-8') as f:
            json.dump(error_results, f, ensure_ascii=False, indent=2)
        print(f"\n✅ 工具选择错误的结果已保存到: {output_json}")
    elif output_json:
        print(f"\n✅ 无工具选择错误的样本，未生成 {output_json}")
    
    # 打印错误统计
    error_count = total_samples - total_processed
    if error_count > 0:
        print(f"\n⚠️ 共有 {error_count} 张图片出错，错误日志已保存到: {error_log_file}")
    
    return {
        "total_original": total_samples,
        "total_processed": total_processed,
        "average_semantic_similarity": avg_semantic_sim,
        "tool_selection_accuracy": tool_accuracy,
        "tool_correct_count": tool_correct_count,
        "tool_error_count": len(error_results),
        "error_log_file": error_log_file
    }

# ======================
# 使用示例
# ======================
if __name__ == "__main__":
    SFT_MODEL_PATH = "/home/smhu/qianwenmodel/qwenlora_output"
    TEST_JSON_PATH = "/home/smhu/qianwenmodel/testimage.json"
    OUTPUT_JSON = "/home/smhu/qianwenmodel/tool_errors_only.json"
    ERROR_LOG_FILE = "/home/smhu/qianwenmodel/error_images.txt"
    
    model, processor = load_sft_model(SFT_MODEL_PATH)
    
    metrics = sequential_test_with_error_logging(
        model=model,
        processor=processor,
        test_json_path=TEST_JSON_PATH,
        output_json=OUTPUT_JSON,
        error_log_file=ERROR_LOG_FILE
    )
    
    print("\n" + "="*60)
    print("📊 最终测试结果:")
    print(f"原始样本数: {metrics['total_original']}")
    print(f"成功处理数: {metrics['total_processed']}")
    print(f"平均语义相似度: {metrics['average_semantic_similarity']:.4f}")
    print(f"工具选择准确率: {metrics['tool_selection_accuracy']:.2%} ({metrics['tool_correct_count']}/{metrics['total_processed']})")
    print(f"工具选择错误数: {metrics['tool_error_count']}")
    print(f"错误日志文件: {metrics['error_log_file']}")
    print("="*60)