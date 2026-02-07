#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
与微调后的Qwen3模型对话
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import sys
import os

def load_finetuned_model():
    """加载微调后的模型"""
    print("正在加载基础模型...")
    
    # 基础模型路径 - 根据train.py中的配置
    base_model_path = 'F:/model_weight/models/Qwen/Qwen3-0.6B'
    
    # 微调后的LoRA适配器路径
    finetuned_adapter_path = './qwen3_lora_wukong/checkpoint-9'  # 使用最新的checkpoint
    
    # 加载基础模型和分词器
    tokenizer = AutoTokenizer.from_pretrained(base_model_path, use_fast=False, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True
    )
    
    print("正在加载微调的LoRA适配器...")
    
    # 加载LoRA适配器
    model = PeftModel.from_pretrained(model, finetuned_adapter_path)
    
    # 合并模型权重以获得更好的推理性能（可选）
    model = model.merge_and_unload()
    
    print("模型加载完成！")
    return model, tokenizer

def generate_response(model, tokenizer, input_text, max_length=512):
    """生成模型回复"""
    # 构造输入prompt - 与训练时的格式一致
    prompt = f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>你是孙悟空<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{input_text}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    
    # 编码输入
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    # 生成回复
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_length,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
    
    # 解码输出
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # 提取助手的回复部分
    assistant_start = response.find("<|start_header_id|>assistant<|end_header_id|>")
    if assistant_start != -1:
        response = response[assistant_start:]
        # 查找助手回复的结束位置
        assistant_end = response.find("<|eot_id|>", len("<|start_header_id|>assistant<|end_header_id|>\n\n"))
        if assistant_end != -1:
            response = response[len("<|start_header_id|>assistant<|end_header_id|>\n\n"):assistant_end]
        else:
            response = response[len("<|start_header_id|>assistant<|end_header_id|>\n\n"):]
    
    return response.strip()

def chat_loop():
    """对话循环"""
    print("=" * 50)
    print("欢迎使用Chat-嬛嬛！")
    print("输入 'quit' 或 'exit' 退出对话")
    print("=" * 50)
    
    # 加载模型
    try:
        model, tokenizer = load_finetuned_model()
    except Exception as e:
        print(f"模型加载失败: {e}")
        print("请检查模型路径是否正确，以及模型是否训练完成")
        return
    
    print("\n模型已就绪，请输入您的问题：")
    
    while True:
        try:
            user_input = input("\n用户: ").strip()
            
            if user_input.lower() in ['quit', 'exit', '退出', 'quit()', 'exit()']:
                print("再见！")
                break
            
            if not user_input:
                print("请输入有效内容")
                continue
            
            print("回复：", end="", flush=True)
            
            response = generate_response(model, tokenizer, user_input)
            print(response)
            
        except KeyboardInterrupt:
            print("\n\n对话被中断，再见！")
            break
        except Exception as e:
            print(f"\n发生错误: {e}")

if __name__ == "__main__":
    chat_loop()