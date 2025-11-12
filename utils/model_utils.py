"""
# @Author: Zihang Zhen
# @Mail: zzihang@foxmail.com
# @Date: 2025-11-12 14:34:24
# @LastEditors: Zihang Zhen
# @LastEditTime: 2025-11-12 15:03:43
# @Description:
"""

import numpy as np
import requests

#!/usr/bin/
# coding=utf-8
import torch
from diffusers.schedulers import UniPCMultistepScheduler

# Add diffusion pipeline related imports
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import (  # Qwen2_5_VLForConditionalGeneration
    AutoModelForCausalLM,
    AutoProcessor,
    AutoTokenizer,
)

# from qwen_vl_utils import process_vision_info


def get_rank_info():
    """获取当前rank信息用于progress_bar描述"""
    try:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            rank = torch.distributed.get_rank()
            world_size = torch.distributed.get_world_size()
            return f"[Rank {rank}/{world_size-1}] "
        else:
            return "Single GPU"
    except:
        return ""


def open_image(image):
    try:
        if isinstance(image, str):
            if image.startswith(("http://", "https://")):
                response = requests.get(image, stream=True, timeout=10)
                response.raise_for_status()
                img = Image.open(response.raw)
            else:
                img = Image.open(image)
        elif isinstance(image, Image.Image):
            img = image
        elif isinstance(image, np.ndarray):
            img = Image.fromarray(image)
        elif isinstance(image, torch.Tensor):
            img = Image.fromarray(image.cpu().numpy())
        else:
            # Create fallback image for unsupported types
            print(
                f"Warning: Unsupported image type: {type(image)}, creating fallback image"
            )
            img = Image.new("RGB", (512, 512), color="black")

        # Ensure image is valid and convert to RGB if needed
        if img is not None:
            if img.mode != "RGB":
                img = img.convert("RGB")
            return img
        else:
            print(f"Warning: Image is None, creating fallback image")
            return Image.new("RGB", (512, 512), color="black")

    except Exception as e:
        print(f"图像加载失败: {e}, creating fallback image")
        # Always return a valid RGB image, never None
        return Image.new("RGB", (512, 512), color="black")


def construct_message_for_llm(text, image=None, model_type="Qwen"):
    """构建消息
    Args:
        text: str, 提示文本
        image: str or list, 图像路径或网址 (仅Qwen支持)
        model_type: str, 模型类型 ("Qwen" 或 "Llama"), None时为Llama
    Returns:
        messages: list, 消息列表
    """

    if model_type is None or "llama" in model_type.lower():
        # Llama不支持图像，只返回文本消息
        if image is not None:
            print("⚠️  [WARNING] Llama模型不支持图像输入，忽略图像参数")

        messages = [{"role": "user", "content": text}]
        return messages

    # Qwen模型的图像处理逻辑
    if isinstance(image, list):
        image = [open_image(i) for i in image]
    elif isinstance(image, str):
        image = [open_image(image)]
    else:
        image = []

    # 预处理图片尺寸为768x1152
    if image:
        target_size = (768, 1152)  # (width, height)
        resized_images = []
        for img in image:
            if img:
                try:
                    # 使用LANCZOS高质量重采样
                    resized_images.append(
                        img.resize(target_size, Image.Resampling.LANCZOS)
                    )
                except Exception as e:
                    print(
                        f"Warning: Failed to resize image, using original. Error: {e}"
                    )
                    resized_images.append(img)
        image = resized_images

    # 如果有图像，将其添加到消息中
    messages = []

    if image is not None and len(image) > 0:
        messages = [
            {
                "role": "user",
                "content": [{"type": "image", "image": i} for i in image]
                + [
                    # {"type": "image", "image": image[0]},
                    {"type": "text", "text": text}
                ],
            }
        ]
    return messages


def generate_response_by_llm(messages, model, processor, tokenizer):
    """用于推理验证的函数"""
    try:
        # 检测模型类型
        is_llama = processor is None

        if is_llama:
            # Llama模型处理逻辑
            return generate_response_llama(messages, model, tokenizer)
        else:
            # Qwen模型处理逻辑
            return generate_response_qwen(messages, model, processor, tokenizer)

    except Exception as e:
        print(f"⚠️  [ERROR] 生成过程中发生错误: {messages}， {e}")
        return "生成失败，请检查输入数据"


def generate_response_llama(messages, model, tokenizer):
    """为Llama模型生成响应"""
    try:
        # 将消息转换为Llama格式的文本
        if tokenizer.chat_template is not None:
            # 使用模型的聊天模板
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            # 手动构建Llama 2格式
            text = ""
            for message in messages:
                if message["role"] == "user":
                    text += f"[INST] {message['content']} [/INST]"
                elif message["role"] == "assistant":
                    text += f" {message['content']} </s><s>"

        # Tokenize输入
        inputs = tokenizer(
            text, return_tensors="pt", padding=True, truncation=True, max_length=2048
        )
        inputs = inputs.to(model.device)

        # 生成参数
        generation_kwargs = {
            "max_new_tokens": 128,
            "do_sample": True,
            "temperature": 0.7,
            "top_p": 0.9,
            "pad_token_id": (
                tokenizer.pad_token_id
                if tokenizer.pad_token_id is not None
                else tokenizer.eos_token_id
            ),
            "eos_token_id": tokenizer.eos_token_id,
        }

        # 生成响应
        with torch.no_grad():
            generated_ids = model.generate(**inputs, **generation_kwargs)

        # 解码输出，仅保留新生成的部分
        generated_ids_trimmed = [
            out_ids[len(in_ids) :]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]

        response = tokenizer.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

        return response[0].strip()

    except Exception as e:
        print(f"⚠️  [ERROR] Llama生成失败: {e}")
        return "Llama生成失败，请检查输入数据"


def generate_response_qwen(messages, model, processor, tokenizer):
    """为Qwen模型生成响应"""
    try:
        # 预处理，将图、文转为Qwen的输入格式
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to(model.device)

        # ===== 安全检查：验证输入张量 =====
        if hasattr(inputs, "input_ids"):
            vocab_size = (
                model.config.vocab_size
                if hasattr(model.config, "vocab_size")
                else tokenizer.vocab_size
            )
            input_ids = inputs["input_ids"]

            # 检查token ID是否在有效范围内
            if torch.any(input_ids >= vocab_size) or torch.any(input_ids < 0):
                print(
                    f"⚠️  [ERROR] Invalid token ID detected. Vocab size: {vocab_size}, Input IDs min: {torch.min(input_ids)}, max: {torch.max(input_ids)}"
                )
                # 将无效token替换为UNK token
                inputs["input_ids"] = torch.clamp(inputs.input_ids, 0, vocab_size - 1)
                print("Clamped invalid token IDs.")

        for name, tensor in inputs.items():
            if isinstance(tensor, torch.Tensor) and (
                torch.isnan(tensor).any() or torch.isinf(tensor).any()
            ):
                print(f"⚠️  [ERROR] NaN/Inf detected in input tensor: {name}")
                return "生成失败，输入数据包含无效数值"

        # ===== 使用更稳定的生成参数 =====
        generation_kwargs = {
            "max_new_tokens": 128,
            "do_sample": False,  # 禁用采样以提高稳定性
            "num_beams": 1,  # 使用贪婪解码
            "pad_token_id": (
                tokenizer.pad_token_id
                if tokenizer.pad_token_id is not None
                else tokenizer.eos_token_id
            ),
            # "eos_token_id": tokenizer.eos_token_id,# 触发github的密钥检测了，强行被注释
        }

        # 推理
        with torch.no_grad():  # 确保推理时不计算梯度
            generated_ids = model.generate(**inputs, **generation_kwargs)

        # 解码输出，仅保留新生成的部分，去除输入部分
        generated_ids_trimmed = [
            out_ids[len(in_ids) :]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        response = processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return response[0]

    except Exception as e:
        print(f"⚠️  [ERROR] 生成过程中发生错误: {e}")
        return "生成失败，请检查输入数据"


if __name__ == "__main__":
    # 下载模型
    import os

    download_model = False
    model_dir = os.path.join("/data-nfs/gpu3/.tmp/", "model/checkpoints")

    if download_model:
        from huggingface_hub import snapshot_download

        os.environ["HTTP_PROXY"] = ""
        os.environ["HTTPS_PROXY"] = ""
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"  # 使用镜像
        snapshot_download(
            repo_id="meta-llama/Llama-2-7b-chat-hf",
            token="",
            cache_dir=model_dir,
            local_dir_use_symlinks=False,
        )
    else:
        model_id = os.path.join(
            model_dir,
            "models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/Qwen2.5-VL-7B-Instruct",
        )  # Qwen/Qwen2.5-VL-7B-Instruct
        model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
        model, processor, tokenizer = load_LLM(model_id, device_map=0)
        messages = construct_message_for_llm(
            text="描述一下这些图片", image=["output/cat.png", "output/cat.png"]
        )
        response = generate_response_by_llm(messages, model, processor, tokenizer)

        model.model
        print("\n" + "=" * 50)
        print("提问:")
        print(messages)
        print("\n回答:")
        print(response)
        print("=" * 60 + "\n")

        # 测试Llama模型
        # print("="*60)
        # print("测试 Llama 2 7B Chat 模型")
        # print("="*60)

        # path = "/data/.tmp/model/models--meta-llama--Llama-2-7b-chat-hf/snapshots"
        # model_dir = os.path.join(path, "Llama-2-7b-chat-hf")
        # llama_model, llama_processor, llama_tokenizer = load_LLM(model_dir, device_map=0)
        # llama_messages = construct_message_for_llm(text="Who are you?", model_type=llama_processor)
        # llama_response = generate_response_by_llm(llama_messages, llama_model, llama_processor, llama_tokenizer)

        # print("提问:")
        # print(llama_messages)
        # print("\n回答:")
        # print(llama_response)
        # print("="*60 + "\n")
