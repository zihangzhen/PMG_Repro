#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SiliconFlow API 客户端
基于 https://docs.siliconflow.cn/cn/api-reference/chat-completions/chat-completions 实现
支持所有可用模型和功能的完整处理类
"""

import os
import json
import time
import base64
import requests
from typing import List, Dict, Optional, Any, Union, Generator
from PIL import Image
from io import BytesIO
import logging
from dataclasses import dataclass
from enum import Enum


class ModelType(Enum):
    """模型类型枚举"""
    TEXT = "text"
    VISION = "vision"
    CODE = "code"
    CHAT = "chat"


@dataclass
class SiliconFlowConfig:
    """SiliconFlow配置类"""
    api_key: str
    base_url: str = "https://api.siliconflow.cn/v1/chat/completions"
    timeout: int = 30
    max_retries: int = 3
    retry_delay: float = 1.0
    default_model: str = "Qwen/Qwen2.5-7B-Instruct"
    default_max_tokens: int = 2048
    default_temperature: float = 0.7
    default_top_p: float = 0.9
    default_seed: Optional[int] = None
    image_max_size: tuple = (512, 512)
    image_quality: int = 85


class SiliconFlowClient:
    """SiliconFlow API 客户端类"""

    # 支持的模型列表（基于API文档）
    AVAILABLE_MODELS = {
        # 百度模型
        "baidu/ERNIE-4.5-300B-A47B": ModelType.CHAT,

        # Moonshot模型
        "moonshotai/Kimi-K2-Instruct": ModelType.CHAT,

        # 昇腾模型
        "ascend-tribe/pangu-pro-moe": ModelType.CHAT,

        # 腾讯模型
        "tencent/Hunyuan-A13B-Instruct": ModelType.CHAT,

        # MiniMax模型
        "MiniMaxAI/MiniMax-M1-80k": ModelType.CHAT,

        # 通义千问模型
        "Tongyi-Zhiwen/QwenLong-L1-32B": ModelType.CHAT,
        "Qwen/Qwen3-30B-A3B": ModelType.CHAT,
        "Qwen/Qwen3-32B": ModelType.CHAT,
        "Qwen/Qwen3-14B": ModelType.CHAT,
        "Qwen/Qwen3-8B": ModelType.CHAT,
        "Qwen/Qwen3-235B-A22B": ModelType.CHAT,
        "Qwen/QwQ-32B": ModelType.CHAT,
        "Qwen/Qwen2.5-72B-Instruct-128K": ModelType.CHAT,
        "Qwen/Qwen2.5-72B-Instruct": ModelType.CHAT,
        "Qwen/Qwen2.5-32B-Instruct": ModelType.CHAT,
        "Qwen/Qwen2.5-14B-Instruct": ModelType.CHAT,
        "Qwen/Qwen2.5-7B-Instruct": ModelType.CHAT,
        "Qwen/Qwen2.5-Coder-32B-Instruct": ModelType.CODE,
        "Qwen/Qwen2.5-Coder-7B-Instruct": ModelType.CODE,
        "Qwen/Qwen2-7B-Instruct": ModelType.CHAT,
        "Vendor-A/Qwen/Qwen2.5-72B-Instruct": ModelType.CHAT,
        "Pro/Qwen/Qwen2.5-7B-Instruct": ModelType.CHAT,
        "Pro/Qwen/Qwen2-7B-Instruct": ModelType.CHAT,

        # DeepSeek模型
        "Pro/deepseek-ai/DeepSeek-R1": ModelType.CHAT,
        "Pro/deepseek-ai/DeepSeek-V3": ModelType.CHAT,
        "deepseek-ai/DeepSeek-R1": ModelType.CHAT,
        "deepseek-ai/DeepSeek-V3": ModelType.CHAT,
        "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B": ModelType.CHAT,
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B": ModelType.CHAT,
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B": ModelType.CHAT,
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B": ModelType.CHAT,
        "Pro/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B": ModelType.CHAT,
        "deepseek-ai/DeepSeek-V2.5": ModelType.CHAT,

        # GLM模型
        "THUDM/GLM-Z1-32B-0414": ModelType.CHAT,
        "THUDM/GLM-4-32B-0414": ModelType.CHAT,
        "THUDM/GLM-Z1-Rumination-32B-0414": ModelType.CHAT,
        "THUDM/GLM-4-9B-0414": ModelType.CHAT,
        "THUDM/glm-4-9b-chat": ModelType.CHAT,
        "Pro/THUDM/glm-4-9b-chat": ModelType.CHAT,

        # TeleAI模型
        "TeleAI/TeleChat2": ModelType.CHAT,

        # InternLM模型
        "internlm/internlm2_5-7b-chat": ModelType.CHAT,
    }

    # 支持视觉的模型
    VISION_MODELS = {
        "Qwen/Qwen2.5-VL-7B-Instruct",
        "Qwen/Qwen2.5-VL-32B-Instruct",
        "Qwen/Qwen2-VL-7B-Instruct",
        "Qwen/Qwen2-VL-72B-Instruct",
        "Pro/Qwen/Qwen2.5-VL-7B-Instruct"
    }

    def __init__(self, config: SiliconFlowConfig):
        """初始化客户端

        Args:
            config: SiliconFlow配置对象
        """
        self.config = config
        self.logger = self._setup_logger()

        # 验证API密钥
        if not self.config.api_key:
            raise ValueError("API密钥不能为空")

    def _setup_logger(self) -> logging.Logger:
        """设置日志记录器"""
        logger = logging.getLogger("SiliconFlowClient")
        logger.setLevel(logging.INFO)

        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)

        return logger

    @classmethod
    def from_env(cls, **kwargs) -> 'SiliconFlowClient':
        """从环境变量创建客户端

        Args:
            **kwargs: 额外的配置参数

        Returns:
            SiliconFlowClient实例
        """
        api_key = os.getenv('SILICONFLOW_API_KEY')
        if not api_key:
            raise ValueError("请设置SILICONFLOW_API_KEY环境变量")

        config_dict = {'api_key': api_key}
        config_dict.update(kwargs)

        config = SiliconFlowConfig(**config_dict)
        return cls(config)

    def get_available_models(self, model_type: Optional[ModelType] = None) -> List[str]:
        """获取可用模型列表

        Args:
            model_type: 模型类型过滤器

        Returns:
            模型名称列表
        """
        if model_type is None:
            return list(self.AVAILABLE_MODELS.keys())

        return [model for model, mtype in self.AVAILABLE_MODELS.items()
                if mtype == model_type]

    def is_vision_model(self, model_name: str) -> bool:
        """检查模型是否支持视觉输入

        Args:
            model_name: 模型名称

        Returns:
            是否支持视觉输入
        """
        return model_name in self.VISION_MODELS

    def encode_image(self, image_path: str) -> Optional[str]:
        """将图像编码为base64格式

        Args:
            image_path: 图像文件路径

        Returns:
            base64编码的图像数据
        """
        try:
            with Image.open(image_path) as img:
                # 调整图像大小
                img.thumbnail(self.config.image_max_size, Image.Resampling.LANCZOS)

                # 转换为RGB格式
                if img.mode != 'RGB':
                    img = img.convert('RGB')

                # 编码为base64
                buffer = BytesIO()
                img.save(buffer, format='JPEG', quality=self.config.image_quality)
                img_data = buffer.getvalue()

                return base64.b64encode(img_data).decode('utf-8')
        except Exception as e:
            self.logger.error(f"图像编码失败: {e}")
            return None

    def create_message(self, role: str, content: Union[str, List[Dict]],
                      image_path: Optional[str] = None) -> Dict:
        """创建消息对象

        Args:
            role: 角色 ("user", "assistant", "system")
            content: 消息内容
            image_path: 可选的图像路径

        Returns:
            消息字典
        """
        if isinstance(content, str) and image_path:
            # 创建包含图像的消息
            base64_image = self.encode_image(image_path)
            if base64_image:
                content = [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{base64_image}",
                            "detail": "high"
                        }
                    },
                    {
                        "type": "text",
                        "text": content
                    }
                ]

        return {
            "role": role,
            "content": content
        }

    def chat_completion(self,
                       messages: List[Dict],
                       model: Optional[str] = None,
                       max_tokens: Optional[int] = None,
                       temperature: Optional[float] = None,
                       top_p: Optional[float] = None,
                       seed: Optional[int] = None,
                       stream: bool = False,
                       **kwargs) -> Union[Dict, Generator[Dict, None, None]]:
        """创建聊天完成请求

        Args:
            messages: 消息列表
            model: 模型名称
            max_tokens: 最大token数
            temperature: 温度参数
            top_p: top_p参数
            seed: 随机种子，用于固定输出结果
            stream: 是否流式输出
            **kwargs: 其他参数

        Returns:
            API响应或流式生成器
        """
        # 使用默认值
        model = model or self.config.default_model
        max_tokens = max_tokens or self.config.default_max_tokens
        temperature = temperature if temperature is not None else self.config.default_temperature
        top_p = top_p if top_p is not None else self.config.default_top_p
        seed = seed if seed is not None else self.config.default_seed

        # 验证模型
        if model not in self.AVAILABLE_MODELS and model not in self.VISION_MODELS:
            self.logger.warning(f"模型 {model} 可能不受支持")

        # 构建请求负载
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "stream": stream,
            **kwargs
        }

        # 添加随机种子参数（如果提供）
        if seed is not None:
            payload["seed"] = seed

        # 发送请求
        if stream:
            return self._stream_request(payload)
        else:
            return self._single_request(payload)

    def _single_request(self, payload: Dict) -> Optional[Dict]:
        """发送单次请求

        Args:
            payload: 请求负载

        Returns:
            API响应
        """
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json"
        }

        for attempt in range(self.config.max_retries):
            try:
                response = requests.post(
                    self.config.base_url,
                    headers=headers,
                    json=payload,
                    timeout=self.config.timeout
                )
                response.raise_for_status()
                return response.json()

            except requests.exceptions.RequestException as e:
                if attempt < self.config.max_retries - 1:
                    self.logger.warning(
                        f"请求失败 (尝试 {attempt + 1}/{self.config.max_retries}): {e}"
                    )
                    time.sleep(self.config.retry_delay * (2 ** attempt))
                    continue
                else:
                    self.logger.error(f"请求最终失败: {e}")
                    return None

    def _stream_request(self, payload: Dict) -> Generator[Dict, None, None]:
        """发送流式请求

        Args:
            payload: 请求负载

        Yields:
            流式响应数据
        """
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json"
        }

        try:
            response = requests.post(
                self.config.base_url,
                headers=headers,
                json=payload,
                timeout=self.config.timeout,
                stream=True
            )
            response.raise_for_status()

            for line in response.iter_lines():
                if line:
                    line = line.decode('utf-8')
                    if line.startswith('data: '):
                        data = line[6:]
                        if data == '[DONE]':
                            break
                        try:
                            yield json.loads(data)
                        except json.JSONDecodeError:
                            continue

        except requests.exceptions.RequestException as e:
            self.logger.error(f"流式请求失败: {e}")

    def simple_chat(self, prompt: str,
                   model: Optional[str] = None,
                   image_path: Optional[str] = None,
                   system_prompt: Optional[str] = None,
                   seed: Optional[int] = None,
                   **kwargs) -> Optional[str]:
        """简单聊天接口

        Args:
            prompt: 用户提示
            model: 模型名称
            image_path: 可选的图像路径
            system_prompt: 可选的系统提示
            seed: 随机种子，用于固定输出结果
            **kwargs: 其他参数

        Returns:
            模型回复文本
        """
        messages = []

        # 添加系统提示
        if system_prompt:
            messages.append(self.create_message("system", system_prompt))

        # 添加用户消息
        messages.append(self.create_message("user", prompt, image_path))

        # 发送请求
        response = self.chat_completion(messages, model=model, seed=seed, **kwargs)

        if response and 'choices' in response and len(response['choices']) > 0:
            return response['choices'][0]['message']['content']

        return None

    def batch_chat(self, prompts: List[str],
                  model: Optional[str] = None,
                  delay: float = 1.0,
                  **kwargs) -> List[Optional[str]]:
        """批量聊天

        Args:
            prompts: 提示列表
            model: 模型名称
            delay: 请求间延迟
            **kwargs: 其他参数

        Returns:
            回复列表
        """
        results = []

        for i, prompt in enumerate(prompts):
            self.logger.info(f"处理提示 {i+1}/{len(prompts)}")

            result = self.simple_chat(prompt, model=model, **kwargs)
            results.append(result)

            # 添加延迟避免限流
            if i < len(prompts) - 1:
                time.sleep(delay)

        return results

    def code_generation(self, description: str,
                       language: str = "python",
                       model: Optional[str] = None) -> Optional[str]:
        """代码生成

        Args:
            description: 代码描述
            language: 编程语言
            model: 模型名称（建议使用代码模型）

        Returns:
            生成的代码
        """
        # 使用代码专用模型
        if model is None:
            code_models = self.get_available_models(ModelType.CODE)
            model = code_models[0] if code_models else self.config.default_model

        system_prompt = f"你是一个专业的{language}程序员。请根据用户的描述生成高质量的代码。"
        prompt = f"请用{language}编写代码实现以下功能：\n{description}"

        return self.simple_chat(prompt, model=model, system_prompt=system_prompt)

    def text_analysis(self, text: str,
                     task: str = "分析",
                     model: Optional[str] = None) -> Optional[str]:
        """文本分析

        Args:
            text: 待分析文本
            task: 分析任务描述
            model: 模型名称

        Returns:
            分析结果
        """
        prompt = f"请对以下文本进行{task}：\n\n{text}"

        return self.simple_chat(prompt, model=model)

    def image_understanding(self, image_path: str,
                          prompt: str = "请描述这张图片",
                          model: Optional[str] = None,
                          seed: Optional[int] = None,
                          temperature: Optional[float] = None) -> Optional[str]:
        """图像理解

        Args:
            image_path: 图像路径
            prompt: 关于图像的问题
            model: 模型名称（必须是视觉模型）
            seed: 随机种子，用于固定输出结果
            temperature: 温度参数，控制输出的随机性

        Returns:
            图像理解结果
        """
        # 使用视觉模型
        if model is None and not self.is_vision_model(self.config.default_model):
            model = "Qwen/Qwen2.5-VL-72B-Instruct"  # 默认视觉模型

        if not self.is_vision_model(model) and model is not None:
            self.logger.warning(f"模型 {model} 可能不支持视觉输入")

        return self.simple_chat(prompt, model=model, image_path=image_path, seed=seed, temperature=temperature)

    def get_usage_info(self, response: Dict) -> Optional[Dict]:
        """获取使用信息

        Args:
            response: API响应

        Returns:
            使用信息字典
        """
        if 'usage' in response:
            return response['usage']
        return None

    def validate_model(self, model_name: str) -> bool:
        """验证模型是否可用

        Args:
            model_name: 模型名称

        Returns:
            是否可用
        """
        return model_name in self.AVAILABLE_MODELS


# 便捷函数
def create_client(api_key: Optional[str] = None, **kwargs) -> SiliconFlowClient:
    """创建SiliconFlow客户端的便捷函数

    Args:
        api_key: API密钥，如果为None则从环境变量读取
        **kwargs: 其他配置参数

    Returns:
        SiliconFlowClient实例
    """
    if api_key:
        config = SiliconFlowConfig(api_key=api_key, **kwargs)
        return SiliconFlowClient(config)
    else:
        return SiliconFlowClient.from_env(**kwargs)


if __name__ == "__main__":
    # 示例用法
    import sys

    # 检查环境变量
    if not os.getenv('SILICONFLOW_API_KEY'):
        print("请设置SILICONFLOW_API_KEY环境变量")
        sys.exit(1)

    # 创建客户端
    client = create_client()

    # 获取可用模型
    print("可用模型:")
    for model in client.get_available_models()[:5]:  # 只显示前5个
        print(f"  - {model}")

    # 简单聊天测试
    print("\n测试简单聊天:")
    response = client.simple_chat("你好，请介绍一下你自己")
    if response:
        print(f"回复: {response}")
    else:
        print("请求失败")

    # 代码生成测试
    print("\n测试代码生成:")
    code = client.code_generation("创建一个计算斐波那契数列的函数")
    if code:
        print(f"生成的代码:\n{code}")
    else:
        print("代码生成失败")