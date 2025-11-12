#!/usr/bin/env python3
"""
统一配置管理器
支持YAML和JSON格式的配置文件，提供完整的配置处理功能
"""

import os
import sys
import json
import yaml
import argparse
from pathlib import Path
from typing import Dict, Any, Optional, Union, List
from dataclasses import dataclass, field, fields, is_dataclass
from typing import get_type_hints, get_origin, get_args
import pytorch_lightning as pl

import torch


def _resolve_placeholders(config_dict: dict) -> dict:
    """
    Recursively resolves placeholders in the config dict.
    Placeholders are defined in the `paths` section and used as `{key}`.
    Also supports cross-section references like `{environment.seed}`.
    """
    # Get placeholders from paths section
    placeholders = config_dict.get('paths', {})
    if not isinstance(placeholders, dict):
        placeholders = {}

    # Add cross-section placeholders
    for section_name, section_data in config_dict.items():
        if isinstance(section_data, dict) and section_name != 'paths':
            for key, value in section_data.items():
                if not isinstance(value, (dict, list)):
                    placeholders[f"{section_name}.{key}"] = value

    # Iteratively resolve placeholders to handle nested ones
    for _ in range(len(placeholders) + 1):
        changed_in_pass = False
        for key, value in placeholders.items():
            if isinstance(value, str):
                original_value = value
                for p_key, p_value in placeholders.items():
                    if key != p_key and isinstance(p_value, (str, int, float, bool)):
                        value = value.replace(f"{{{p_key}}}", str(p_value))
                if original_value != value:
                    placeholders[key] = value
                    changed_in_pass = True
        if not changed_in_pass:
            break

    # Recursively apply the fully resolved placeholders to the entire config
    def _apply(item):
        if isinstance(item, str):
            for p_key, p_value in placeholders.items():
                if isinstance(p_value, (str, int, float, bool)):
                    item = item.replace(f"{{{p_key}}}", str(p_value))
            return item
        elif isinstance(item, dict):
            # Do not apply placeholders to the 'paths' section itself
            if 'paths' in item and item is config_dict:
                 return {k: v if k == 'paths' else _apply(v) for k, v in item.items()}
            return {k: _apply(v) for k, v in item.items()}
        elif isinstance(item, list):
            return [_apply(v) for v in item]
        else:
            return item

    return _apply(config_dict)


@dataclass
class ModelConfig:
    """模型配置类"""
    llama_model_path: str
    sd_model_id: str
    lora_path: Optional[str] = None  # LoRA模型路径，可选
    lora_multiplier: float = 1.0  # LoRA权重因子
    num_image_prompt: int = 8
    num_prefix_prompt: int = 8
    num_inference_steps: int = 40
    guidance_scale: float = 7.5
    generated_size: List[int] = None  # [height, width]
    num_encoded_tokens: int = 40
    precision: str = "bfloat16"
    clip_model_name: str = "openai/clip-vit-base-patch32"
    use_clip_selection: bool = False
    test_num_candidates: int = 1

    def __post_init__(self):
        if self.generated_size is None:
            self.generated_size = [768, 512]


@dataclass
class TrainingConfig:
    """训练配置类"""
    # 核心训练参数
    batch_size: int = 1
    learning_rate: float = 1e-5
    weight_decay: float = 0.01
    min_lr: float = 1e-7
    max_steps: Optional[int] = None
    max_epochs: int = 200
    negative_sample_weight: float = 0.5
    uncond_prob: float = 0.1
    margin: float = 0.5

    # 优化器和调度器
    optimizer: str = "adamw"
    scheduler: str = "linear"

    # 梯度相关配置
    gradient_clip_val: Optional[float] = None
    accumulate_grad_batches: int = 8

    # 验证配置
    val_check_interval: Optional[Union[int, float]] = None
    check_val_every_n_epoch: int = 1 # 每N个epoch验证一次（val_check_interval优先级更高）
    limit_val_batches: float = 0.1
    vaild_image_num: int = 4  # 验证时生成的图像数量

    # 检查点保存策略
    save_every_n_epochs: int = 5
    keep_top_k_checkpoints: int = -1
    monitor_metric: str = "train_loss"
    train_batch_size: int = 1
    vaild_batch_size: int = 1
    test_batch_size: int = 1

    # 数据加载器配置
    dataloader_num_workers: int = 0

    # 关键词配置
    style_keyword_num: int = 10
    target_keyword_num: int = 10  # 添加缺失的参数

    # AdamW优化器参数
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    adam_weight_decay: float = 0.01

    # 学习率调度器参数
    lr_warmup_steps: int = 500
    lr_scheduler: str = "linear"


@dataclass
class DataConfig:
    """数据配置类"""
    scene: str = "movie"
    dataset_mode: str = "train"
    dataset_base_path: str = "/data-nfs/gpu3/.tmp/data/"
    num_negatives: int = 1
    use_augmentation: bool = True
    augmentation_factor: int = 2
    num_workers: int = 0
    pin_memory: bool = False
    shuffle: bool = True
    tmdb_api_key: str = ""

    # 数据集划分比例配置
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    random_seed: int = 2025

    # 缓存路径
    image_dir: str = ""
    reference_dir: str = ""
    cache_dir: str = ""
    valid_data_path: str = ""

    # movielens 数据加载路径
    movie_path: str = ""
    rating_path: str = ""
    link_path: str = ""
    user_summary_path: str = ""
    movie_info_path: str = ""

    # POG 数据加载路径
    outfit_data_path: str = ""
    item_data_path: str = ""
    user_data_path: str = ""

    # 构造数据集路径
    constructed_data_path: str = ""

@dataclass
class DistributedConfig:
    """分布式配置类"""
    devices: int = 4
    accelerator: str = "gpu"
    strategy: str = "ddp"
    precision: str = "bf16-mixed"
    sync_batchnorm: bool = True
    find_unused_parameters: bool = False

@dataclass
class LoggingConfig:
    """日志配置类"""
    output_dir: str = "./outputs"
    checkpoints_dir: str = ""
    logs_dir: str = "./log"
    tensorboard_log_dir: str = ""
    log_dir: str = ""  # TensorBoard日志目录
    log_every_n_steps: int = 10
    print_level: str = "INFO"
    monitor_memory: bool = False
    log_validation_samples: bool = False
    validation_sample_every_n_epochs: int = 10
    max_validation_samples: int = 1
    enable_version_management: bool = True  # 启用版本管理
    auto_version: bool = True  # 自动版本号

    def __post_init__(self):
        if not self.checkpoints_dir:
            self.checkpoints_dir = os.path.join(self.output_dir, "checkpoints")
        if not self.tensorboard_log_dir:
            self.tensorboard_log_dir = os.path.join(self.output_dir, "tensorboard")
        if not self.log_dir:
            self.log_dir = self.tensorboard_log_dir


@dataclass
class EnvironmentConfig:
    """环境配置类"""
    python_path: str = "/home/ud202481595/pmg"
    seed: int = 42
    deterministic: bool = True
    benchmark: bool = False
    memory_cleanup_threshold: float = 0.95
    aggressive_cleanup: bool = False


@dataclass
class ResumeConfig:
    """恢复训练配置类"""
    auto_resume: bool = True
    resume_from_checkpoint: Optional[str] = None
    prefer_latest: bool = False
    strict_loading: bool = False
    reset_optimizer: bool = False
    reset_lr_scheduler: bool = False


@dataclass
class PathsConfig:
    """路径占位符配置类"""
    # 允许任意路径键
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)

@dataclass
class ConfigManager:
    """
    统一配置管理器 - Dataclass版本
    """
    model: ModelConfig
    training: TrainingConfig
    data: DataConfig
    distributed: DistributedConfig
    logging: LoggingConfig
    environment: EnvironmentConfig
    resume: ResumeConfig
    paths: Optional[PathsConfig] = None
    raw_config: Dict[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'ConfigManager':
        """从字典递归创建ConfigManager实例"""

        # A helper function to recursively build dataclass instances
        def _build_dataclass(dc_type, data):
            # Handle Optional types
            origin = get_origin(dc_type)
            if origin is Union:
                type_args = get_args(dc_type)
                if type(None) in type_args and len(type_args) == 2:
                    # It's an Optional type, extract the non-None type
                    dc_type = next(t for t in type_args if t is not type(None))
                    if data is None:
                        return None

            if not is_dataclass(dc_type) or not isinstance(data, dict):
                # Handle type conversion for basic types
                if dc_type == int and isinstance(data, str):
                    try:
                        return int(data)
                    except ValueError:
                        return data
                elif dc_type == float and isinstance(data, str):
                    try:
                        return float(data)
                    except ValueError:
                        return data
                elif dc_type == bool and isinstance(data, str):
                    return data.lower() in ('true', '1', 'yes', 'on')
                return data

            field_types = get_type_hints(dc_type)
            kwargs = {}
            for f in fields(dc_type):
                if f.name in data:
                    kwargs[f.name] = _build_dataclass(field_types[f.name], data[f.name])
            return dc_type(**kwargs)

        # Create a deep copy to avoid modifying the original dict
        config_copy = json.loads(json.dumps(config_dict))

        # Instantiate the ConfigManager dataclass
        field_types = get_type_hints(cls)
        init_kwargs = {}
        for f in fields(cls):
            if f.name in config_copy:
                 init_kwargs[f.name] = _build_dataclass(field_types[f.name], config_copy[f.name])

        # Store the raw config for reference
        init_kwargs['raw_config'] = config_dict

        return cls(**init_kwargs)

    def _create_directories(self):
        """创建必要的目录"""
        directories = [
            self.logging.output_dir,
            self.logging.checkpoints_dir,
            self.logging.logs_dir,
            self.logging.tensorboard_log_dir
        ]
        for directory in filter(None, directories):
            os.makedirs(directory, exist_ok=True)

    def to_dict(self) -> Dict[str, Any]:
        """返回原始配置字典"""
        return self.raw_config

    def validate_config(self) -> List[str]:
        """验证配置的完整性和有效性"""
        errors = []
        if not os.path.exists(self.model.llama_model_path):
            errors.append(f"LLaMA模型路径不存在: {self.model.llama_model_path}")
        if not os.path.exists(self.model.sd_model_id):
            errors.append(f"Stable Diffusion模型路径不存在: {self.model.sd_model_id}")
        if not os.path.exists(self.data.dataset_base_path):
            errors.append(f"数据集基础路径不存在: {self.data.dataset_base_path}")
        if not os.path.exists(self.data.user_summary_path):
            errors.append(f"用户偏好总结路径不存在: {self.data.user_summary_path}")
        if not os.path.exists(self.data.movie_info_path):
            errors.append(f"电影信息路径不存在: {self.data.movie_info_path}")
        if not os.path.exists(self.data.image_dir):
            errors.append(f"海报路径不存在: {self.data.image_dir}")
        if not os.path.exists(self.data.reference_dir):
            errors.append(f"参考路径不存在: {self.data.reference_dir}")
        if not os.path.exists(self.data.cache_dir):
            errors.append(f"嵌入缓存路径不存在: {self.data.cache_dir}")
        if not os.path.exists(self.data.movie_path):
            errors.append(f"电影路径不存在: {self.data.movie_path}")
        if not os.path.exists(self.data.rating_path):
            errors.append(f"评分路径不存在: {self.data.rating_path}")
        if not os.path.exists(self.data.link_path):
            errors.append(f"链接路径不存在: {self.data.link_path}")
        if not os.path.exists(self.data.info_path):
            errors.append(f"信息路径不存在: {self.data.info_path}")
        if not os.path.exists(self.data.image_data_path):
            errors.append(f"图片数据路径不存在: {self.data.image_data_path}")
        if not os.path.exists(self.data.valid_data_path):
            errors.append(f"验证数据路径不存在: {self.data.valid_data_path}")

        return errors

    def print_config_summary(self):
        """打印配置摘要"""
        print("=" * 60)
        print("PMG Combined Configuration Summary")
        print("=" * 60)
        # Simple print, can be improved to print nested structures
        for config_group in fields(self):
            if config_group.name not in ['raw_config', 'paths']:
                print(f"--- {config_group.name.capitalize()} Config ---")
                group_instance = getattr(self, config_group.name)
                if group_instance:
                    for f in fields(group_instance):
                        print(f"  {f.name}: {getattr(group_instance, f.name)}")
        print("=" * 60)


def load_config_from_file(config_path: str) -> 'ConfigManager':
    """
    Loads a configuration from a YAML or JSON file.
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found at: {config_path}")

    if config_path.endswith('.yaml') or config_path.endswith('.yml'):
        with open(config_path, 'r', encoding='utf-8') as f:
            config_dict = yaml.safe_load(f)
    elif config_path.endswith('.json'):
        with open(config_path, 'r', encoding='utf-8') as f:
            config_dict = json.load(f)
    else:
        raise ValueError("Unsupported config file format. Use .yaml, .yml, or .json")

    # Resolve path placeholders before creating the ConfigManager instance
    config_dict = _resolve_placeholders(config_dict)

    return ConfigManager.from_dict(config_dict)


def create_config_template(output_path: str, format: str = 'yaml'):
    """
    创建配置文件模板

    Args:
        output_path: 输出路径
        format: 格式，'yaml' 或 'json'
    """
    template = {
        'model': {
            'llama_model_path': '/path/to/llama/model',
            'sd_model_id': '/path/to/sd/model',
            'num_image_prompt': 8,
            'num_prefix_prompt': 8,
            'num_inference_steps': 40,
            'precision': 'bfloat16'
        },
        'training': {
            'batch_size': 1,
            'learning_rate': 1e-5,
            'max_epochs': 100
        },
        'data': {
            'scene': 'movie',
            'dataset_base_path': '/data/path'
        },
        'distributed': {
            'devices': 4,
            'accelerator': 'gpu',
            'strategy': 'ddp'
        },
        'logging': {
            'output_dir': '/output/path'
        },
        'environment': {
            'seed': 42
        }
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        if format.lower() == 'json':
            json.dump(template, f, indent=2, ensure_ascii=False)
        else:
            yaml.dump(template, f, default_flow_style=False, allow_unicode=True)