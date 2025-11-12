import os
import math
import torch
import numpy as np
from tqdm import tqdm
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from diffusers.optimization import get_scheduler


def safe_convert_to_tensor(data, device=None, data_name="data"):
    """
    安全地将各种类型的数据转换为PyTorch张量

    Args:
        data: 要转换的数据，可以是numpy数组、列表、元组或已经是张量
        device: 目标设备，如果为None则不移动设备
        data_name: 数据名称，用于错误信息

    Returns:
        torch.Tensor: 转换后的张量

    Raises:
        TypeError: 如果数据类型不支持转换
    """
    if isinstance(data, torch.Tensor):
        # 如果已经是张量，确保在正确的设备上
        if device is not None:
            data = data.to(device)
        return data
    elif isinstance(data, np.ndarray):
        # numpy数组转换为张量
        # 处理numpy标量对象（从.npz文件加载时可能出现）
        if data.ndim == 0:
            # 0维数组需要先转换为标量
            data = data.item()
            tensor = torch.tensor(data)
        else:
            tensor = torch.from_numpy(data)
        if device is not None:
            tensor = tensor.to(device)
        return tensor
    elif isinstance(data, (list, tuple)):
        # 列表或元组转换为张量
        try:
            if device is not None:
                tensor = torch.tensor(data, device=device)
            else:
                tensor = torch.tensor(data)
            return tensor
        except Exception as e:
            raise TypeError(f"Failed to convert {data_name} (list/tuple) to tensor: {e}")
    else:
        raise TypeError(f"Unsupported type for {data_name}: {type(data)}. Expected torch.Tensor, numpy.ndarray, list, or tuple.")


def safe_convert_embeddings_dict(embeddings_dict, device=None):
    """
    安全地转换嵌入字典中的所有值为张量

    Args:
        embeddings_dict: 包含嵌入数据的字典
        device: 目标设备

    Returns:
        dict: 转换后的嵌入字典

    Raises:
        Exception: 如果转换失败
    """
    converted_dict = {}

    for key, value in embeddings_dict.items():
        try:
            converted_dict[key] = safe_convert_to_tensor(value, device, f"embeddings['{key}']")
        except Exception as e:
            raise Exception(f"Failed to convert embeddings['{key}']: {e}")

    return converted_dict


def setup_optimizer_and_scheduler(model, train_dataloader, training_config):
    """设置优化器和学习率调度器"""

    # 创建AdamW优化器
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config.learning_rate,
        betas=(getattr(training_config, 'adam_beta1', 0.9),
               getattr(training_config, 'adam_beta2', 0.999)),
        weight_decay=getattr(training_config, 'adam_weight_decay', 0.01),
        eps=getattr(training_config, 'adam_epsilon', 1e-8)
    )

    # 计算训练步数
    overrode_max_train_steps = False
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / training_config.accumulate_grad_batches)

    if training_config.max_steps is None:
        training_config.max_steps = training_config.max_epochs * num_update_steps_per_epoch
        overrode_max_train_steps = True

    # 创建简单的线性学习率调度器
    lr_scheduler = get_scheduler(
        getattr(training_config, 'lr_scheduler', 'linear'),
        optimizer=optimizer,
        num_warmup_steps=getattr(training_config, 'lr_warmup_steps', 0) * training_config.accumulate_grad_batches,
        num_training_steps=training_config.max_steps * training_config.accumulate_grad_batches,
    )

    print(f"Created optimizer: AdamW with lr={training_config.learning_rate}")
    print(f"Created scheduler: {type(lr_scheduler).__name__}")

    return optimizer, lr_scheduler, overrode_max_train_steps


def calculate_gradient_norms(model):
    """
    计算模型的梯度范数

    Args:
        model: PyTorch模型，需要有named_parameters方法

    Returns:
        tuple: (total_grad_norm, param_count, grad_norms)
            - total_grad_norm: 总梯度范数
            - param_count: 有梯度的参数数量
            - grad_norms: 各组件的梯度范数字典
    """
    total_grad_norm = 0.0
    param_count = 0
    grad_norms = {}

    # Calculate gradient norms for inference model components
    if hasattr(model, 'named_parameters'):
        for name, param in model.named_parameters():
            if param.grad is not None:
                param_norm = param.grad.data.norm(2)
                total_grad_norm += param_norm.item() ** 2
                param_count += 1

                # Store individual component norms
                if 'prefix_encoder' in name:
                    if 'prefix_encoder' not in grad_norms:
                        grad_norms['prefix_encoder'] = 0.0
                    grad_norms['prefix_encoder'] += param_norm.item() ** 2
                elif 'mapping_layer' in name:
                    if 'mapping_layer' not in grad_norms:
                        grad_norms['mapping_layer'] = 0.0
                    grad_norms['mapping_layer'] += param_norm.item() ** 2
                elif 'trainable_prompt' in name:
                    if 'trainable_prompt' not in grad_norms:
                        grad_norms['trainable_prompt'] = 0.0
                    grad_norms['trainable_prompt'] += param_norm.item() ** 2

    # Calculate final gradient norms
    total_grad_norm = total_grad_norm ** 0.5
    for key in grad_norms:
        grad_norms[key] = grad_norms[key] ** 0.5

    return total_grad_norm, param_count, grad_norms