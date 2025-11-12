#!/usr/bin/env python3
"""
随机种子设置工具
提供全面的随机种子固定功能，确保训练的完全可复现性
"""

import os
import random
import numpy as np
import torch
import torch.backends.cudnn as cudnn
from typing import Dict, Any, Optional
from pmg.modules.config_manager import EnvironmentConfig


def set_global_seed(seed: int, deterministic: bool = True, benchmark: bool = False):
    """
    设置全局随机种子，确保完全可复现性

    Args:
        seed: 随机种子值
        deterministic: 是否启用确定性算法
        benchmark: 是否启用CUDNN benchmark（与deterministic冲突）
    """
    # Python内置random模块
    random.seed(seed)

    # NumPy随机种子
    np.random.seed(seed)

    # PyTorch随机种子
    torch.manual_seed(seed)

    # CUDA随机种子
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # 多GPU情况

    # 设置确定性算法
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        cudnn.deterministic = True
        cudnn.benchmark = False

        # 设置环境变量确保完全确定性
        os.environ['PYTHONHASHSEED'] = str(seed)
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    else:
        cudnn.benchmark = benchmark

    print(f"✓ Global seed set to {seed} (deterministic={deterministic}, benchmark={benchmark})")


def set_detailed_seeds(seed_config: Dict[str, int]):
    """
    根据详细配置设置各个组件的随机种子

    Args:
        seed_config: 包含各组件种子的字典
    """
    # Python内置random
    if 'python_seed' in seed_config:
        random.seed(seed_config['python_seed'])
        os.environ['PYTHONHASHSEED'] = str(seed_config['python_seed'])

    # NumPy
    if 'numpy_seed' in seed_config:
        np.random.seed(seed_config['numpy_seed'])

    # PyTorch
    if 'torch_seed' in seed_config:
        torch.manual_seed(seed_config['torch_seed'])

    # CUDA
    if 'cuda_seed' in seed_config and torch.cuda.is_available():
        torch.cuda.manual_seed(seed_config['cuda_seed'])
        torch.cuda.manual_seed_all(seed_config['cuda_seed'])

    print(f"✓ Detailed seeds configured: {seed_config}")


def get_generator(seed: int, device: Optional[str] = None) -> torch.Generator:
    """
    创建指定种子的随机数生成器

    Args:
        seed: 随机种子
        device: 设备类型 ('cpu', 'cuda'等)

    Returns:
        配置好的随机数生成器
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return generator


def create_dataloader_generator(seed: int) -> torch.Generator:
    """
    为DataLoader创建随机数生成器

    Args:
        seed: 随机种子

    Returns:
        用于DataLoader的随机数生成器
    """
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def setup_reproducible_environment(environment_config: EnvironmentConfig):
    """
    根据环境配置设置可复现的训练环境

    Args:
        environment_config: 环境配置对象
    """
    # 设置全局种子
    set_global_seed(
        seed=environment_config.seed,
        deterministic=environment_config.deterministic,
        benchmark=environment_config.benchmark
    )

    print("✓ Reproducible environment setup completed")


def verify_reproducibility(model, sample_input, num_runs: int = 3):
    """
    验证模型输出的可复现性

    Args:
        model: 要测试的模型
        sample_input: 样本输入
        num_runs: 运行次数

    Returns:
        是否可复现
    """
    model.eval()
    outputs = []

    with torch.no_grad():
        for i in range(num_runs):
            # 重置随机状态
            torch.manual_seed(42)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(42)

            output = model(sample_input)
            outputs.append(output.clone())

    # 检查所有输出是否相同
    is_reproducible = True
    for i in range(1, num_runs):
        if not torch.allclose(outputs[0], outputs[i], atol=1e-6):
            is_reproducible = False
            break

    print(f"✓ Reproducibility test: {'PASSED' if is_reproducible else 'FAILED'}")
    return is_reproducible