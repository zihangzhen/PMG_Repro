#!/usr/bin/env python3
"""
PMG Combined Training Script

This script combines the inference/diffusion models from pmg_cr with the training
infrastructure from pmg_pt, while fixing the checkpoint saving/loading issues.
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Dict, Any
from datetime import datetime

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.strategies import DDPStrategy
from pytorch_lightning.utilities.rank_zero import rank_zero_info
import torch.multiprocessing as mp

# Import combined components
from pmg.trainer import PMGCombinedTrainer
from pmg.modules import (
    PrintLevel,
    PrintManager,
    RealTimeMonitoringCallback,
    ConfigManager,
    load_config_from_file
)
from pmg.modules.cache import NoOpCacher, PMGCacher
from pmg.datasets import create_dataloaders
from pmg.models import load_llama_model, SDPipeline
from pmg.utils.seed_utils import setup_reproducible_environment, verify_reproducibility


def create_callbacks(config_manager: ConfigManager):
    """Create training callbacks"""
    callbacks = []

    # Model checkpoint callback (PyTorch Lightning)
    checkpoint_callback = ModelCheckpoint(
        dirpath=config_manager.logging.checkpoints_dir,
        # filename='pmg-{epoch:02d}-{val_loss:.2f}',
        filename='pmg-{epoch:02d}={train_loss:.2f}',
        monitor=config_manager.training.monitor_metric,
        save_top_k=config_manager.training.keep_top_k_checkpoints,
        mode='min',
        save_last=True,
        every_n_epochs=config_manager.training.save_every_n_epochs
    )
    callbacks.append(checkpoint_callback)

    # Early stopping
    # early_stop_callback = EarlyStopping(
    #     monitor=config_manager.training.monitor_metric,
    #     min_delta=0.001,
    #     patience=10,
    #     verbose=True,
    #     mode='min'
    # )
    # callbacks.append(early_stop_callback)

    # if config_manager.logging.log_every_n_steps:
    #     realtimeMonitoring_callback = RealTimeMonitoringCallback(config_manager.logging.log_every_n_steps)
    # callbacks.append(realtimeMonitoring_callback)

    return callbacks


def create_logger(config_manager: ConfigManager, resume_path=None, mode="train"):
    """Create TensorBoard logger with version management"""
    log_dir = config_manager.logging.log_dir

    # Create log directory if it doesn't exist
    os.makedirs(log_dir, exist_ok=True)

    # Version management logic
    if resume_path and config_manager.logging.enable_version_management and mode == "train":
        # Extract version from existing TensorBoard logs if resuming training
        try:
            # Look for existing version directories in log_dir/pmg/
            pmg_log_dir = os.path.join(log_dir, "pmg")
            if os.path.exists(pmg_log_dir):
                # Find the latest version directory
                version_dirs = [d for d in os.listdir(pmg_log_dir) if d.startswith('version_')]
                if version_dirs:
                    # Extract version numbers and find the latest
                    versions = [int(d.split('_')[1]) for d in version_dirs if d.split('_')[1].isdigit()]
                    if versions:
                        version = max(versions)  # Continue with the latest version
                    else:
                        version = None
                else:
                    version = None
            else:
                version = None
        except Exception as e:
            print(f"Warning: Could not determine version from existing logs: {e}")
            version = None
    else:
        # Create new version based on mode
        if mode == "test":
            # For test mode, always create a new timestamped version
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            version = f"test_{timestamp}"
            print(f"Creating new test version: {version}")
        elif config_manager.logging.auto_version:
            # Let PyTorch Lightning auto-assign version for training
            version = None
        else:
            # Use timestamp-based version for training
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            version = f"train_{timestamp}"

    logger = TensorBoardLogger(
        save_dir=log_dir,
        name="pmg",
        version=version,
        default_hp_metric=False
    )

    return logger


def create_trainer(config_manager: ConfigManager, callbacks, logger=None):
    """Create PyTorch Lightning trainer"""
    distributed_config = config_manager.distributed
    training_config = config_manager.training

    # Initialize trainer
    strategy = distributed_config.strategy
    if distributed_config.devices > 1 and distributed_config.strategy == 'ddp':
        # Use DDP strategy with find_unused_parameters=True for multi-GPU training
        # to avoid errors when some parameters are not used in the forward pass.
        strategy = DDPStrategy(
            find_unused_parameters=distributed_config.find_unused_parameters  # 设置为False避免性能警告
        )
        print("Using DDPStrategy with find_unused_parameters=False for multi-GPU training.")

    # 参考pmg_pt的Trainer配置，优化显存使用
    trainer_kwargs = {
        # Device settings
        'accelerator': distributed_config.accelerator,
        'devices': distributed_config.devices,
        'strategy': strategy,
        'precision': distributed_config.precision,

        # Training settings
        'max_epochs': training_config.max_epochs,
        'gradient_clip_val': training_config.gradient_clip_val,
        'accumulate_grad_batches': training_config.accumulate_grad_batches,

        # Validation settings
        'val_check_interval': training_config.val_check_interval,
        'check_val_every_n_epoch': training_config.check_val_every_n_epoch,
        'limit_val_batches': training_config.limit_val_batches,

        # Logging
        'logger': logger,
        'callbacks': callbacks,
        'log_every_n_steps': config_manager.logging.log_every_n_steps,

        # Performance
        'sync_batchnorm': distributed_config.sync_batchnorm,

        # Reproducibility
        'deterministic': config_manager.environment.deterministic,

        # 显存优化设置
        'enable_progress_bar': False,  # 禁用默认进度条避免输出冲突
        'enable_model_summary': False, # 禁用模型摘要节省内存
        'enable_checkpointing': True,   # 启用checkpointing以支持ModelCheckpoint回调
        'detect_anomaly': False,       # 禁用异常检测节省显存
        'benchmark': True,             # 启用CUDNN benchmark
    }

    trainer = pl.Trainer(**trainer_kwargs)

    return trainer


def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description='PMG Combined Training')
    parser.add_argument('--config', type=str, default='pmg/config/config.yaml',
                       help='Path to configuration file (supports YAML and JSON)')
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'test'],
                       help='Mode to run: train or test')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')
    parser.add_argument('--constructed-data-path', type=str, default=None,
                       help='Path to constructed dataset file (overrides config file setting)')
    parser.add_argument('--validate-config', action='store_true',
                       help='Validate configuration and exit')
    parser.add_argument('--print-config', action='store_true',
                       help='Print configuration summary and exit')

    args = parser.parse_args()

    try:
        # 使用统一配置管理器加载配置
        print("Loading configuration...")
        config_manager = load_config_from_file(args.config)
        print(f"✓ Configuration loaded from: {args.config}")

        # 处理命令行传入的constructed_data_path参数
        if args.constructed_data_path:
            config_manager.data.constructed_data_path = args.constructed_data_path
            print(f"✓ Constructed data path overridden by command line: {args.constructed_data_path}")
        elif config_manager.data.constructed_data_path:
            print(f"✓ Using constructed data path from config: {config_manager.data.constructed_data_path}")
        else:
            print("✓ No constructed data path specified, using standard dataset loading")

        # 设置随机种子环境
        setup_reproducible_environment(config_manager.environment)
        print("Advanced reproducible environment setup completed")

        # 记录随机种子信息
        if hasattr(config_manager.environment, 'seed'):
            print(f"Random seed: {config_manager.environment.seed}")
        if hasattr(config_manager.environment, 'deterministic'):
            print(f"Deterministic mode: {config_manager.environment.deterministic}")

        # 验证配置
        if args.validate_config or args.print_config:
            validation_errors = config_manager.validate_config()
            if validation_errors:
                print("❌ Configuration validation failed:")
                for error in validation_errors:
                    print(f"  - {error}")
                sys.exit(1)
            else:
                print("✓ Configuration validation passed")

            if args.print_config:
                config_manager.print_config_summary()

            if args.validate_config:
                sys.exit(0)

        # 创建print manager
        print_level = PrintLevel[config_manager.logging.print_level]
        printer = PrintManager(print_level)

        printer.print_info("Starting PMG Combined Training")
        printer.print_info(f"Configuration loaded from: {args.config}")
        printer.print_info(f"Mode: {args.mode}")

        # 初始化缓存器
        if hasattr(config_manager.data, 'constructed_data_path') and config_manager.data.constructed_data_path:
            printer.print_info("检测到构造数据集，使用NoOpCacher")
            cacher = NoOpCacher(config_manager.data.cache_dir, printer, use_memory_first=True)
        else:
            printer.print_info("使用标准缓存系统")
            cacher = PMGCacher(config_manager.data.cache_dir, printer, use_memory_first=True)

        cacher.set_scene(config_manager.data.scene)

        # 数据加载
        train_loader, val_loader, test_loader = create_dataloaders(
            config_manager,
            print_level,
            constructed_data_path=config_manager.data.constructed_data_path,
            cacher=cacher
        )
        printer.print_info("Data loading completed")

        # 创建模型
        model = PMGCombinedTrainer(
            config_manager=config_manager,
            train_reader=train_loader,
            eval_reader=val_loader,
            test_reader=test_loader,
            print_level=print_level,
            cacher=cacher
        )
        printer.print_info("Model creation completed")

        # 处理恢复训练
        resume_path = None
        if args.resume:
            resume_path = args.resume
        elif config_manager.resume.auto_resume:
            # 查找最新的检查点
            checkpoint_dir = Path(config_manager.logging.checkpoints_dir)
            if checkpoint_dir.exists():
                # 查找last.ckpt
                last_ckpt = checkpoint_dir / "last.ckpt"
                if last_ckpt.exists():
                    resume_path = str(last_ckpt)

        if resume_path:
            printer.print_info(f"Resuming from checkpoint: {resume_path}")
        else:
            printer.print_info("Starting training from scratch")

        # 创建logger
        logger = create_logger(config_manager, resume_path, args.mode)
        printer.print_info(f"TensorBoard logger created: {logger.log_dir}")
        printer.print_info(f"Running in {args.mode} mode")

        # 创建回调函数
        callbacks = create_callbacks(config_manager)
        printer.print_info("Callbacks creation completed")

        # 创建训练器
        trainer = create_trainer(config_manager, callbacks, logger)
        printer.print_info("Trainer creation completed")

        # 开始训练或测试
        if args.mode == 'train':
            trainer.fit(model, train_loader, val_loader, ckpt_path=resume_path)
        elif args.mode == 'test':
            trainer.test(model, test_loader, ckpt_path=resume_path)

        printer.print_success("Training completed successfully!")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


def _setup_multiprocessing():
    """Setup multiprocessing for PyTorch Lightning compatibility"""
    import multiprocessing as mp

    # Set multiprocessing start method to 'spawn' for compatibility with PyTorch Lightning
    # Only set if not already set to avoid conflicts
    try:
        if mp.get_start_method(allow_none=True) is None:
            mp.set_start_method('spawn', force=True)
    except RuntimeError:
        # Start method already set, continue
        pass


if __name__ == '__main__':
    # Fix for PyTorch Lightning multiprocessing
    # This prevents the "module '__main__' has no attribute '__spec__'" error
    _setup_multiprocessing()

    main()