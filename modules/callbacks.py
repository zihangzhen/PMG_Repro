"""Callbacks and Logging Utilities for PyTorch Lightning Training.

This module contains:
1. PrintLevel & PrintManager: For leveled and colored console output.
2. RealTimeMonitoringCallback: A callback to log real-time test and validation results to TensorBoard.
3. MemoryCallback: A callback for memory monitoring during training.
"""
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import random
import gc
import psutil
from pytorch_lightning.callbacks import Callback
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.utilities.rank_zero import rank_zero_only
from enum import Enum


# ==============================================================================
# 1. Printing and Memory Management
# ==============================================================================
class PrintLevel(Enum):
    """Print level enumeration"""
    SILENT = 0
    ERROR = 1
    WARNING = 2
    INFO = 3
    DEBUG = 4


class PrintManager:
    """Print manager for controlling different levels of information output"""

    def __init__(self, level=PrintLevel.INFO):
        self.level = level
        self.level_prefixes = {
            PrintLevel.ERROR: "❌ [ERROR]",
            PrintLevel.WARNING: "⚠️ [WARNING]",
            PrintLevel.INFO: "ℹ️ [INFO]",
            PrintLevel.DEBUG: "🔍 [DEBUG]"
        }

    def set_level(self, level):
        self.level = level
        self.print_info(f"Print level set to: {level.name}")

    def _should_print(self, msg_level: PrintLevel):
        return self.level.value >= msg_level.value

    def _print_with_level(self, message, msg_level):
        if self._should_print(msg_level):
            prefix = self.level_prefixes.get(msg_level, "")
            print(f"{prefix} {message}")

    def print_error(self, message):
        self._print_with_level(message, PrintLevel.ERROR)

    def print_warning(self, message):
        self._print_with_level(message, PrintLevel.WARNING)

    def print_info(self, message):
        self._print_with_level(message, PrintLevel.INFO)

    def print_debug(self, message):
        self._print_with_level(message, PrintLevel.DEBUG)

    def print_success(self, message):
        if self._should_print(PrintLevel.INFO):
            print(f"✅ [SUCCESS] {message}")

    def print_progress(self, message):
        if self._should_print(PrintLevel.DEBUG):
            print(f"🔄 [PROGRESS] {message}")

    def progress(self, iterable, description="Progress", **kwargs):
        """Create a progress bar for iterables - wrapper around tqdm"""
        if self._should_print(PrintLevel.INFO):
            # Import tqdm here to avoid dependency issues
            from tqdm import tqdm
            return tqdm(iterable, desc=description, **kwargs)
        else:
            # If not printing info level, just return the iterable without progress bar
            return iterable


class RealTimeMonitoringCallback(Callback):
    """Callback for real-time test and validation monitoring"""

    def __init__(self, log_every_n_steps=100):
        self.log_every_n_steps = log_every_n_steps
        self.test_logger = None
        self.val_logger = None

    def on_test_start(self, trainer, pl_module):
        """Initialize logger on test start"""
        self.test_logger = TensorBoardLogger(
            save_dir=trainer.log_dir if hasattr(trainer, 'log_dir') else 'lightning_logs',
            name='test_monitoring'
        )

    def on_validation_start(self, trainer, pl_module):
        """Initialize logger on validation start"""
        self.val_logger = TensorBoardLogger(
            save_dir=trainer.log_dir if hasattr(trainer, 'log_dir') else 'lightning_logs',
            name='validation_monitoring'
        )

    @rank_zero_only
    def on_test_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        """Log test results after each batch"""
        if batch_idx % self.log_every_n_steps == 0:
            self._log_metrics(self.test_logger, outputs, batch_idx, 'test')

    @rank_zero_only
    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        """Log validation results after each batch"""
        if batch_idx % self.log_every_n_steps == 0:
            self._log_metrics(self.val_logger, outputs, batch_idx, 'val')

    def _log_metrics(self, logger, outputs, batch_idx, phase):
        """Log metrics for test or validation phase"""
        if logger is None:
            return

        try:
            if outputs and isinstance(outputs, dict):
                for key, value in outputs.items():
                    if isinstance(value, (int, float)):
                        logger.log_scalar(f'{phase}/{key}', value, batch_idx)
                    elif isinstance(value, torch.Tensor) and value.numel() == 1:
                        logger.log_scalar(f'{phase}/{key}', value.item(), batch_idx)

            logger.flush()

        except Exception as e:
            print(f"Error in {phase} monitoring: {e}")

    def on_test_end(self, trainer, pl_module):
        """Close test logger"""
        if self.test_logger:
            self.test_logger.close()
            self.test_logger = None

    def on_validation_end(self, trainer, pl_module):
        """Close validation logger"""
        if self.val_logger:
            self.val_logger.close()
            self.val_logger = None