#!/bin/bash

#SBATCH --job-name=pmg_train
#SBATCH --partition=debug
#SBATCH --nodelist=GPU3
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --time=1-00:00:00
#SBATCH --mem=64G
#SBATCH --qos=normal
#SBATCH --output=logs/slurm-%j.log
#SBATCH --error=logs/slurm-%j.log

# PMG Training Script
# This script runs the combined PMG training with proper environment setup using SLURM

set -e  # Exit on any error

# ========================
# Environment Setup
# ========================

echo "🚀 Starting PMG Combined Training (SBATCH)"
echo "==========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPUs: $SLURM_GPUS_PER_NODE"
echo ""

# 分布式训练环境变量, 随机端口
export MASTER_ADDR="localhost"
export MASTER_PORT=$(shuf -i 12300-65535 -n 1)

# Set environment variables
export PYTHONUNBUFFERED=1 # 无缓存输出，实时打印日志
export PYTHONPATH="/home/ud202481595/pmg:$PYTHONPATH"
# CUDA_VISIBLE_DEVICES will be set by SLURM automatically
# But we can override if needed
if [ -z "$CUDA_VISIBLE_DEVICES" ]; then
    export CUDA_VISIBLE_DEVICES="0,1"
fi

# ========================
# Configuration
# ========================

# Default configuration
CONFIG_FILE="/home/ud202481595/pmg/pmg/config/config.yaml"
MODE="train"
RESUME_PATH=""

# Get OUTPUT_DIR from config file
OUTPUT_DIR=$(python -c "
import yaml
import os
with open('$CONFIG_FILE', 'r') as f:
    config = yaml.safe_load(f)
# Replace placeholders in output_dir
output_dir = config['logging']['output_dir']
for key, value in config['paths'].items():
    output_dir = output_dir.replace('{' + key + '}', value)
print(output_dir)
")
echo "📁 Output directory: $OUTPUT_DIR"

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --config)
            CONFIG_FILE="$2"
            shift 2
            ;;
        --mode)
            MODE="$2"
            shift 2
            ;;
        --resume)
            RESUME_PATH="$2"
            shift 2
            ;;
        --devices)
            DEVICES="$2"
            export CUDA_VISIBLE_DEVICES="$2"
            shift 2
            ;;
        --help)
            echo "Usage: sbatch $0 [OPTIONS]"
            echo "Options:"
            echo "  --config PATH     Path to configuration file (default: config/config.yaml)"
            echo "  --mode MODE       Mode to run: train or test (default: train)"
            echo "  --resume PATH     Path to checkpoint to resume from"
            echo "  --devices DEVICES Comma-separated list of GPU devices (default: auto from SLURM)"
            echo "  --help           Show this help message"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# ========================
# SLURM Information
# ========================

echo "📊 SLURM Job Information:"
echo "   Job ID: $SLURM_JOB_ID"
echo "   Job Name: $SLURM_JOB_NAME"
echo "   Partition: $SLURM_JOB_PARTITION"
echo "   Node List: $SLURM_NODELIST"
echo "   Number of Nodes: $SLURM_JOB_NUM_NODES"
echo "   Tasks per Node: $SLURM_NTASKS_PER_NODE"
echo "   GPUs per Node: $SLURM_GPUS_PER_NODE"
echo "   QOS: $SLURM_JOB_QOS"
echo ""

# ========================
# System Information
# ========================

echo "📊 System Information:"
echo "   Python: $(python --version)"
echo "   PyTorch: $(python -c 'import torch; print(torch.__version__)')"
echo "   PyTorch Lightning: $(python -c 'import pytorch_lightning; print(pytorch_lightning.__version__)')"
echo "   CUDA Available: $(python -c 'import torch; print(torch.cuda.is_available())')"
echo "   GPU Count: $(python -c 'import torch; print(torch.cuda.device_count())')"
echo "   CUDA Devices: $CUDA_VISIBLE_DEVICES"
echo "   Configuration: $CONFIG_FILE"
echo "   Mode: $MODE"

if [ ! -z "$RESUME_PATH" ]; then
    echo "   Resume Path: $RESUME_PATH"
fi

echo ""

# ========================
# Training Execution
# ========================

echo "🏋️ Starting Training..."
echo "========================="

# Construct the training command
CMD="python /home/ud202481595/pmg/pmg/main.py"
CMD="$CMD --config $CONFIG_FILE"
CMD="$CMD --mode $MODE"

if [ ! -z "$RESUME_PATH" ]; then
    CMD="$CMD --resume $RESUME_PATH"
fi

# Log the command
echo "Running command: $CMD"
echo "Start time: $(date)"
echo ""

# Execute the training
$CMD

# ========================
# Post-training Summary
# ========================

echo ""
echo "🎉 Training Completed!"
echo "====================="
echo "   Job ID: $SLURM_JOB_ID"
echo "   End time: $(date)"
echo "   Output Directory: $OUTPUT_DIR"
echo "   Checkpoints: $OUTPUT_DIR/checkpoints"
echo "   Logs: $OUTPUT_DIR/logs"
echo "   TensorBoard: $OUTPUT_DIR/tensorboard"
echo "   SLURM Logs: $OUTPUT_DIR/logs/slurm-$SLURM_JOB_ID.out"
echo ""
echo "To view TensorBoard logs, run:"
echo "   tensorboard --logdir $OUTPUT_DIR/tensorboard"
echo ""
echo "To resume training from a checkpoint, run:"
echo "   sbatch $0 --resume $OUTPUT_DIR/checkpoints/latest.ckpt"
echo ""