#!/bin/bash

# PMG Combined Training Script
# This script runs the combined PMG training with proper environment setup
# srun -p debug --nodelist=GPU2 --nodes=1 --gres=gpu:2 --time=1-00:00:00 --qos=normal bash pmg/run_train.sh
# -m pdb
# srun -p debug --nodelist=GPU3 --nodes=1 --gres=gpu:2 --time=1-00:00:00 --mem=128G --qos=normal --pty bash pmg/run_train.sh

set -e  # Exit on any error

# ========================
# Environment Setup
# ========================

echo "🚀 Starting PMG Combined Training"
echo "================================="

# Set environment variables
export MASTER_ADDR="localhost"
export MASTER_PORT="12556"

export PYTHONPATH="/home/ud202481595/pmg:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES="0,1,2,3"

# ========================
# Configuration
# ========================

# Default configuration
CONFIG_FILE="/home/ud202481595/pmg/pmg/config/config.yaml"
MODE="train"
RESUME_PATH=""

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
            echo "Usage: $0 [OPTIONS]"
            echo "Options:"
            echo "  --config PATH     Path to configuration file (default: config/config.yaml)"
            echo "  --mode MODE       Mode to run: train or test (default: train)"
            echo "  --resume PATH     Path to checkpoint to resume from"
            echo "  --devices DEVICES Comma-separated list of GPU devices (default: 0,1,2,3)"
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
# Read OUTPUT_DIR from Config
# ========================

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
echo "   Output Directory: $OUTPUT_DIR"

if [ ! -z "$RESUME_PATH" ]; then
    echo "   Resume Path: $RESUME_PATH"
fi

echo ""

# ========================
# Dependency Check
# ========================

# echo "🔍 Checking Dependencies..."

# Check if required packages are installed
# python -c "
# import sys
# required_packages = [
#     'torch', 'pytorch_lightning', 'transformers', 'diffusers',
#     'PIL', 'numpy', 'yaml', 'lpips', 'torchmetrics'
# ]

# missing_packages = []
# for package in required_packages:
#     try:
#         __import__(package)
#         print(f'✅ {package}')
#     except ImportError:
#         missing_packages.append(package)
#         print(f'❌ {package} - MISSING')

# if missing_packages:
#     print(f'Missing packages: {missing_packages}')
#     sys.exit(1)
# else:
#     print('✅ All dependencies satisfied')
# "

# echo ""

# ========================
# Configuration Validation
# ========================

# echo "🔧 Validating Configuration..."

# if [ ! -f "$CONFIG_FILE" ]; then
#     echo "❌ Configuration file not found: $CONFIG_FILE"
#     exit 1
# fi

# # Validate configuration
# python -c "
# import yaml
# import sys

# try:
#     with open('$CONFIG_FILE', 'r') as f:
#         config = yaml.safe_load(f)

#     # Check required sections
#     required_sections = ['model', 'training', 'data', 'distributed', 'logging']
#     for section in required_sections:
#         if section not in config:
#             print(f'❌ Missing required section: {section}')
#             sys.exit(1)

#     print('✅ Configuration validated successfully')

#     # Print key settings
#     print(f'   Model: LLaMA + Stable Diffusion')
#     print(f'   Batch Size: {config[\"training\"][\"batch_size\"]}')
#     print(f'   Learning Rate: {config[\"training\"][\"learning_rate\"]}')
#     print(f'   Max Epochs: {config[\"training\"][\"max_epochs\"]}')
#     print(f'   Devices: {config[\"distributed\"][\"devices\"]}')
#     print(f'   Precision: {config[\"distributed\"][\"precision\"]}')

# except Exception as e:
#     print(f'❌ Configuration validation failed: {e}')
#     sys.exit(1)
# "

# echo ""

# ========================
# Data Validation
# ========================

# echo "📁 Validating Data Paths..."

# python -c "
# import yaml
# import os
# import sys

# with open('$CONFIG_FILE', 'r') as f:
#     config = yaml.safe_load(f)

# data_config = config['data']

# # Check data paths
# paths_to_check = [
#     ('dataset_base_path', data_config.get('dataset_base_path')),
#     ('user_summary_path', data_config.get('user_summary_path')),
#     ('movie_info_path', data_config.get('movie_info_path')),
#     ('image_dir', data_config.get('image_dir')),
# ]

# all_good = True
# for name, path in paths_to_check:
#     if path and os.path.exists(path):
#         print(f'✅ {name}: {path}')
#     else:
#         print(f'⚠️  {name}: {path} - NOT FOUND')
#         # Don't fail for missing paths, just warn
#         # all_good = False

# if all_good:
#     print('✅ Data paths validated')
# else:
#     print('⚠️  Some data paths missing - training may fail')
# "

# echo ""

# ========================
# Training Execution
# ========================

echo "🏋️ Starting Training..."
echo "========================="

# Construct the training command
CMD="python /home/ud202481595/pmg/pmg/main.py"
# CMD="python /home/ud202481595/pmg/pmg/main.py"
CMD="$CMD --config $CONFIG_FILE"
CMD="$CMD --mode $MODE"

if [ ! -z "$RESUME_PATH" ]; then
    CMD="$CMD --resume $RESUME_PATH"
fi

# Log the command
echo "Running command: $CMD"
echo ""

# Execute the training
$CMD

# ========================
# Post-training Summary
# ========================

echo ""
echo "🎉 Training Completed!"
echo "====================="
echo "   Output Directory: $OUTPUT_DIR"
echo "   Checkpoints: $OUTPUT_DIR/checkpoints"
echo "   Logs: $OUTPUT_DIR/logs"
echo "   TensorBoard: $OUTPUT_DIR/tensorboard"
echo ""
echo "To view TensorBoard logs, run:"
echo "   tensorboard --logdir $OUTPUT_DIR/tensorboard"
echo ""
echo "To resume training from a checkpoint, run:"
echo "   $0 --resume $OUTPUT_DIR/checkpoints/latest.ckpt"
echo ""