#!/bin/bash

# PMG Combined Test Script
# This script runs the combined PMG testing with proper environment setup
# Usage: bash pmg/run_test.sh [OPTIONS]
# SLURM Usage: srun -p debug --nodelist=GPU3 --nodes=1 --gres=gpu:2 --time=1-00:00:00 --mem=128G --qos=normal bash pmg/run_test.sh

set -e  # Exit on any error

# ========================
# Environment Setup
# ========================

echo "🧪 Starting PMG Combined Testing"
echo "================================="

# Set environment variables
export PYTHONPATH="/home/ud202481595/pmg:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES="0,1"  # Default to single GPU for testing

# ========================
# Configuration
# ========================

# Default configuration
CONFIG_FILE="/home/ud202481595/pmg/config/config.yaml"
MODE="test"
RESUME_PATH="/data-nfs/gpu3/.tmp/data/outputs/movie-w-target/pmg/movie/checkpoints/pmg-epoch=27=train_loss=0.28.ckpt"
CHECKPOINT_PATH="/data-nfs/gpu3/.tmp/data/outputs/movie-w-target/pmg/movie/checkpoints/pmg-epoch=27=train_loss=0.28.ckpt"

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --config)
            CONFIG_FILE="$2"
            shift 2
            ;;
        --checkpoint|--resume)
            CHECKPOINT_PATH="$2"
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
            echo "  --config PATH        Path to configuration file (default: config/config.yaml)"
            echo "  --checkpoint PATH    Path to checkpoint file for testing (required)"
            echo "  --resume PATH        Alias for --checkpoint"
            echo "  --devices DEVICES    Comma-separated list of GPU devices (default: 0)"
            echo "  --help              Show this help message"
            echo ""
            echo "Examples:"
            echo "  $0 --checkpoint outputs/checkpoints/last.ckpt"
            echo "  $0 --checkpoint outputs/checkpoints/pmg-epoch=10.ckpt --devices 0,1"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

# ========================
# Validation
# ========================

# Check if checkpoint is provided
if [ -z "$CHECKPOINT_PATH" ]; then
    echo "❌ Error: Checkpoint path is required for testing"
    echo "Use --checkpoint PATH to specify the checkpoint file"
    echo "Use --help for more information"
    exit 1
fi

# Check if checkpoint file exists
if [ ! -f "$CHECKPOINT_PATH" ]; then
    echo "❌ Error: Checkpoint file not found: $CHECKPOINT_PATH"
    exit 1
fi

# Check if config file exists
if [ ! -f "$CONFIG_FILE" ]; then
    echo "❌ Error: Configuration file not found: $CONFIG_FILE"
    exit 1
fi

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
echo "   Checkpoint: $CHECKPOINT_PATH"
echo "   Output Directory: $OUTPUT_DIR"
echo ""

# ========================
# Create Output Directories
# ========================

echo "📁 Setting up directories..."

# Create necessary directories
mkdir -p "$OUTPUT_DIR/test_results"
mkdir -p "$OUTPUT_DIR/logs"

echo "✅ Directories created:"
echo "   Test Results: $OUTPUT_DIR/test_results"
echo "   Logs: $OUTPUT_DIR/logs"
echo ""

# ========================
# Configuration Validation
# ========================

# echo "🔧 Validating Configuration..."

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

#     # Print key settings for testing
#     print(f'   Model: LLaMA + Stable Diffusion')
#     print(f'   Test Batch Size: {config["training"].get("batch_size", "Not specified")}')
#     print(f'   Devices: {config["distributed"]["devices"]}')
#     print(f'   Precision: {config["distributed"]["precision"]}')

# except Exception as e:
#     print(f'❌ Configuration validation failed: {e}')
#     sys.exit(1)
# "

# echo ""

# # ========================
# # Memory and GPU Check
# # ========================

# echo "🔍 GPU Memory Check..."

# python -c "
# import torch
# if torch.cuda.is_available():
#     for i in range(torch.cuda.device_count()):
#         device = torch.cuda.get_device_properties(i)
#         memory_gb = device.total_memory / 1024**3
#         print(f'   GPU {i}: {device.name} ({memory_gb:.1f} GB)')

#         # Check current memory usage
#         torch.cuda.set_device(i)
#         allocated = torch.cuda.memory_allocated(i) / 1024**3
#         cached = torch.cuda.memory_reserved(i) / 1024**3
#         print(f'     Allocated: {allocated:.2f} GB, Cached: {cached:.2f} GB')
# else:
#     print('   No CUDA devices available')
# "

# echo ""

# ========================
# Run Testing
# ========================

echo "🧪 Starting PMG Combined Testing..."
echo "===================================="
echo ""

# Build command
CMD="python /home/ud202481595/pmg/pmg/main.py"
CMD="$CMD --config $CONFIG_FILE"
CMD="$CMD --mode $MODE"
CMD="$CMD --resume $RESUME_PATH"

echo "📋 Command to execute:"
echo "   $CMD"
echo ""

# Record start time
START_TIME=$(date +%s)
echo "⏰ Test started at: $(date)"
echo ""

# Execute the command
if eval "$CMD"; then
    # Calculate duration
    END_TIME=$(date +%s)
    DURATION=$((END_TIME - START_TIME))
    HOURS=$((DURATION / 3600))
    MINUTES=$(((DURATION % 3600) / 60))
    SECONDS=$((DURATION % 60))

    echo ""
    echo "✅ Testing completed successfully!"
    echo "⏰ Test finished at: $(date)"
    echo "⏱️  Total duration: ${HOURS}h ${MINUTES}m ${SECONDS}s"
    echo ""
    echo "📊 Test results saved to: $OUTPUT_DIR/test_results"
    echo "📝 Logs saved to: $OUTPUT_DIR/logs"

    # Show test results summary if available
    if [ -d "$OUTPUT_DIR/test_results" ]; then
        echo ""
        echo "📋 Test Results Summary:"
        find "$OUTPUT_DIR/test_results" -name "*.txt" -o -name "*.json" -o -name "*.log" | head -5 | while read file; do
            echo "   - $(basename "$file")"
        done
    fi

else
    echo ""
    echo "❌ Testing failed!"
    echo "⏰ Test failed at: $(date)"
    echo ""
    echo "💡 Troubleshooting tips:"
    echo "   1. Check if the checkpoint file is valid"
    echo "   2. Verify GPU memory is sufficient"
    echo "   3. Check the configuration file"
    echo "   4. Review the error logs above"
    exit 1
fi

echo ""
echo "🎉 PMG Combined Testing Complete!"
echo "================================="