#!/bin/bash

#SBATCH --job-name=pmg_test
#SBATCH --partition=debug
#SBATCH --nodelist=GPU3
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=1-00:00:00
#SBATCH --mem=32G
#SBATCH --qos=normal
#SBATCH --output=logs/slurm-test-%j.log
#SBATCH --error=logs/slurm-test-%j.log

# PMG Testing Script
# This script runs the combined PMG testing with proper environment setup using SLURM

set -e  # Exit on any error

# ========================
# Environment Setup
# ========================

echo "🧪 Starting PMG Combined Testing (SBATCH)"
echo "==========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPUs: $SLURM_GPUS_PER_NODE"
echo ""

# Set environment variables
export PYTHONUNBUFFERED=1 # 无缓存输出，实时打印日志
export PYTHONPATH="/home/ud202481595/pmg:$PYTHONPATH"
# CUDA_VISIBLE_DEVICES will be set by SLURM automatically
# But we can override if needed
if [ -z "$CUDA_VISIBLE_DEVICES" ]; then
    export CUDA_VISIBLE_DEVICES="0"
fi

# ========================
# Configuration
# ========================

# Default configuration
CONFIG_FILE="/home/ud202481595/pmg/pmg/config/config.yaml"
MODE="test"
RESUME_PATH="/data-nfs/gpu3/.tmp/data/outputs/movie-wo-target/pmg/movie/checkpoints/pmg-epoch=45=train_loss=0.26.ckpt" #"/data-nfs/gpu3/.tmp/data/outputs/pog-w-target/pmg/POG/checkpoints/pmg-epoch=23=train_loss=0.22.ckpt"
CONSTRUCTED_DATA_PATH="/data-nfs/gpu3/.tmp/data/dataset/zzh_valid_data.txt"  # 构造数据集路径，为空时从数据集获取测试机

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --config)
            CONFIG_FILE="$2"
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
        --constructed-data-path)
            CONSTRUCTED_DATA_PATH="$2"
            shift 2
            ;;
        --help)
            echo "Usage: sbatch $0 [OPTIONS]"
            echo "Options:"
            echo "  --config PATH                Path to configuration file (default: config/config.yaml)"
            echo "  --checkpoint PATH            Path to checkpoint file for testing (required)"
            echo "  --resume PATH                Alias for --checkpoint"
            echo "  --devices DEVICES            Comma-separated list of GPU devices (default: auto from SLURM)"
            echo "  --constructed-data-path PATH Path to constructed dataset file (optional)"
            echo "  --help                      Show this help message"
            echo ""
            echo "Examples:"
            echo "  sbatch $0 --checkpoint outputs/checkpoints/last.ckpt"
            echo "  sbatch $0 --checkpoint outputs/checkpoints/pmg-epoch=10.ckpt --devices 0,1"
            echo "  sbatch $0 --checkpoint outputs/checkpoints/last.ckpt --constructed-data-path /path/to/constructed_data.txt"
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
if [ -z "$RESUME_PATH" ]; then
    echo "❌ Error: Checkpoint path is required for testing"
    echo "Use --checkpoint PATH to specify the checkpoint file"
    echo "Use --help for more information"
    exit 1
fi

# Check if config file exists
if [ ! -f "$CONFIG_FILE" ]; then
    echo "❌ Error: Configuration file not found: $CONFIG_FILE"
    exit 1
fi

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
echo "   Checkpoint: $RESUME_PATH"
echo "   Output Directory: $OUTPUT_DIR"
if [ -n "$CONSTRUCTED_DATA_PATH" ]; then
    echo "   Constructed Data Path: $CONSTRUCTED_DATA_PATH"
else
    echo "   Constructed Data Path: Not specified (using config file settings)"
fi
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

# Add constructed data path if specified
if [ -n "$CONSTRUCTED_DATA_PATH" ]; then
    CMD="$CMD --constructed-data-path $CONSTRUCTED_DATA_PATH"
fi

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

# ========================
# Post-testing Summary
# ========================

echo ""
echo "🎉 Testing Completed!"
echo "====================="
echo "   Job ID: $SLURM_JOB_ID"
echo "   End time: $(date)"
echo "   Output Directory: $OUTPUT_DIR"
echo "   Test Results: $OUTPUT_DIR/test_results"
echo "   Logs: $OUTPUT_DIR/logs"
echo "   SLURM Logs: $OUTPUT_DIR/logs/slurm-$SLURM_JOB_ID.out"
echo ""
echo "To view test results, check:"
echo "   $OUTPUT_DIR/test_results"
echo ""
echo "To run another test with different checkpoint, run:"
echo "   sbatch $0 --checkpoint path/to/checkpoint.ckpt"
echo ""
echo "🎉 PMG Combined Testing Complete!"
echo "================================="