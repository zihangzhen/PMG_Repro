#!/bin/bash

# TensorBoard启动脚本 - 解决网络和代理问题

# 设置基本参数
LOG_DIR=${1:-"/data-nfs/gpu3/.tmp/data/outputs"}
PORT=${2:-6006}
HOST=${3:-"0.0.0.0"}

echo "🚀 启动TensorBoard监控"
echo "======================================="
echo "日志目录: $LOG_DIR"
echo "端口: $PORT"
echo "主机: $HOST"
echo "======================================="

# 清除代理设置，避免连接问题
unset http_proxy
unset https_proxy
unset HTTP_PROXY
unset HTTPS_PROXY
unset all_proxy
unset ALL_PROXY

# 设置环境变量避免警告
export TF_CPP_MIN_LOG_LEVEL=2
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# 检查日志目录是否存在
if [ ! -d "$LOG_DIR" ]; then
    echo "⚠️  日志目录不存在: $LOG_DIR"
    echo "📁 创建日志目录..."
    mkdir -p "$LOG_DIR"
fi

# 启动TensorBoard
echo "🌐 启动TensorBoard..."
echo "📊 访问地址: http://localhost:$PORT"
echo "🔗 如需远程访问，请设置端口转发"
echo ""

# 使用nohup在后台运行，避免终端关闭影响
nohup tensorboard \
    --logdir="$LOG_DIR" \
    --port="$PORT" \
    --host="$HOST" \
    --reload_interval=10 \
    --window_title="PMG Training Monitor" \
    --load_fast=false \
    > tensorboard.log 2>&1 &

TB_PID=$!
echo "✅ TensorBoard已启动，PID: $TB_PID"
echo "📋 日志文件: tensorboard.log"
echo ""
echo "💡 使用以下命令："
echo "   查看状态: ps aux | grep tensorboard"
echo "   停止服务: pkill -f tensorboard"
echo "   查看日志: tail -f tensorboard.log"
echo ""

# 等待一下，确保启动成功
sleep 3

# 检查是否启动成功
if ps -p $TB_PID > /dev/null; then
    echo "🎉 TensorBoard启动成功！"
    echo "🌍 本地访问: http://localhost:$PORT"
else
    echo "❌ TensorBoard启动失败，请检查日志："
    cat tensorboard.log
fi