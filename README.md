# PMG Combined Implementation

PMG (Personalized Movie Generation) 是一个基于大语言模型和扩散模型的个性化电影海报生成系统。

## 项目概述

本实现整合了以下核心组件：
- **推理模型**: InferenceModel 和 PrefixEncoder，将 LLaMA 嵌入映射到 Stable Diffusion 空间
- **扩散管道**: 定制的 Stable Diffusion 管道，支持 PMG 特定的修改
- **训练基础设施**: 基于 PyTorch Lightning 的分布式训练框架
- **数据处理**: 支持 MovieLens 数据集的个性化推荐数据处理
- **监控系统**: TensorBoard 集成和实时训练监控

## 核心特性

### 🔧 模型架构
- **InferenceModel**: 将 LLaMA 嵌入映射到 Stable Diffusion 空间的核心模型
- **PrefixEncoder**: 生成前缀键值对以增强文本理解能力
- **SDPipeline**: 定制的 Stable Diffusion 管道，支持 LoRA 和个性化生成
- **对比学习**: 支持正负样本采样的对比学习训练策略

### 🏋️ 训练基础设施
- **PyTorch Lightning**: 支持多GPU分布式训练的现代化训练框架
- **TensorBoard 集成**: 实时监控训练过程和可视化生成结果
- **动态负采样**: 自适应的负样本选择策略
- **内存优化**: 高效的内存管理和清理机制
- **检查点管理**: 基于 PyTorch Lightning 的原生检查点系统

### 🎯 优化改进
- **统一配置管理**: 支持 YAML 格式的配置文件，便于维护
- **设备一致性**: 跨组件的设备处理优化
- **内存管理**: 高效的内存使用和清理策略
- **错误处理**: 健壮的错误处理和恢复机制

## 目录结构

```
pmg/
├── models/                    # 模型定义
├── datasets/                  # 数据集处理
├── modules/                   # 核心模块
├── utils/                     # 工具函数
├── config/
├── trainer.py                 # PMGCombinedTrainer (Lightning 模块)
├── main.py                    # 主训练脚本
├── run_train.sh               # 训练启动脚本（直接运行）
├── run_train_sbatch.sh        # SLURM 批处理训练脚本
├── submit_train.sh            # SLURM 作业提交辅助脚本
├── start_tensorboard.sh       # TensorBoard 启动脚本
└── README.md                  # 本文件
```

## 快速开始

### 1. 训练

```bash
# 快速提交训练作业
srun -p debug --nodelist=GPU3 --nodes=1 --gres=gpu:2 --time=1-00:00:00 --mem=64G --qos=normal --output=logs/run_train.log bash pmg/run_train.sh

# 直接使用 sbatch
sbatch pmg/run_train.sbatch

# 查看作业状态
squeue -u $USER

```

### 2. 测试

```bash
# 运行测试
python pmg/main.py --config pmg/config/config.yaml --mode test

# 使用指定检查点测试
python pmg/main.py --config pmg/config/config.yaml --mode test --resume /path/to/checkpoint.ckpt
```

### 3. 监控

```bash
# 启动 TensorBoard
sh pmg/start_tensorboard.sh

# 或手动启动
tensorboard --logdir /data-nfs/gpu3/.tmp/data/outputs/pmg/tensorboard
```

### 4. 配置文件

编辑 `pmg/config/config.yaml` 来自定义：
- **路径配置**: 数据根目录、输出根目录、模型根目录（支持占位符）
- **模型参数**: LLaMA 路径、SD 模型、LoRA 配置等
- **训练设置**: 批次大小、学习率、训练轮数等
- **数据路径**: 数据集路径和预处理选项
- **分布式训练**: GPU 设备、策略配置
- **日志监控**: TensorBoard 和日志选项

### 5.预处理
#### Movielens
```bash
# 获取各个用户的style keywords, item keywords和caption, 并缓存
python pmg/datasets/preprocess/movie_user_keywords_generation.py --config pmg/config/siliconflow_config.yaml
```
#### POG
```bash
# 创建自定义长度的子集，获得user_data.json和item_data.json
python pmg/datasets/preprocess/pog_create_subset.py
# 图文结合获取每个item的keywords和genre，添加到item_info文件中，对各个item智能更新，不覆盖
python pmg/datasets/preprocess/run_pog_item_keywords.py --config pmg/config/siliconflow_config.yaml
# 获取各个用户的style keywords, item keywords和caption, 并缓存到本地cache，对各个字段智能更新，不覆盖
python pmg/datasets/preprocess/run_pog_user_keywords.py --config pmg/config/siliconflow_config.yaml
```

## 联系
- 项目作者：Zihang Zhen
- 项目邮箱：zzihang@foxmail.com