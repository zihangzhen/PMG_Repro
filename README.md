# PMG Repro.

PMG (Personalized Movie Generation) 是一个基于大语言模型和扩散模型的个性化电影海报生成系统。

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

### 4.预处理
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