#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
将数据集划分成多个子集，按照训练流程并对各个用户的keywords和caption进行预处理
每个部分独立进行API推理，各子集结果保存为单独文件，最后合并更新至缓存
"""

import os
import sys
from pog_user_keywords_generation import PogUserKeywordsGenerator

def main():
    """
    运行并行用户关键词提取的示例
    """
    print("=" * 60)
    print("并行用户关键词提取示例")
    print("=" * 60)

    # 配置参数
    config = {
        'config_path': '/home/ud202481595/pmg/pmg/config/preprocess_config.yaml',
        'user_info_path': '/data-nfs/gpu3/.tmp/data/dataset/pog/user_info_1200.json',
        'item_info_path': '/data-nfs/gpu3/.tmp/data/dataset/pog/item_info_1200.json',
        'image_dir': '/data-nfs/gpu3/.tmp/data/dataset/pog/images',
        'output_dir': './output/user_keywords_split',
        'n_splits': 4,  # 划分为10个部分
        'max_workers': 4,  # 使用4个并行线程
        'delay': 0.2,  # API调用间隔0.2秒
        'api_key': None  # 从环境变量读取
    }

    try:
        # 创建提取器
        print("初始化并行用户关键词提取器...")
        extractor = PogUserKeywordsGenerator(
            config_path=config['config_path'],
            api_key=config['api_key']
        )

        # 检查文件是否存在
        if not os.path.exists(config['user_info_path']):
            print(f"错误: 用户信息文件不存在: {config['user_info_path']}")
            return 1

        if not os.path.exists(config['item_info_path']):
            print(f"错误: 商品信息文件不存在: {config['item_info_path']}")
            return 1

        if not os.path.exists(config['image_dir']):
            print(f"错误: 图片目录不存在: {config['image_dir']}")
            return 1

        # 创建输出目录
        os.makedirs(config['output_dir'], exist_ok=True)

        print(f"\n配置信息:")
        print(f"- 用户信息文件: {config['user_info_path']}")
        print(f"- 商品信息文件: {config['item_info_path']}")
        print(f"- 图片目录: {config['image_dir']}")
        print(f"- 输出目录: {config['output_dir']}")
        print(f"- 划分份数: {config['n_splits']}")
        print(f"- 并行线程数: {config['max_workers']}")
        print(f"- API调用延时: {config['delay']}秒")
        print(f"- 任务类型: {extractor.task_type}")

        # 询问用户选择处理模式
        print("\n请选择处理模式:")
        print("1. 仅处理分片 (process)")
        print("2. 仅合并结果 (merge)")
        print("3. 完整流程 (full)")

        choice = input("请输入选择 (1-3, 默认3): ").strip()
        if not choice:
            choice = '3'

        if choice == '1':
            mode = 'process'
        elif choice == '2':
            mode = 'merge'
        elif choice == '3':
            mode = 'full'
        else:
            print("无效选择，使用默认模式: full")
            mode = 'full'

        print(f"\n选择的模式: {mode}")

        # 询问是否使用并行处理
        parallel_choice = input("是否使用并行处理? (y/n, 默认y): ").strip().lower()
        use_parallel = parallel_choice != 'n'

        print(f"处理方式: {'并行' if use_parallel else '顺序'}")

        # 执行处理
        if mode == 'process':
            print("\n开始处理分片...")
            if use_parallel:
                stats = extractor.process_all_splits_parallel(
                    user_info_path=config['user_info_path'],
                    item_info_path=config['item_info_path'],
                    image_dir=config['image_dir'],
                    n_splits=config['n_splits'],
                    output_dir=config['output_dir'],
                    max_workers=config['max_workers'],
                    delay=config['delay']
                )
            else:
                # 顺序处理（可以后续实现）
                print("顺序处理模式暂未实现，使用并行处理")
                stats = extractor.process_all_splits_parallel(
                    user_info_path=config['user_info_path'],
                    item_info_path=config['item_info_path'],
                    image_dir=config['image_dir'],
                    n_splits=config['n_splits'],
                    output_dir=config['output_dir'],
                    max_workers=1,  # 使用单线程模拟顺序处理
                    delay=config['delay']
                )

            print(f"\n分片处理完成！结果保存在: {config['output_dir']}")
            print(f"要合并结果，请运行: python {__file__} 并选择模式2")

        elif mode == 'merge':
            print("\n开始合并结果...")

            # 检查结果目录是否存在
            if not os.path.exists(config['output_dir']):
                print(f"错误: 结果目录不存在: {config['output_dir']}")
                return 1

            # 检查是否有结果文件
            result_files = [f for f in os.listdir(config['output_dir']) if f.endswith('_results.json')]
            if not result_files:
                print(f"错误: 在 {config['output_dir']} 中没有找到结果文件")
                return 1

            print(f"找到 {len(result_files)} 个结果文件")

            merge_stats = extractor.merge_split_results(
                results_dir=config['output_dir']
            )

        elif mode == 'full':
            print("\n执行完整流程...")

            # 1. 处理所有分片
            print("\n步骤1: 处理所有分片")
            if use_parallel:
                stats = extractor.process_all_splits_parallel(
                    user_info_path=config['user_info_path'],
                    item_info_path=config['item_info_path'],
                    image_dir=config['image_dir'],
                    n_splits=config['n_splits'],
                    output_dir=config['output_dir'],
                    max_workers=config['max_workers'],
                    delay=config['delay']
                )
            else:
                # 顺序处理（可以后续实现）
                print("顺序处理模式暂未实现，使用并行处理")
                stats = extractor.process_all_splits_parallel(
                    user_info_path=config['user_info_path'],
                    item_info_path=config['item_info_path'],
                    image_dir=config['image_dir'],
                    n_splits=config['n_splits'],
                    output_dir=config['output_dir'],
                    max_workers=1,  # 使用单线程模拟顺序处理
                    delay=config['delay']
                )

            # 2. 合并结果
            print("\n步骤2: 合并所有分片结果")
            merge_stats = extractor.merge_split_results(
                results_dir=config['output_dir']
            )

        print("\n处理完成！")
        print("\n注意事项:")
        print("- 所有提取的关键词和描述已自动缓存到PMG缓存系统")
        print("- 可以通过PMGCacher访问缓存的结果")

    except KeyboardInterrupt:
        print("\n用户中断处理")
        return 1
    except Exception as e:
        print(f"\n处理失败: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == '__main__':
    exit(main())