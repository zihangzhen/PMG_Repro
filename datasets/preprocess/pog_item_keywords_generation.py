#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
将数据集划分成多个子集，融合标题和图片对各个item生成的keywords和genre
每个部分独立进行API推理，各子集结果保存为单独文件，最后合并更新至item_info.json
"""

import os
import json
import time
import argparse
import math
from typing import Dict, List, Tuple, Any
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

# 导入PMG组件
from pmg.modules.cache import PMGCacher
from pmg.modules.callbacks import PrintManager, PrintLevel
from pmg.modules.config_manager import ConfigManager
from pmg.modules.siliconflow_client import SiliconFlowClient, create_client


class PogItemKeywordsGenerator:
    """
    并行处理图片关键词提取的工具类
    """

    def __init__(self, config_path: str = None, api_key: str = None, printer: PrintManager = None):
        """
        初始化并行图片关键词提取器

        Args:
            config_path: 配置文件路径
            api_key: SiliconFlow API密钥
            printer: 打印管理器
        """
        # 打印管理器
        self.printer = printer if printer else PrintManager(PrintLevel.INFO)

        # 加载配置
        self.config = self._load_config(config_path)

        # API密钥
        self.api_key = api_key

        # 线程锁
        self.lock = threading.Lock()

        # 初始化缓存
        cache_dir = self.config.get('cache', {}).get('cache_dir', './cache')
        self.cacher = PMGCacher(cache_dir=cache_dir, printer=self.printer)

    def _load_config(self, config_path: str) -> Dict:
        """
        加载配置文件
        """
        import yaml
        if config_path is None:
            config_path = '/home/ud202481595/pmg/pmg/config/preprocess_config.yaml'

        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            self.printer.print_info(f"配置文件加载成功: {config_path}")
            return config
        except Exception as e:
            self.printer.print_error(f"配置文件加载失败: {e}")
            raise

    def _create_client(self):
        """
        创建SiliconFlow客户端
        """
        try:
            model = self.config.get('siliconflow', {}).get('model', 'Qwen/Qwen2.5-7B-Instruct')
            client = create_client(
                api_key=self.api_key,
                default_model=model,
                default_max_tokens=self.config.get('inference', {}).get('api_params', {}).get('max_tokens', 2048),
                default_temperature=self.config.get('inference', {}).get('api_params', {}).get('temperature', 0.7),
                default_top_p=self.config.get('inference', {}).get('api_params', {}).get('top_p', 0.9),
                image_max_size=self._parse_image_max_size(self.config.get('inference', {}).get('api_params', {}).get('image_max_size', (512, 512))),
                image_quality=int(self.config.get('inference', {}).get('api_params', {}).get('image_quality', 85)),
            )
            return client
        except Exception as e:
            self.printer.print_error(f"SiliconFlow客户端初始化失败: {e}")
            raise

    def _parse_image_max_size(self, size_config) -> Tuple[int, int]:
        """
        解析图像最大尺寸配置
        """
        if isinstance(size_config, (list, tuple)) and len(size_config) == 2:
            return tuple(size_config)
        elif isinstance(size_config, int):
            return (size_config, size_config)
        else:
            return (512, 512)

    def _find_image_path(self, image_dir: str, item_id: str) -> str:
        """
        查找图像文件路径，支持多种图像格式
        """
        # 支持的图像格式
        image_extensions = ['.jpg', '.jpeg', '.png', '.webp', '.bmp']

        for ext in image_extensions:
            image_path = os.path.join(image_dir, f"{item_id}{ext}")
            if os.path.exists(image_path):
                return image_path

        # 如果都没找到，返回None
        return None

    def extract_keywords_from_image(self, client, image_path: str, item_info: Dict) -> Tuple[List[str], List[str], bool]:
        """
        从单张图片中提取关键词和类型信息

        Args:
            client: SiliconFlow客户端
            image_path: 图片路径
            item_info: 商品信息字典

        Returns:
            Tuple[keywords, genres, is_successful]: 关键词列表、类型列表和是否成功
        """
        try:
            # 检查图片是否存在
            if not os.path.exists(image_path):
                return [], [], False

            # 构建提示词
            title = item_info.get('title', '')
            current_genre = item_info.get('genre', '')

            prompt = f"""
Please analyze this garment image and provide the following information:

Keywords: Extract 20 descriptive keywords for this clothing item, covering features such as color, style, material, and design.
Genre description: Provide a concise genre description explaining what type of garment this is.
Product Title: {title}

Please respond in English using the following format:
Keywords: [Keyword1, Keyword2, Keyword3, ...]
Genres: [Genre1, Genre2, Genre3,...]
"""

            # 使用图像理解功能
            response = client.image_understanding(
                image_path=image_path,
                prompt=prompt
            )

            if response:
                return self._parse_extraction_response(response)
            else:
                return [], [], False

        except Exception as e:
            with self.lock:
                self.printer.print_error(f"提取关键词失败: {e}")
            return [], [], False

    def _parse_extraction_response(self, response: str) -> Tuple[List[str], List[str], bool]:
        """
        解析提取响应，获取关键词和类型描述
        """
        import re

        keywords = []
        genres = []

        try:
            # 提取关键词
            keywords_match = re.search(r'Keywords?:\s*\[([^\]]+)\]', response, re.IGNORECASE)
            if keywords_match:
                keywords_text = keywords_match.group(1)
                keywords = [kw.strip().strip('"\'\'') for kw in keywords_text.split(',')]
                keywords = [kw for kw in keywords if kw]  # 过滤空关键词
            else:
                # 尝试其他格式
                keywords_match = re.search(r'Keywords?:\s*([^\n]+)', response, re.IGNORECASE)
                if keywords_match:
                    keywords_text = keywords_match.group(1)
                    keywords = [kw.strip().strip('"\'\'') for kw in keywords_text.split(',')]
                    keywords = [kw for kw in keywords if kw]

            # 提取类型
            genres_match = re.search(r'Genres?:\s*\[([^\]]+)\]', response, re.IGNORECASE)
            if genres_match:
                genres_text = genres_match.group(1)
                genres = [kw.strip().strip('"\'\'') for kw in genres_text.split(',')]
                genres = [kw for kw in genres if kw]  # 过滤空关键词
            else:
                # 尝试其他格式
                genres_match = re.search(r'Genres?:\s*([^\n]+)', response, re.IGNORECASE)
                if genres_match:
                    genres_text = genres_match.group(1)
                    genres = [kw.strip().strip('"\'\'') for kw in genres_text.split(',')]
                    genres = [kw for kw in genres if kw]

        except Exception as e:
            return [], [], False

        is_successful = bool(keywords or genres)
        return keywords, genres, is_successful

    def split_dataset(self, item_data: Dict, n_splits: int) -> List[Dict]:
        """
        将数据集划分成n个部分

        Args:
            item_data: 商品数据字典
            n_splits: 划分的份数

        Returns:
            划分后的数据列表
        """
        items = list(item_data.items())
        total_items = len(items)
        items_per_split = math.ceil(total_items / n_splits)

        splits = []
        for i in range(n_splits):
            start_idx = i * items_per_split
            end_idx = min((i + 1) * items_per_split, total_items)

            if start_idx < total_items:
                split_items = dict(items[start_idx:end_idx])
                splits.append(split_items)

        self.printer.print_info(f"数据集已划分为 {len(splits)} 个部分，每部分约 {items_per_split} 个商品")
        return splits

    def process_split(self, split_data: Dict, split_index: int, image_dir: str,
                     output_dir: str, delay: float = 0.1) -> Dict[str, Any]:
        """
        处理单个数据分片

        Args:
            split_data: 分片数据
            split_index: 分片索引
            image_dir: 图片目录
            output_dir: 输出目录
            delay: API调用延时

        Returns:
            处理统计信息
        """
        # 创建客户端
        client = self._create_client()

        # 处理统计
        stats = {
            'split_index': split_index,
            'total_items': len(split_data),
            'processed_items': 0,
            'successful_extractions': 0,
            'failed_extractions': 0,
            'missing_images': 0
        }

        # 结果字典
        results = {}

        # 处理每个商品
        for item_id, item_info in tqdm(split_data.items(),
                                      desc=f"处理分片 {split_index}",
                                      position=split_index):
            try:
                # 检查是否已经存在有效的keywords和genres字段
                existing_keywords = item_info.get('keywords', [])
                existing_genres = item_info.get('genres', [])

                # 如果keywords和genres都已存在且非空，跳过处理
                if (existing_keywords and len(existing_keywords) > 0 and
                    existing_genres and len(existing_genres) > 0):
                    with self.lock:
                        self.printer.print_debug(f"分片{split_index}: 商品 {item_id} 已存在keywords和genres，跳过处理")
                    stats['processed_items'] += 1
                    stats['successful_extractions'] += 1
                    continue

                # 查找图片路径
                image_path = self._find_image_path(image_dir, item_id)

                if not image_path:
                    with self.lock:
                        self.printer.print_warning(f"分片{split_index}: 商品 {item_id} 的图片不存在")
                    stats['missing_images'] += 1
                    continue

                # 提取关键词和类型
                keywords, genres, is_successful = self.extract_keywords_from_image(
                    client, image_path, item_info
                )

                stats['processed_items'] += 1

                if is_successful:
                    # 只保存新提取的字段，如果原来已有有效字段则保留原有的
                    result_data = {}
                    if not (existing_keywords and len(existing_keywords) > 0):
                        result_data['keywords'] = keywords
                    if not (existing_genres and len(existing_genres) > 0):
                        result_data['genres'] = genres

                    if result_data:  # 只有当有新数据时才保存
                        results[item_id] = result_data

                    stats['successful_extractions'] += 1
                    with self.lock:
                        self.printer.print_info(f"分片{split_index}: 商品 {item_id} 处理成功")
                else:
                    stats['failed_extractions'] += 1
                    with self.lock:
                        self.printer.print_warning(f"分片{split_index}: 商品 {item_id} 关键词提取失败")

                # 添加延时避免API限制
                if delay > 0:
                    time.sleep(delay)

            except Exception as e:
                with self.lock:
                    self.printer.print_error(f"分片{split_index}: 处理商品 {item_id} 时出错: {e}")
                stats['failed_extractions'] += 1
                continue

        # 保存分片结果
        output_file = os.path.join(output_dir, f"split_{split_index}_results.json")
        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)

            with self.lock:
                self.printer.print_info(f"分片{split_index}结果已保存到: {output_file}")
                self.printer.print_info(f"分片{split_index}统计: 总计{stats['total_items']}, "
                                       f"成功{stats['successful_extractions']}, "
                                       f"失败{stats['failed_extractions']}, "
                                       f"缺图{stats['missing_images']}")
        except Exception as e:
            with self.lock:
                self.printer.print_error(f"保存分片{split_index}结果失败: {e}")
            raise

        return stats

    def process_all_splits_parallel(self, item_info_path: str, image_dir: str,
                                  n_splits: int, output_dir: str = None,
                                  max_workers: int = None, delay: float = 0.1) -> List[Dict[str, Any]]:
        """
        并行处理所有数据分片

        Args:
            item_info_path: item_info_1200.json文件路径
            image_dir: 图片目录路径
            n_splits: 划分的份数
            output_dir: 输出目录
            max_workers: 最大并行工作线程数
            delay: API调用延时

        Returns:
            所有分片的处理统计信息
        """
        # 加载商品信息
        try:
            with open(item_info_path, 'r', encoding='utf-8') as f:
                item_data = json.load(f)
            self.printer.print_info(f"加载商品信息成功，共 {len(item_data)} 个商品")
        except Exception as e:
            self.printer.print_error(f"加载商品信息失败: {e}")
            raise

        # 创建输出目录
        if output_dir is None:
            output_dir = './output/split_results'
        os.makedirs(output_dir, exist_ok=True)

        # 划分数据集
        splits = self.split_dataset(item_data, n_splits)

        # 设置最大工作线程数
        if max_workers is None:
            max_workers = min(n_splits, 4)  # 默认最多4个线程

        self.printer.print_info(f"开始并行处理，使用 {max_workers} 个线程")

        # 并行处理所有分片
        all_stats = []
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # 提交所有任务
            future_to_split = {
                executor.submit(
                    self.process_split,
                    split_data,
                    i,
                    image_dir,
                    output_dir,
                    delay
                ): i for i, split_data in enumerate(splits)
            }

            # 收集结果
            for future in as_completed(future_to_split):
                split_index = future_to_split[future]
                try:
                    stats = future.result()
                    all_stats.append(stats)
                except Exception as e:
                    self.printer.print_error(f"分片 {split_index} 处理失败: {e}")

        # 打印总体统计
        self._print_overall_stats(all_stats)

        return all_stats

    def process_all_splits_sequential(self, item_info_path: str, image_dir: str,
                                    n_splits: int, output_dir: str = None,
                                    delay: float = 0.1) -> List[Dict[str, Any]]:
        """
        顺序处理所有数据分片

        Args:
            item_info_path: item_info_1200.json文件路径
            image_dir: 图片目录路径
            n_splits: 划分的份数
            output_dir: 输出目录
            delay: API调用延时

        Returns:
            所有分片的处理统计信息
        """
        # 加载商品信息
        try:
            with open(item_info_path, 'r', encoding='utf-8') as f:
                item_data = json.load(f)
            self.printer.print_info(f"加载商品信息成功，共 {len(item_data)} 个商品")
        except Exception as e:
            self.printer.print_error(f"加载商品信息失败: {e}")
            raise

        # 创建输出目录
        if output_dir is None:
            output_dir = './output/split_results'
        os.makedirs(output_dir, exist_ok=True)

        # 划分数据集
        splits = self.split_dataset(item_data, n_splits)

        self.printer.print_info("开始顺序处理所有分片")

        # 顺序处理所有分片
        all_stats = []
        for i, split_data in enumerate(splits):
            try:
                stats = self.process_split(split_data, i, image_dir, output_dir, delay)
                all_stats.append(stats)
            except Exception as e:
                self.printer.print_error(f"分片 {i} 处理失败: {e}")

        # 打印总体统计
        self._print_overall_stats(all_stats)

        return all_stats

    def _print_overall_stats(self, all_stats: List[Dict[str, Any]]):
        """
        打印总体统计信息
        """
        total_items = sum(stats['total_items'] for stats in all_stats)
        total_processed = sum(stats['processed_items'] for stats in all_stats)
        total_successful = sum(stats['successful_extractions'] for stats in all_stats)
        total_failed = sum(stats['failed_extractions'] for stats in all_stats)
        total_missing = sum(stats['missing_images'] for stats in all_stats)

        self.printer.print_info("\n=== 总体处理统计 ===")
        self.printer.print_info(f"总商品数: {total_items}")
        self.printer.print_info(f"已处理商品数: {total_processed}")
        self.printer.print_info(f"成功提取: {total_successful}")
        self.printer.print_info(f"提取失败: {total_failed}")
        self.printer.print_info(f"缺少图片: {total_missing}")

        success_rate = (total_successful / total_processed * 100) if total_processed > 0 else 0
        self.printer.print_info(f"成功率: {success_rate:.2f}%")

    def merge_split_results(self, item_info_path: str, results_dir: str,
                          output_path: str = None) -> Dict[str, Any]:
        """
        合并所有分片结果并更新原始数据

        Args:
            item_info_path: 原始商品信息文件路径
            results_dir: 分片结果目录
            output_path: 输出文件路径，如果为None则覆盖原文件

        Returns:
            合并统计信息
        """
        # 加载原始商品信息
        try:
            with open(item_info_path, 'r', encoding='utf-8') as f:
                item_data = json.load(f)
            self.printer.print_info(f"加载原始商品信息成功，共 {len(item_data)} 个商品")
        except Exception as e:
            self.printer.print_error(f"加载商品信息失败: {e}")
            raise

        # 收集所有分片结果
        all_results = {}
        result_files = [f for f in os.listdir(results_dir) if f.endswith('_results.json')]

        for result_file in sorted(result_files):
            result_path = os.path.join(results_dir, result_file)
            try:
                with open(result_path, 'r', encoding='utf-8') as f:
                    split_results = json.load(f)
                all_results.update(split_results)
                self.printer.print_info(f"加载分片结果: {result_file}, 包含 {len(split_results)} 个商品")
            except Exception as e:
                self.printer.print_error(f"加载分片结果失败 {result_file}: {e}")
                continue

        # 更新统计
        stats = {
            'total_items': len(item_data),
            'result_items': len(all_results),
            'updated_items': 0,
            'successful_updates': 0
        }

        # 更新商品信息
        for item_id, result in all_results.items():
            if item_id in item_data:
                keywords = result.get('keywords', [])
                genres = result.get('genres', [])

                # 检查原始数据中是否已存在有效字段
                existing_keywords = item_data[item_id].get('keywords', [])
                existing_genres = item_data[item_id].get('genres', [])

                updated = False

                # 只有当原始数据中不存在有效keywords时才更新
                if keywords and not (existing_keywords and len(existing_keywords) > 0):
                    item_data[item_id]['keywords'] = keywords
                    updated = True

                # 只有当原始数据中不存在有效genres时才更新
                if genres and not (existing_genres and len(existing_genres) > 0):
                    item_data[item_id]['genres'] = genres
                    updated = True

                if updated:
                    stats['updated_items'] += 1
                    stats['successful_updates'] += 1
            else:
                self.printer.print_warning(f"商品 {item_id} 在原始数据中不存在")

        # 保存更新后的数据
        output_file = output_path if output_path else item_info_path
        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(item_data, f, ensure_ascii=False, indent=2)
            self.printer.print_info(f"更新后的商品信息已保存到: {output_file}")
        except Exception as e:
            self.printer.print_error(f"保存文件失败: {e}")
            raise

        # 打印合并统计信息
        self.printer.print_info("\n=== 合并统计 ===")
        self.printer.print_info(f"原始商品数: {stats['total_items']}")
        self.printer.print_info(f"结果商品数: {stats['result_items']}")
        self.printer.print_info(f"更新商品数: {stats['updated_items']}")
        self.printer.print_info(f"成功更新: {stats['successful_updates']}")

        coverage_rate = (stats['result_items'] / stats['total_items'] * 100) if stats['total_items'] > 0 else 0
        self.printer.print_info(f"覆盖率: {coverage_rate:.2f}%")

        return stats


def main():
    parser = argparse.ArgumentParser(description='并行处理图片关键词提取')
    parser.add_argument('--config', type=str,
                       default='/home/ud202481595/pmg/pmg/config/preprocess_config.yaml',
                       help='配置文件路径')
    parser.add_argument('--item_info', type=str,
                       default='/data-nfs/gpu3/.tmp/data/dataset/pog/item_info_1200.json',
                       help='商品信息文件路径')
    parser.add_argument('--image_dir', type=str,
                       default='/data-nfs/gpu3/.tmp/data/dataset/pog/images',
                       help='图片目录路径')
    parser.add_argument('--output', type=str,
                       help='输出文件路径（可选，默认覆盖原文件）')
    parser.add_argument('--api_key', type=str,
                       help='SiliconFlow API密钥（可选，优先从环境变量读取）')
    parser.add_argument('--n_splits', type=int, default=4,
                       help='数据集划分份数')
    parser.add_argument('--output_dir', type=str, default='./output/split_results',
                       help='分片结果输出目录')
    parser.add_argument('--max_workers', type=int,
                       help='最大并行工作线程数（默认为分片数和4的最小值）')
    parser.add_argument('--delay', type=float, default=0.1,
                       help='API调用延时（秒）')
    parser.add_argument('--mode', type=str, choices=['process', 'merge', 'full'],
                       default='full', help='运行模式')
    parser.add_argument('--parallel', action='store_true',
                       help='是否使用并行处理（默认顺序处理）')
    parser.add_argument('--results_dir', type=str,
                       help='分片结果目录（用于merge模式）')

    args = parser.parse_args()

    print("=" * 60)
    print("并行图片关键词提取器")
    print("=" * 60)

    try:
        # 创建提取器
        extractor = PogItemKeywordsGenerator(
            config_path=args.config,
            api_key=args.api_key
        )

        if args.mode == 'process':
            # 仅处理分片
            if args.parallel:
                stats = extractor.process_all_splits_parallel(
                    item_info_path=args.item_info,
                    image_dir=args.image_dir,
                    n_splits=args.n_splits,
                    output_dir=args.output_dir,
                    max_workers=args.max_workers,
                    delay=args.delay
                )
            else:
                stats = extractor.process_all_splits_sequential(
                    item_info_path=args.item_info,
                    image_dir=args.image_dir,
                    n_splits=args.n_splits,
                    output_dir=args.output_dir,
                    delay=args.delay
                )

            print(f"\n分片处理完成！结果保存在: {args.output_dir}")
            print(f"请使用以下命令合并结果:")
            print(f"python {__file__} --mode merge --results_dir {args.output_dir}")

        elif args.mode == 'merge':
            # 仅合并结果
            results_dir = args.results_dir or args.output_dir
            stats = extractor.merge_split_results(
                item_info_path=args.item_info,
                results_dir=results_dir,
                output_path=args.output
            )

        elif args.mode == 'full':
            # 完整流程
            print("执行完整流程...")

            # 1. 处理所有分片
            print("\n步骤1: 处理所有分片")
            if args.parallel:
                stats = extractor.process_all_splits_parallel(
                    item_info_path=args.item_info,
                    image_dir=args.image_dir,
                    n_splits=args.n_splits,
                    output_dir=args.output_dir,
                    max_workers=args.max_workers,
                    delay=args.delay
                )
            else:
                stats = extractor.process_all_splits_sequential(
                    item_info_path=args.item_info,
                    image_dir=args.image_dir,
                    n_splits=args.n_splits,
                    output_dir=args.output_dir,
                    delay=args.delay
                )

            # 2. 合并结果
            print("\n步骤2: 合并所有分片结果")
            merge_stats = extractor.merge_split_results(
                item_info_path=args.item_info,
                results_dir=args.output_dir,
                output_path=args.output
            )

        print("\n处理完成！")

    except Exception as e:
        print(f"处理失败: {e}")
        return 1

    return 0


if __name__ == '__main__':
    exit(main())