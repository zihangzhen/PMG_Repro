#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
将数据集划分成多个子集，按照训练流程并对各个用户的keywords和caption进行预处理
每个部分独立进行API推理，各子集结果保存为单独文件，最后合并更新至缓存
"""

import os
import json
import time
import math
from typing import Dict, List, Tuple, Any
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

# 导入PMG组件
from pmg.modules.cache import PMGCacher
from pmg.modules.callbacks import PrintManager, PrintLevel
from pmg.modules.config_manager import ConfigManager
from pmg.modules.keywords_processor import KeywordsProcessor
from pmg.modules.siliconflow_client import SiliconFlowClient, create_client


class PogUserKeywordsGenerator:
    """
    并行处理用户关键词提取的工具类
    """

    def __init__(self, config_path: str = None, api_key: str = None, printer: PrintManager = None):
        """
        初始化并行用户关键词提取器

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

        # 初始化缓存和关键词处理器
        cache_dir = self.config.get('cache', {}).get('cache_dir', './cache')
        self.cacher = PMGCacher(cache_dir=cache_dir, printer=self.printer)

        # 创建配置管理器用于KeywordsProcessor
        class MockModelConfig:
            def __init__(self, scene, style_keyword_num, target_keyword_num):
                class MockData:
                    def __init__(self, scene):
                        self.scene = scene
                class MockModel:
                    def __init__(self, style_keyword_num, target_keyword_num):
                        self.style_keyword_num = style_keyword_num
                        self.target_keyword_num = target_keyword_num

                self.data = MockData(scene)
                self.model = MockModel(style_keyword_num, target_keyword_num)

        config_manager = MockModelConfig(
            self.config.get('inference', {}).get('scene', 'POG'),
            self.config.get('inference', {}).get('style_keyword_num', 20),
            self.config.get('inference', {}).get('target_keyword_num', 20)
        )
        self.keywords_processor = KeywordsProcessor(config_manager, self.printer)

        # 任务类型
        self.task_type = self.config.get('siliconflow', {}).get('task_type', 'both')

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
            model = self.config.get('siliconflow', {}).get('model', 'Pro/Qwen/Qwen2.5-VL-7B-Instruct')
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

    def extract_style_keywords(self, client, user_id: str, user_history_items: List[Dict]) -> Tuple[List[str], bool]:
        """
        提取用户风格关键词

        Args:
            client: SiliconFlow客户端
            user_id: 用户ID
            user_history_items: 用户历史商品列表

        Returns:
            Tuple[keywords, is_successful, is_local]: 关键词列表、是否成功,是否从本地读取
        """
        try:
            # 检查缓存
            cached_result = self.cacher.load_keywords(user_id)
            if cached_result:
                style_kw, item_kw, caption = cached_result
                if style_kw:
                    with self.lock:
                        self.printer.print_info(f"用户 {user_id} 的风格关键词已缓存")
                    return style_kw, True, True

            # 由于KeywordsProcessor需要本地模型，我们直接调用API
            if user_history_items:
                history_text_list = [self.keywords_processor._process_history_item(item) for item in user_history_items]
                history_text = ' '.join(history_text_list)
            else:
                history_text = "User has no previous item history."

            # 构建提示词
            from pmg.modules.prompts import STYLE_PROMPT
            style_keyword_num = self.config.get('inference', {}).get('style_keyword_num', 20)
            scene = self.config.get('inference', {}).get('scene', 'POG')

            prompt = STYLE_PROMPT[scene].replace('<Keyword_num/>', str(style_keyword_num)).replace('<Items/>', history_text)

            # 使用API生成关键词
            response = client.simple_chat(prompt=prompt)

            if response:
                keywords = self.keywords_processor._parse_keywords(response, style_keyword_num)
                self.cacher.update_keywords(user_id, keywords, None, None)

                with self.lock:
                    self.printer.print_info(f"用户 {user_id} 风格关键词提取成功: {len(keywords)} 个关键词")
                return keywords, True, False
            else:
                return [], False, False

        except Exception as e:
            with self.lock:
                self.printer.print_error(f"用户 {user_id} 风格关键词提取失败: {e}")
            return [], False, False

    def extract_item_keywords(self, client, user_id, item_info: Dict, image_path: str = None) -> Tuple[str, List[str], bool, bool]:
        """
        提取商品关键词和描述

        Args:
            client: SiliconFlow客户端
            item_id: 商品ID
            item_info: 商品信息字典
            image_path: 图片路径

        Returns:
            Tuple[caption, keywords, is_successful, is_local]: 描述和关键词列表、是否成功、是否从本地读取
        """
        try:
            # 检查缓存 - 使用商品ID作为缓存键
            cached_results = self.cacher.load_keywords(user_id)

            if cached_results:
                style_kw, item_kw, caption = cached_results
                if item_kw and caption and item_kw != '[]' and caption != '':
                    self.printer.print_info(f"item: {item_kw}\ncaption: {caption}")
                    with self.lock:
                        self.printer.print_info(f"商品 {user_id} 的关键词和描述已缓存")
                    return caption, item_kw, True, True

            # 由于KeywordsProcessor需要本地模型，我们直接调用API
            from pmg.modules.prompts import TARGET_PROMPT
            target_keyword_num = self.config.get('inference', {}).get('target_keyword_num', 20)
            scene = self.config.get('inference', {}).get('scene', 'POG')

            # 准备文本信息
            if scene == 'POG':
                title = item_info.get('title', '')
                intro = ''
                keywords_text = item_info.get('keywords', '')
                genre = item_info.get('genres', '')
                if isinstance(genre, list):
                    genre = ', '.join(genre)
                if isinstance(keywords_text, list):
                    keywords_text = ', '.join(keywords_text)
            else:
                title = item_info.get('name', item_info.get('title', ''))
                intro = item_info.get('overview', '')
                genre = item_info.get('genres', [])
                keywords_text = item_info.get('keywords', [])
                if isinstance(genre, list):
                    genre = ', '.join(genre)
                if isinstance(keywords_text, list):
                    keywords_text = ', '.join(keywords_text)

            # 构建提示词
            prompt = TARGET_PROMPT[scene].replace('<Title/>', title)\
                                         .replace('<Intro/>', intro)\
                                         .replace('<Genre/>', genre)\
                                         .replace('<Keyword/>', keywords_text)\
                                         .replace('<Keyword_num/>', str(target_keyword_num))

            # 使用API生成关键词
            if image_path and os.path.exists(image_path):
                response = client.image_understanding(image_path=image_path, prompt=prompt)
            else:
                response = client.simple_chat(prompt=prompt)

            if response:
                caption, keywords, is_successful = self.keywords_processor._parse_target_response(response, target_keyword_num)

                if is_successful:
                    # 缓存结果
                    # self.cacher.update_keywords(user_id, None, keywords, caption)

                    with self.lock:
                        self.printer.print_info(f"商品 {user_id} 关键词和描述提取成功")
                    return caption, keywords, True, False
                else:
                    return caption, keywords, False, False
            else:
                return '', [], False, False

        except Exception as e:
            with self.lock:
                self.printer.print_error(f"{user_id} 关键词提取失败: {e}")
            return '', [], False, False

    def split_users(self, user_data: Dict, n_splits: int) -> List[Dict]:
        """
        将用户数据划分成n个部分

        Args:
            user_data: 用户数据字典
            n_splits: 划分的份数

        Returns:
            划分后的数据列表
        """
        users = list(user_data.items())
        total_users = len(users)
        users_per_split = math.ceil(total_users / n_splits)

        splits = []
        for i in range(n_splits):
            start_idx = i * users_per_split
            end_idx = min((i + 1) * users_per_split, total_users)

            if start_idx < total_users:
                split_users = dict(users[start_idx:end_idx])
                splits.append(split_users)

        self.printer.print_info(f"用户数据已划分为 {len(splits)} 个部分，每部分约 {users_per_split} 个用户")
        return splits

    def process_split(self, split_data: Dict, split_index: int, item_data: Dict,
                     image_dir: str, output_dir: str, delay: float = 0.1) -> Dict[str, Any]:
        """
        处理单个用户数据分片

        Args:
            split_data: 分片用户数据
            split_index: 分片索引
            item_data: 商品数据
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
            'total_users': len(split_data),
            'processed_users': 0,
            'successful_style_extractions': 0,
            'successful_item_extractions': 0,
            'failed_extractions': 0
        }

        # 结果字典
        results = {
            'style_keywords': {},
            'item_keywords': {},
            'item_captions': {}
        }

        # 处理每个用户
        for user_id, user_info in tqdm(split_data.items(),
                                      desc=f"处理分片 {split_index}",
                                      position=split_index):
            try:
                # 获取用户历史商品信息
                history_item_ids = user_info.get('history_item_ids', [])
                target_item_id = user_info.get('target_item_id')

                # 构建历史商品信息列表
                user_history_items = []
                for item_id in history_item_ids:
                    if str(item_id) in item_data:
                        user_history_items.append(item_data[str(item_id)])

                # 处理风格关键词
                if self.task_type in ['style_kw', 'both']:
                    style_keywords, style_success, style_from_local = self.extract_style_keywords(
                        client, user_id, user_history_items
                    )
                    if style_success:
                        results['style_keywords'][user_id] = style_keywords
                        stats['successful_style_extractions'] += 1
                else:
                    style_from_local = True

                # 处理目标商品关键词
                if self.task_type in ['item_kw', 'both'] and target_item_id:
                    target_item_info = item_data.get(str(target_item_id))
                    if target_item_info:
                        image_path = self._find_image_path(image_dir, str(target_item_id))

                        caption, item_keywords, item_success, item_from_local = self.extract_item_keywords(
                            client, user_id, target_item_info, image_path
                        )

                        if item_success:
                            results['item_keywords'][user_id] = item_keywords
                            results['item_captions'][user_id] = caption
                            stats['successful_item_extractions'] += 1
                else:
                    item_from_local = True

                stats['processed_users'] += 1

                # 添加延时避免API限制
                if delay > 0 and (not style_from_local or not item_from_local):
                    time.sleep(delay)

            except Exception as e:
                with self.lock:
                    self.printer.print_error(f"分片{split_index}: 处理用户时出错: {e}")
                stats['failed_extractions'] += 1
                continue

        # 保存分片结果
        output_file = os.path.join(output_dir, f"split_{split_index}_results.json")
        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)

            with self.lock:
                self.printer.print_info(f"分片{split_index}结果已保存到: {output_file}")
                self.printer.print_info(f"分片{split_index}统计: 总用户{stats['total_users']}, "
                                       f"风格关键词成功{stats['successful_style_extractions']}, "
                                       f"商品关键词成功{stats['successful_item_extractions']}, "
                                       f"失败{stats['failed_extractions']}")
        except Exception as e:
            with self.lock:
                self.printer.print_error(f"保存分片{split_index}结果失败: {e}")
            raise

        return stats

    def process_all_splits_parallel(self, user_info_path: str, item_info_path: str,
                                  image_dir: str, n_splits: int, output_dir: str = None,
                                  max_workers: int = None, delay: float = 0.1) -> List[Dict[str, Any]]:
        """
        并行处理所有用户数据分片

        Args:
            user_info_path: 用户信息文件路径
            item_info_path: 商品信息文件路径
            image_dir: 图片目录路径
            n_splits: 划分的份数
            output_dir: 输出目录
            max_workers: 最大并行工作线程数
            delay: API调用延时

        Returns:
            所有分片的处理统计信息
        """
        # 加载用户信息
        try:
            with open(user_info_path, 'r', encoding='utf-8') as f:
                user_data = json.load(f)
            self.printer.print_info(f"加载用户信息成功，共 {len(user_data)} 个用户")
        except Exception as e:
            self.printer.print_error(f"加载用户信息失败: {e}")
            raise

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
            output_dir = './output/user_keywords_split'
        os.makedirs(output_dir, exist_ok=True)

        # 划分用户数据
        splits = self.split_users(user_data, n_splits)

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
                    item_data,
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

    def _print_overall_stats(self, all_stats: List[Dict[str, Any]]):
        """
        打印总体统计信息
        """
        total_users = sum(stats['total_users'] for stats in all_stats)
        total_processed = sum(stats['processed_users'] for stats in all_stats)
        total_style_successful = sum(stats['successful_style_extractions'] for stats in all_stats)
        total_item_successful = sum(stats['successful_item_extractions'] for stats in all_stats)
        total_failed = sum(stats['failed_extractions'] for stats in all_stats)

        self.printer.print_info("\n=== 总体处理统计 ===")
        self.printer.print_info(f"总用户数: {total_users}")
        self.printer.print_info(f"已处理用户数: {total_processed}")
        self.printer.print_info(f"风格关键词提取成功: {total_style_successful}")
        self.printer.print_info(f"商品关键词提取成功: {total_item_successful}")
        self.printer.print_info(f"提取失败: {total_failed}")

        if total_processed > 0:
            style_success_rate = (total_style_successful / total_processed * 100)
            item_success_rate = (total_item_successful / total_processed * 100)
            self.printer.print_info(f"风格关键词成功率: {style_success_rate:.2f}%")
            self.printer.print_info(f"商品关键词成功率: {item_success_rate:.2f}%")

    def merge_split_results(self, results_dir: str) -> Dict[str, Any]:
        """
        合并所有分片结果并更新缓存

        Args:
            results_dir: 分片结果目录

        Returns:
            合并统计信息
        """
        # 收集所有分片结果
        all_style_keywords = {}
        all_item_keywords = {}
        all_item_captions = {}

        result_files = [f for f in os.listdir(results_dir) if f.endswith('_results.json')]

        for result_file in sorted(result_files):
            result_path = os.path.join(results_dir, result_file)
            try:
                with open(result_path, 'r', encoding='utf-8') as f:
                    split_results = json.load(f)

                all_style_keywords.update(split_results.get('style_keywords', {}))
                all_item_keywords.update(split_results.get('item_keywords', {}))
                all_item_captions.update(split_results.get('item_captions', {}))

                self.printer.print_info(f"加载分片结果: {result_file}")
            except Exception as e:
                self.printer.print_error(f"加载分片结果失败 {result_file}: {e}")
                continue

        # 更新缓存
        for user_id, keywords in all_style_keywords.items():
            self.cacher.update_keywords(user_id, style_kw = keywords)
        for user_id, keywords in all_item_keywords.items():
            self.cacher.update_keywords(user_id, item_kw = keywords)
        for user_id, caption in all_item_captions.items():
            self.cacher.update_keywords(user_id, caption = caption)

        # 统计信息
        stats = {
            'total_style_keywords': len(all_style_keywords),
            'total_item_keywords': len(all_item_keywords),
            'total_item_captions': len(all_item_captions)
        }

        self.printer.print_info("\n=== 合并统计 ===")
        self.printer.print_info(f"风格关键词总数: {stats['total_style_keywords']}")
        self.printer.print_info(f"商品关键词总数: {stats['total_item_keywords']}")
        self.printer.print_info(f"商品描述总数: {stats['total_item_captions']}")
        self.printer.print_info("所有结果已更新到缓存")

        return stats