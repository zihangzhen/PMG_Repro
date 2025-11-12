#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SiliconFlow API调用脚本
基于trainer.py中的关键词获取方式，使用SiliconFlow API生成caption和item keywords
并通过PMG cacher更新缓存

参考文档: https://docs.siliconflow.cn/cn/api-reference/chat-completions/chat-completions#vlm
"""

import os
import json
import time
import argparse
from pandas.core.arraylike import default_array_ufunc
import yaml
import sys
from typing import List, Dict, Tuple, Optional, Any

# 导入PMG组件
from pmg.modules.cache import PMGCacher
from pmg.modules.callbacks import PrintManager, PrintLevel
from pmg.modules.config_manager import ConfigManager
from pmg.modules.prompts import TARGET_PROMPT, STYLE_PROMPT
from pmg.modules.siliconflow_client import SiliconFlowClient, SiliconFlowConfig, create_client


class MovieUserKeywordsGenerator:
    """
    使用SiliconFlow API生成关键词和caption的工具类
    基于 SiliconFlowClient 模块实现
    """

    def __init__(self, config_path: str = None, api_key: str = None, printer: PrintManager = None):
        """
        初始化SiliconFlow关键词生成器

        Args:
            config_path: 配置文件路径 preprocess_config.yaml
            api_key: SiliconFlow API密钥 (可选，优先从环境变量读取)
            printer: 打印管理器
        """
        # 打印管理器
        self.printer = printer if printer else PrintManager(PrintLevel.INFO)

        # 加载配置
        self.config = self._load_config(config_path)

        # 获取任务类型配置
        self.task_type = self.config.get('siliconflow', {}).get('task_type', self.config.get('task_type', 'both'))
        self.printer.print_info(f"任务类型: {self.task_type}")

        # 创建 SiliconFlow 客户端
        try:
            # 从配置中获取模型信息
            model = self.config.get('siliconflow', {}).get('model', 'Qwen/Qwen2.5-7B-Instruct')
            self.client = create_client(
                api_key=api_key,
                default_model=model,
                default_max_tokens=self.config.get('inference', {}).get('api_params', {}).get('max_tokens', 2048),
                default_temperature=self.config.get('inference', {}).get('api_params', {}).get('temperature', 0.7),
                default_top_p=self.config.get('inference', {}).get('api_params', {}).get('top_p', 0.9),
                image_max_size=self._parse_image_max_size(self.config.get('inference', {}).get('api_params', {}).get('image_max_size', (512, 512))),
                image_quality=int(self.config.get('inference', {}).get('api_params', {}).get('image_quality', 85)),
                timeout=self.config.get('inference', {}).get('timeout', 30),
                max_retries=self.config.get('error_handling', {}).get('max_retries', 3),
                retry_delay=self.config.get('error_handling', {}).get('retry_interval', 1.0)
            )

        except Exception as e:
            self.printer.print_error(f"初始化 SiliconFlow 客户端失败: {e}")
            raise

        # 关键词生成配置
        self.style_keyword_num = self.config.get('inference', {}).get('style_keyword_num', 20)
        self.target_keyword_num = self.config.get('inference', {}).get('target_keyword_num', 20)

        # 场景配置
        self.scene = self.config.get('inference', {}).get('scene', 'movie')

        # 缓存管理器
        cache_dir = self.config.get('cache', {}).get('cache_dir', './cache')
        self.cacher = PMGCacher(cache_dir, self.printer,
                               use_memory_first=self.config.get('cache', {}).get('use_memory_first', True))
        self.cacher.set_scene(self.scene)

        # 限流配置
        self.batch_delay_seconds = 0 # self.config.get('performance', {}).get('batch_size', 1.0)

    def _load_config(self, config_path: str = None) -> Dict[str, Any]:
        """
        加载配置文件，优先使用preprocess_config.yaml

        Args:
            config_path: 配置文件路径

        Returns:
            配置字典
        """
        if config_path is None:
            # 优先使用 preprocess_config.yaml
            config_dir = os.path.join(os.path.dirname(__file__), '..', 'config')
            preprocess_config = os.path.join(config_dir, 'preprocess_config.yaml')

            if os.path.exists(preprocess_config):
                config_path = preprocess_config
            else:
                self.printer.print_warning("未找到配置文件，使用默认配置")
                return self._get_default_config()

        if not os.path.exists(config_path):
            self.printer.print_warning(f"配置文件不存在: {config_path}，使用默认配置")
            return self._get_default_config()

        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)

            self.printer.print_info(f"已加载配置文件: {config_path}")
            return config
        except Exception as e:
            self.printer.print_error(f"加载配置文件失败: {e}，使用默认配置")
            return self._get_default_config()

    def _get_default_config(self) -> Dict[str, Any]:
        """
        获取默认配置，匹配新的配置文件结构

        Returns:
            默认配置字典
        """
        return {
            'model': {
                'default_model': 'Qwen/Qwen2.5-7B-Instruct'
            },
            'inference': {
                'scene': 'movie',
                'style_keyword_num': 20,
                'target_keyword_num': 20,
                'timeout': 30,
                'api_params': {
                    'max_tokens': 2048,
                    'temperature': 0.7,
                    'top_p': 0.9
                }
            },
            'cache': {
                'cache_dir': './cache',
                'enabled': True,
                'use_memory_first': True
            },
            'error_handling': {
                'max_retries': 3,
                'retry_interval': 1.0,
                'continue_on_error': True
            },
            'performance': {
                'batch_size': 1.0
            },
            'logging': {
                'level': 'INFO',
                'show_progress': True
            }
        }

    def _parse_image_max_size(self, value) -> tuple:
        """
        解析图像最大尺寸参数，支持字符串、列表和元组格式

        Args:
            value: 图像尺寸值，可能是字符串"(width, height)"、列表[width, height]或元组(width, height)

        Returns:
            tuple: 图像尺寸元组
        """
        if isinstance(value, tuple):
            return value
        elif isinstance(value, list) and len(value) == 2:
            try:
                return (int(value[0]), int(value[1]))
            except (ValueError, TypeError) as e:
                self.printer.print_warning(f"无法解析image_max_size列表: {value}，使用默认值(512, 512)")
                return (512, 512)
        elif isinstance(value, str):
            try:
                # 移除括号并分割
                value = value.strip('()')
                width, height = map(int, value.split(','))
                return (width, height)
            except (ValueError, AttributeError) as e:
                self.printer.print_warning(f"无法解析image_max_size字符串: {value}，使用默认值(512, 512)")
                return (512, 512)
        else:
            self.printer.print_warning(f"image_max_size格式不正确: {value}，使用默认值(512, 512)")
            return (512, 512)



    def generate_style_keywords(self, user_history_items: List[Dict]) -> List[str]:
        """
        生成风格关键词（仿照trainer.py中的实现）

        Args:
            user_history_items: 用户历史项目列表

        Returns:
            List[str]: 风格关键词列表
        """
        if not user_history_items:
            return []

        try:
            # 处理历史项目文本
            items_text = ' '.join(['%d. %s' % (i+1, self._process_history_item(item))
                                  for i, item in enumerate(user_history_items)])

            # 构建提示词
            style_keyword_num = self.style_keyword_num
            prompt = STYLE_PROMPT[self.scene].replace('<Keyword_num/>', str(style_keyword_num)).replace('<Items/>', items_text)

            # 使用 SiliconFlowClient 调用API
            response = self.client.simple_chat(
                prompt=prompt
            )
            if response:
                return self._parse_keywords(response, style_keyword_num)
            else:
                self.printer.print_error(f"生成风格关键词失败, response: {response}")
                return None

        except Exception as e:
            self.printer.print_error(f"生成风格关键词失败: {e}")
            return None

    def generate_target_keywords(self, target_item: Dict, image_path: str = None) -> Tuple[str, List[str], bool]:
        """
        生成目标关键词和caption（仿照trainer.py中的实现）

        Args:
            target_item: 目标项目信息
            image_path: 可选的图像路径，用于视觉理解

        Returns:
            Tuple[caption, keywords, is_successful]: 生成的caption、关键词列表和是否成功
        """
        try:
            # 准备文本信息
            if self.scene == 'movie':
                title = target_item.get('name', target_item.get('title', ''))
                intro = target_item.get('overview', '')
                genre = target_item.get('genres', [])
                keywords = target_item.get('keywords', [])
                if isinstance(genre, list):
                    genre = ', '.join(genre)
                if isinstance(keywords, list):
                    keywords = ', '.join(keywords)
            elif self.scene == 'POG':
                title = target_item.get('title', '')
                intro = target_item.get('description', '')
                genre = target_item.get('category', '')
                keywords = ''
            else:
                self.printer.print_warning(f"未知的场景类型: {self.scene}")
                return '', [], False

            # 构建提示词
            target_keyword_num = self.target_keyword_num
            prompt = TARGET_PROMPT[self.scene].replace('<Title/>', title)\
                                             .replace('<Intro/>', intro)\
                                             .replace('<Genre/>', genre)\
                                             .replace('<Keyword/>', keywords)\
                                             .replace('<Keyword_num/>', str(target_keyword_num))

            # 使用 SiliconFlowClient 调用API
            if image_path and os.path.exists(image_path):
                # 使用图像理解功能
                self.printer.print_info(f"已添加图像到API请求: {image_path}")
                response = self.client.image_understanding(
                    image_path=image_path,
                    prompt=prompt
                )
            else:
                # 使用简单聊天功能
                response = self.client.simple_chat(
                    prompt=prompt
                )
            if response:
                return self._parse_target_response(response, target_keyword_num)
            else:
                return '', [], False

        except Exception as e:
            self.printer.print_warning(f"生成目标关键词失败: {e}")
            return '', [], False

    def _process_history_item(self, item: Dict) -> str:
        """
        处理单个历史项目为描述字符串（仿照trainer.py中的实现）
        """
        if self.scene == 'movie':
            name = item.get('name', item.get('title', ''))
            genre = item.get('genre', item.get('genres', []))
            if isinstance(genre, list):
                genre = ', '.join(genre)

            if 'keywords' in item and isinstance(item['keywords'], list) and len(item['keywords']) > 0:
                return f"{name}({genre}): {', '.join(item['keywords'][:5])}."
            else:
                return f"{name}({genre})."
        else:
            return item.get('title', '')

    def _parse_keywords(self, response: str, max_keywords: int) -> List[str]:
        """
        解析风格关键词响应（仿照trainer.py中的实现）
        """
        import re

        keywords = []
        try:
            # 方法1: 尝试匹配编号格式
            patterns = [
                r'\d+\.\s*\*\*([^*]+)\*\*',  # 匹配 "1. **Drama**" 格式
                r'\d+\.\s*([a-zA-Z\s\'-]+)',  # 匹配 "1. Drama" 格式
                r'\d+\)\s*\*\*([^*]+)\*\*',   # 匹配 "1) **Drama**" 格式
                r'\d+\)\s*([a-zA-Z\s\'-]+)',  # 匹配 "1) Drama" 格式
            ]

            for pattern in patterns:
                matches = re.findall(pattern, response)
                if matches:
                    keywords = [x.strip() for x in matches if x.strip()]
                    break

            # 方法2: 如果没有匹配到编号格式，尝试按行分割
            if not keywords:
                lines = response.strip().split('\n')
                for line in lines:
                    line = line.strip()
                    if line:
                        # 去除可能的前缀
                        for prefix in ['- ', '* ', '• ']:
                            if line.startswith(prefix):
                                line = line[len(prefix):].strip()

                        # 去除markdown格式
                        line = re.sub(r'\*\*([^*]+)\*\*', r'\1', line)
                        line = re.sub(r'\*([^*]+)\*', r'\1', line)

                        # 去除编号
                        line = re.sub(r'^\d+[\.\)\s]*', '', line)

                        if line and not line.lower().startswith(('the keywords', 'keywords', 'assistant', 'human')):
                            keywords.append(line.strip())

            # 清理关键词
            keywords = [kw.strip() for kw in keywords if kw.strip()]

            # 限制关键词数量
            if len(keywords) > max_keywords:
                keywords = keywords[:max_keywords]

        except Exception as e:
            self.printer.print_error(f"解析style keywords失败: {e}")
            keywords = []

        return keywords

    def _parse_target_response(self, response: str, max_keywords: int) -> Tuple[str, List[str], bool]:
        """
        解析目标响应，提取描述和关键词（仿照trainer.py中的实现）
        """
        import re

        caption = ""
        keywords = []

        try:
            # 使用正则表达式进行更灵活的解析，不考虑大小写
            caption_markers_re = r"(the caption is:|caption:|The caption is:|Caption:)"
            keywords_markers_re = r"(the keywords are:|keywords:|The keywords are:|Keywords:)"

            caption_match = re.search(caption_markers_re, response, re.IGNORECASE)
            keywords_match = re.search(keywords_markers_re, response, re.IGNORECASE)

            if caption_match and keywords_match:
                caption_text = response[caption_match.end():keywords_match.start()]
                keywords_text = response[keywords_match.end():]
            elif caption_match:
                caption_text = response[caption_match.end():]
                keywords_text = ""
            else:
                # 如果没有找到标记，尝试整体解析
                caption_text = response
                keywords_text = ""

            # 清理caption
            caption = caption_text.strip().strip('[]')

            # 解析关键词
            keywords = self._parse_keywords(keywords_text, max_keywords=max_keywords)

        except Exception as e:
            self.printer.print_warning(f"解析targetPrompt响应时出错: {response}")
            self.printer.print_warning(f"异常: {e}")
            return response.strip(), [], False  # 发生错误时将整个响应作为caption返回

        is_successful = bool(caption and keywords)
        return caption, keywords, is_successful

    def auto_construct_batch_data(self, user_ids: List[str] = None) -> List[Dict[str, Any]]:
        """
        自动构造batch数据，根据task_type决定处理模式
        从preprocess_config.yaml中读取真实的数据路径和文件

        Args:
            user_ids: 指定的用户ID列表，如果为None则自动生成
            num_users: 当user_ids为None时生成的全部用户

        Returns:
            构造的batch数据列表
        """
        batch_data = []

        # 从配置中获取数据路径
        movie_info_path = self.config['data'].get('movie_info_path')
        user_info_path = self.config['data'].get('user_info_path')

        # 加载电影信息和用户信息
        movies_info = self._load_movies_info(movie_info_path)
        users_info = self._load_users_info(user_info_path)

        # 如果没有指定用户ID，则从真实数据中选择
        if user_ids is None:
            if users_info:
                # 应用测试限制
                test_limit = self.config.get('inference', {}).get('test_limit')
                users_info_list = list(users_info.items())[:test_limit]
                users_info = dict(users_info_list)
                user_ids = [user_uid for user_uid in users_info.keys()]
            else:
                raise ValueError("没有真实用户数据，无法自动构造batch数据")

        self.printer.print_info(f"任务类型: {self.task_type}，将处理 {len(user_ids)} 个用户")

        for user_id in user_ids:
            try:
                # 获取用户历史数据和target
                if not users_info or str(user_id) not in users_info:
                    self.printer.print_warning(f"用户 {user_id} 没有真实数据，跳过")
                    continue

                # 获取目标item
                user_data = users_info[str(user_id)]
                target_item_id = user_data['ground_truth_movie_id']

                # 根据task_type构造不同的batch_item
                if self.task_type == 'style_kw':
                    # 只生成风格关键词
                    user_history_items = self._get_user_history_items(user_data, movies_info)
                    batch_item = {
                        'user_id': user_id,
                        'task_type': 'style_kw',
                        'history_movie_ids': user_data['history_movie_ids'],
                        'history_items': user_history_items
                    }
                    batch_data.append(batch_item)
                elif self.task_type == 'item_kw':
                    # 只生成目标关键词
                    target_item = movies_info[str(target_item_id)]
                    batch_item = {
                        'user_id': user_id,
                        'task_type': 'item_kw',
                        'target_item': target_item,
                        'target_movie_id': target_item_id,
                        'image_path': os.path.join(self.config['data'].get('image_dir'),f"{target_item_id}.jpg")
                    }
                    batch_data.append(batch_item)
                elif self.task_type == 'both':
                    # 生成两种类型的关键词，分别创建两个batch_item
                    user_history_items = self._get_user_history_items(user_data, movies_info)
                    style_batch_item = {
                        'user_id': user_id,
                        'task_type': 'style_kw',
                        'history_movie_ids': [item.get('movieId') for item in user_history_items if item.get('movieId')],
                        'history_items': user_history_items
                    }
                    target_item = movies_info[str(target_item_id)]
                    item_batch_item = {
                        'user_id': user_id,
                        'task_type': 'item_kw',
                        'target_item': target_item,
                        'target_movie_id': target_item_id,
                        'image_path': os.path.join(self.config['data'].get('image_dir'),f"{target_item_id}.jpg")
                    }
                    batch_data.append(style_batch_item)
                    batch_data.append(item_batch_item)

            except Exception as e:
                self.printer.print_warning(f"构造用户 {user_id} 的batch数据失败: {e}")
                continue

        self.printer.print_info(f"自动构造了 {len(batch_data)} 个batch项目 (任务类型: {self.task_type})")
        return batch_data

    def _load_movies_info(self, movie_info_path: str) -> Dict[str, Any]:
        """
        加载电影信息数据

        Args:
            movie_info_path: 电影信息文件路径

        Returns:
            电影信息字典
        """
        if not movie_info_path or not os.path.exists(movie_info_path):
            self.printer.print_warning(f"电影信息文件不存在: {movie_info_path}")
            return {}

        try:
            with open(movie_info_path, 'r', encoding='utf-8') as f:
                movies_info = json.load(f)
            self.printer.print_info(f"成功加载 {len(movies_info)} 部电影信息")
            return movies_info
        except Exception as e:
            self.printer.print_error(f"加载电影信息失败: {e}")
            return {}

    def _load_users_info(self, user_summary_path: str) -> Dict[str, Any]:
        """
        加载用户信息数据

        Args:
            user_summary_path: 用户信息文件路径

        Returns:
            用户信息字典
        """
        if not user_summary_path or not os.path.exists(user_summary_path):
            self.printer.print_warning(f"用户信息文件不存在: {user_summary_path}")
            return {}

        try:
            with open(user_summary_path, 'r', encoding='utf-8') as f:
                users_info = json.load(f)
            self.printer.print_info(f"成功加载 {len(users_info)} 个用户信息")
            return users_info
        except Exception as e:
            self.printer.print_error(f"加载用户信息失败: {e}")
            return {}

    def _get_user_history_items(self, user_data: Dict, movies_info: Dict) -> List[Dict]:
        """
        获取用户历史项目列表

        Args:
            user_data: 用户数据
            movies_info: 电影信息字典

        Returns:
            用户历史项目列表
        """
        history_items = []

        # 从用户数据中获取历史电影ID
        history_movie_ids = user_data.get('history_movie_ids', [])

        for movie_id in history_movie_ids:
            if str(movie_id) in movies_info:
                movie_info = movies_info[str(movie_id)]
                history_items.append(movie_info)

        return history_items

    def _get_random_target_item(self, movies_info: Dict, user_history_items: List[Dict]) -> Dict:
        """
        从电影信息中随机选择一个目标项目（不在用户历史中）

        Args:
            movies_info: 电影信息字典
            user_history_items: 用户历史项目列表

        Returns:
            目标项目信息
        """
        import random

        # 获取用户历史电影ID
        history_movie_ids = {item.get('movieId') for item in user_history_items if item.get('movieId')}

        # 过滤出不在历史中的电影
        available_movies = []
        for movie_id, movie_info in movies_info.items():
            if movie_info.get('movieId') not in history_movie_ids:
                available_movies.append(movie_info)

        if available_movies:
            return random.choice(available_movies)
        else:
            # 如果没有可用电影，随机选择一个
            return random.choice(list(movies_info.values()))

    def _generate_mock_history_items(self) -> List[Dict]:
        """
        生成模拟的用户历史项目

        Returns:
            模拟的历史项目列表
        """
        import random

        sample_movies = [
            {"movieId": "1", "title": "阿凡达", "overview": "一部关于外星世界的科幻史诗电影", "genres": ["科幻"], "year": 2009},
            {"movieId": "2", "title": "泰坦尼克号", "overview": "一个关于爱情与灾难的经典故事", "genres": ["爱情", "剧情"], "year": 1997},
            {"movieId": "3", "title": "复仇者联盟", "overview": "超级英雄团队拯救世界的动作大片", "genres": ["动作", "科幻"], "year": 2012},
            {"movieId": "4", "title": "盗梦空间", "overview": "一部关于梦境与现实的烧脑悬疑片", "genres": ["悬疑", "科幻"], "year": 2010},
            {"movieId": "5", "title": "星际穿越", "overview": "探索宇宙深处的科幻冒险", "genres": ["科幻", "剧情"], "year": 2014}
        ]

        # 随机选择3-5部电影作为历史
        history_count = random.randint(3, 5)
        return random.sample(sample_movies, min(history_count, len(sample_movies)))

    def get_style_keywords_from_history(self, history_items: List[Dict[str, Any]]) -> List[str]:
        """
        从历史项目中提取风格关键词，参考trainer.py中的实现

        Args:
            history_items: 历史项目列表

        Returns:
            风格关键词列表
        """
        if not history_items:
            return ["movie", "poster", "cinematic"]

        # 构建历史项目的描述文本
        history_text = ""
        for item in history_items:
            title = item.get('title', '')
            intro = item.get('intro', '')
            genre = item.get('genre', '')
            year = item.get('year', '')

            item_desc = f"电影《{title}》({year}): {intro} [类型: {genre}]"
            history_text += item_desc + "\n"

        # 调用API生成风格关键词
        style_keywords = self.generate_style_keywords(history_items)
        return style_keywords

    def get_target_keywords_and_caption(self, target_item: Dict[str, Any], image_path: str = None) -> Tuple[str, List[str]]:
        """
        从目标项目中获取caption和关键词，参考trainer.py中的实现

        Args:
            target_item: 目标项目信息
            image_path: 可选的图像路径

        Returns:
            (caption, target_keywords)的元组
        """
        # 调用API生成caption和关键词
        caption, keywords, success = self.generate_target_keywords(target_item, image_path)

        if success:
            return caption, keywords
        else:
            # 返回默认值
            default_caption = ""
            default_keywords = ""
            return default_caption, default_keywords

    def batch_update_cache(self, user_data_list: List[Dict], force_update: bool = False) -> Dict[str, int]:
        """
        批量更新用户缓存

        Args:
            user_data_list: 用户数据列表，每个元素包含 user_id, history_items, target_item, image_path
            force_update: 是否强制更新缓存

        Returns:
            Dict[str, int]: 更新统计信息
        """
        stats = {'success': 0, 'failed': 0, 'skipped': 0}

        for i, user_data in enumerate(user_data_list):
            user_id = user_data.get('user_id')
            history_items = user_data.get('history_items', [])
            target_item = user_data.get('target_item', {})
            image_path = user_data.get('image_path')

            self.printer.print_info(f"处理用户 {user_id} ({i+1}/{len(user_data_list)})...")

            try:
                success = self.process(user_id, history_items, target_item, image_path, force_update)
                if success:
                    stats['success'] += 1
                else:
                    stats['failed'] += 1

                # 添加延迟以避免API限流
                time.sleep(1)

            except Exception as e:
                self.printer.print_error(f"处理用户 {user_id} 时发生异常: {e}")
                stats['failed'] += 1

        self.printer.print_success(f"批量更新完成: 成功 {stats['success']}, 失败 {stats['failed']}, 跳过 {stats['skipped']}")
        return stats


    def process_auto_batch(self, batch_data: List[Dict], force_update: bool = False) -> Dict[str, int]:
        """
        处理自动构造的batch数据，根据task_type分别处理

        Args:
            batch_data: 自动构造的batch数据列表
            force_update: 是否强制更新缓存

        Returns:
            处理统计信息
        """
        stats = {'success': 0, 'failed': 0, 'skipped': 0}

        for i, batch_item in enumerate(batch_data):
            user_id = batch_item.get('user_id')
            task_type = batch_item.get('task_type')

            self.printer.print_info(f"处理用户 {user_id} - {task_type} ({i+1}/{len(batch_data)})...")

            try:
                success = self.process_single_task(batch_item, force_update)
                if success:
                    stats['success'] += 1
                else:
                    stats['failed'] += 1

                # 添加延迟以避免API限流
                time.sleep(self.batch_delay_seconds)

            except Exception as e:
                self.printer.print_error(f"处理用户 {user_id} - {task_type} 时发生异常: {e}")
                stats['failed'] += 1

        return stats

    def process_single_task(self, batch_item: Dict, force_update: bool = False) -> bool:
        """
        处理单个任务项目，根据task_type决定处理方式

        Args:
            batch_item: 包含任务信息的字典
            force_update: 是否强制更新

        Returns:
            是否成功处理
        """
        user_id = batch_item.get('user_id')
        task_type = batch_item.get('task_type')

        try:
            if task_type == 'style_kw':
                # 处理风格关键词生成
                history_items = batch_item.get('history_items', [])
                return self._process_style_keywords(user_id, history_items, force_update)
            elif task_type == 'item_kw':
                # 处理目标关键词生成
                target_item = batch_item.get('target_item', {})
                image_path = batch_item.get('image_path')
                return self._process_target_keywords(user_id, target_item, image_path, force_update)
            else:
                self.printer.print_error(f"未知的任务类型: {task_type}")
                return False

        except Exception as e:
            self.printer.print_error(f"处理用户 {user_id} 任务 {task_type} 失败: {e}")
            return False

    def _process_style_keywords(self, user_id: str, history_items: List[Dict], force_update: bool = False) -> bool:
        """
        处理风格关键词生成
        """
        try:
            # 检查是否需要更新
            if not force_update and self.cacher.keywords_exists(user_id, keyword="style_kw"):
                self.printer.print_info(f"用户 {user_id} 的风格关键词已存在，跳过更新")
                return True

            # 生成风格关键词
            self.printer.print_debug(f"为用户 {user_id} 生成风格关键词...")
            style_keywords = self.get_style_keywords_from_history(history_items)

            if style_keywords:
                # 保存风格关键词到缓存
                self.cacher.update_keywords(user_id, style_kw=style_keywords)
                self.printer.print_success(f"成功更新用户 {user_id} 的风格关键词")
                return True
            else:
                self.printer.print_warning(f"用户 {user_id} 风格关键词生成失败")
                return False

        except Exception as e:
            self.printer.print_error(f"处理用户 {user_id} 风格关键词失败: {e}")
            return False

    def _process_target_keywords(self, user_id: str, target_item: Dict, image_path: str = None, force_update: bool = False) -> bool:
        """
        处理目标关键词和caption生成
        """
        try:
            # 检查是否需要更新
            if not force_update and self.cacher.keywords_exists(user_id, keyword="item_kw") and self.cacher.keywords_exists(user_id, keyword="caption"):
                self.printer.print_info(f"用户 {user_id} 的目标关键词已存在，跳过更新")
                return True

            # 生成目标关键词和caption
            self.printer.print_debug(f"为用户 {user_id} 生成目标关键词和caption...")
            caption, target_keywords = self.get_target_keywords_and_caption(target_item, image_path)

            if caption or target_keywords:
                # 保存目标关键词和caption到缓存
                self.cacher.update_keywords(user_id, item_kw=target_keywords, caption=caption)
                self.printer.print_success(f"成功更新用户 {user_id} 的目标关键词和caption")
                return True
            else:
                self.printer.print_warning(f"用户 {user_id} 目标关键词生成失败")
                return False

        except Exception as e:
            self.printer.print_error(f"处理用户 {user_id} 目标关键词失败: {e}")
            return False

    def process(self, user_id: str, history_items: List[Dict], target_item: Dict,
                         image_path: str = None, force_update: bool = False) -> bool:
        """
        更新单个用户的缓存，参考trainer.py中的实现（保持向后兼容）

        Args:
            user_id: 用户ID
            history_items: 历史项目列表
            target_item: 目标项目
            image_path: 可选的图像路径
            force_update: 是否强制更新

        Returns:
            是否成功更新
        """
        try:
            # 检查是否需要更新
            if not force_update:
                if (self.cacher.keywords_exists(user_id) and
                    self.cacher.embeddings_exists(user_id)):
                    self.printer.print_info(f"用户 {user_id} 的缓存已存在，跳过更新")
                    return True

            # 1. 生成风格关键词
            # self.printer.print_debug(f"为用户 {user_id} 生成风格关键词...")
            # style_keywords = self.get_style_keywords_from_history(history_items)
            style_keywords = None

            # 2. 生成目标关键词和caption
            self.printer.print_debug(f"为用户 {user_id} 生成目标关键词和caption...")
            caption, target_keywords = self.get_target_keywords_and_caption(target_item, image_path)

            # 3. 保存关键词到缓存
            self.cacher.update_keywords(user_id, style_keywords, target_keywords, caption)

            # 4. 生成并保存embeddings（这里模拟，实际应该调用embedding模型）
            # 注意：在实际应用中，这里应该调用真实的embedding模型
            # embeddings_data = {
            #     'style_emb': f"style_embedding_for_{user_id}",  # 模拟embedding
            #     'target_emb': f"target_embedding_for_{user_id}",
            #     'caption_emb': f"caption_embedding_for_{user_id}"
            # }
            # self.cacher.save_embeddings(user_id, embeddings_data)

            self.printer.print_success(f"成功更新用户 {user_id} 的缓存")
            return True

        except Exception as e:
            self.printer.print_error(f"更新用户 {user_id} 缓存失败: {e}")
            return False


def main():
    """
    主函数，提供命令行接口
    """
    parser = argparse.ArgumentParser(description="SiliconFlow关键词生成器")
    parser.add_argument("--api_key", type=str, help="SiliconFlow API密钥（可选，优先从环境变量SILICONFLOW_API_KEY读取）")
    parser.add_argument("--config_path", type=str, default="pmg/config/preprocess_config.yaml", help="配置文件路径")
    parser.add_argument("--user_id", type=int, help="单个用户ID")
    parser.add_argument("--batch_file", type=str, help="批量处理的JSON文件路径")
    parser.add_argument("--image_path", type=str, help="图像文件路径")
    parser.add_argument("--force_update", action="store_true", help="强制更新缓存")
    parser.add_argument("--scene", type=str, default="movie", choices=["movie"], help="场景类型")
    parser.add_argument("--user_ids", type=str, nargs="+", help="指定的用户ID列表（用于自动构造）")

    args = parser.parse_args()

    # 初始化打印管理器
    printer = PrintManager(PrintLevel.INFO)

    # 初始化关键词生成器
    generator = MovieUserKeywordsGenerator(
        config_path=args.config_path,
        api_key=args.api_key,
        printer=printer
    )
    generator.cacher.set_scene(args.scene)

    if args.user_id:
        # 单用户处理模式
        printer.print_info(f"单用户处理模式: 用户ID {args.user_id}")

        # 这里需要提供用户历史数据和目标项目数据
        # 实际使用时应该从数据库或文件中加载
        user_history_items = []  # 需要从实际数据源加载
        target_item = {}  # 需要从实际数据源加载

        success = generator.process(
            args.user_id, user_history_items, target_item,
            args.image_path, args.force_update
        )

        if success:
            printer.print_success("用户缓存更新成功")
        else:
            printer.print_error("用户缓存更新失败")

    elif args.batch_file:
        # 批量处理模式
        printer.print_info(f"批量处理模式: 文件 {args.batch_file}")

        try:
            with open(args.batch_file, 'r', encoding='utf-8') as f:
                user_data_list = json.load(f)

            stats = generator.batch_update_cache(user_data_list, args.force_update)
            printer.print_success(f"批量处理完成: {stats}")

        except Exception as e:
            printer.print_error(f"批量处理失败: {e}")

    else:
        # 自动构造batch数据并处理
        printer.print_info("=== 自动构造batch数据模式 ===")
        batch_data = generator.auto_construct_batch_data(
            user_ids=args.user_ids
        )

        # 处理构造的batch数据
        results = generator.process_auto_batch(batch_data, args.force_update)
        printer.print_success("\n=== 处理完成 ===")
        printer.print_info(f"成功处理: {results['success']} 个用户")
        printer.print_info(f"失败处理: {results['failed']} 个用户")
        printer.print_info(f"跳过处理: {results['skipped']} 个用户")


if __name__ == "__main__":
    main()