import torch
from torch.utils.data import Dataset
import json
from PIL import Image
import os
import sys
import numpy as np
import re
import random
import torchvision.transforms as transforms
from typing import List, Dict, Any, Optional
from copy import deepcopy

# Add the parent directory to path to import from datasets folder
from pmg.datasets.dataset_movielens import MovieInfo, UserHistory
from pmg.datasets.dataset_pog import POGOutfitInfo, POGUserHistory, POGSubsetLoader
from pmg.modules.config_manager import ConfigManager,DataConfig
from pmg.modules.callbacks import PrintManager, PrintLevel
from pmg.modules.cache import NoOpCacher


class ConstructedUserHistory:
    """
    基于构造数据集的用户历史模拟类，用于集成到PMG数据处理流程中
    模拟UserHistory和POGUserHistory的接口
    """

    def __init__(self, user_preference_data: Dict[str, Any], data_type: str,
                 movie_info=None, pog_outfit_info=None, image_dir="", print_level=PrintLevel.INFO):
        self.user_preference_data = user_preference_data
        self.data_type = data_type.lower()
        self.movie_info = movie_info
        self.pog_outfit_info = pog_outfit_info
        self.image_dir = image_dir
        self.printer = PrintManager(print_level)

        # 将用户偏好数据转换为列表格式，便于索引访问
        self.data_list = list(user_preference_data.items())

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        """
        获取指定索引的数据项，返回与正常数据集相同的格式
        """
        if idx >= len(self.data_list):
            raise IndexError(f"索引 {idx} 超出数据集大小 {len(self.data_list)}")

        idx, preference_data = self.data_list[idx]

        if self.data_type == 'movie':
            return self._get_movie_entry(idx, preference_data)
        elif self.data_type == 'pog':
            return self._get_pog_entry(idx, preference_data)
        else:
            raise ValueError(f"不支持的数据类型: {self.data_type}")

    def _get_movie_entry(self, idx, preference_data: Dict[str, Any]):
        """
        获取Movie类型的数据条目
        """
        # 获取目标电影信息
        target_item_id = preference_data["ground_truth_movie_id"]
        target_item = None
        if self.movie_info:
            target_movie = self.movie_info.get_movie_by_id(target_item_id)
            if target_movie is not None and len(target_movie) > 0:
                target_item = target_movie.iloc[0].to_dict()

        # 获取历史电影信息
        history_items = []
        history_movie_ids = preference_data.get('history_movie_ids', [])
        if self.movie_info:
            for hist_id in history_movie_ids:
                hist_movie = self.movie_info.get_movie_by_id(hist_id)
                if hist_movie is not None and len(hist_movie) > 0:
                    history_items.append(hist_movie.iloc[0].to_dict())

        # 构造目标图片路径
        target_image_path = os.path.join(self.image_dir, f"{target_item_id}.jpg")

        return {
            'user_id': idx,
            'target_item_id': target_item_id,
            'target_item': target_item,
            'target_image_path': target_image_path,
            'history_items': history_items,
            'history_item_ids': history_movie_ids,
            'history_movie_ids': history_movie_ids,
            'keywords': [],  # 构造数据集中的关键词可以在这里添加
            'data_source': 'constructed'
        }

    def _get_pog_entry(self, idx, preference_data: Dict[str, Any]):
        """
        获取POG类型的数据条目
        """
        # 获取目标outfit信息
        target_item_id = preference_data["target_item_id"]
        target_item = None
        if self.pog_outfit_info:
            target_item = self.pog_outfit_info.get_outfit_by_id(target_item_id)

        # 获取历史outfit信息
        history_items = []
        history_item_ids = preference_data.get('history_item_ids', [])
        if self.pog_outfit_info:
            for hist_id in history_item_ids:
                hist_outfit = self.pog_outfit_info.get_outfit_by_id(hist_id)
                if hist_outfit is not None:
                    history_items.append(hist_outfit)

        # 构造目标图片路径
        target_image_path = os.path.join(self.image_dir, f"{target_item_id}.jpg")

        return {
            'user_id': idx,
            'target_item_id': target_item_id,
            'target_item': target_item,
            'target_image_path': target_image_path,
            'history_items': history_items,
            'history_item_ids': history_item_ids,
            'history_movie_ids': history_item_ids,  # 保持与PMG数据集一致的字段名
            'keywords': [],  # 构造数据集中的关键词可以在这里添加
            'data_source': 'constructed'
        }

    def get_item_info_by_id(self, item_id: str):
        """
        根据item ID获取item信息，与正常数据集接口保持一致
        """
        if self.data_type == 'movie' and self.movie_info:
            movie_data = self.movie_info.get_movie_by_id(item_id)
            if movie_data is not None and not movie_data.empty:
                return movie_data.iloc[0].to_dict()
        elif self.data_type == 'pog' and self.pog_outfit_info:
            return self.pog_outfit_info.get_outfit_by_id(item_id)
        return None


class UserPreferenceParser:
    """
    解析构造数据集格式并生成用户偏好相关数据的解析器
    构造数据集格式: <type>;<user ID>;<history item id>,...,<history item id>,<target item id>;<keyword>,...,<keyword>
    例如:
    movie;1;106,156,6992,2865;695;Comedy,Drama
    POG;1;a66c8b268b16b6d32566aec906cfc21e,a4920edc0bf64acd92586fbe104745c1;plantes, women

    生成用户偏好数据格式:
    对于movie:
    "target item id": {
        "history_movie_ids": [history item id,...,history item id],
        "ground_truth_movie_id": target item id,
        "ground_truth_title": "target item title"
    }
    对于pog:
    "target item id": {
        "history_item_ids": [history item id,...,history item id],
        "target_item_id": target item id,
    }
    """

    def __init__(self, constructed_data_path: str, data_type: str, data_config: DataConfig, cacher=None, print_level=PrintLevel.INFO):
        self.constructed_data_path = constructed_data_path
        self.data_type = data_type.lower()
        self.data_config = data_config
        self.printer = PrintManager(print_level)
        self.parsed_data = []
        self.user_preference_data = {}  # 存储用户偏好数据

        # 使用传入的cacher或创建新的NoOpCacher用于内存管理style keywords和caption
        if cacher is not None:
            self.cacher = cacher
            self.printer.print_info("使用外部传入的缓存实例")
        else:
            self.cacher = NoOpCacher(cache_dir="", printer=self.printer)
            self.printer.print_info("创建新的NoOpCacher实例")

        # 根据数据类型初始化对应的数据加载器
        self.movie_info = None
        self.pog_outfit_info = None
        self.pog_user_history = None

        # 根据数据类型初始化相应的加载器
        if self.data_type == 'movie':
            self._init_movie_loaders()
        elif self.data_type == 'pog':
            self._init_pog_loaders()

    def parse_to_user_preference(self):
        """
        解析构造数据集文件并生成用户偏好数据
        """
        if not os.path.exists(self.constructed_data_path):
            raise FileNotFoundError(f"构造数据集文件不存在: {self.constructed_data_path}")

        self.printer.print_info(f"开始解析构造数据集并生成用户偏好数据: {self.constructed_data_path}")

        with open(self.constructed_data_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        for line_num, line in enumerate(lines, 1):
            line = line.strip()
            if not line or line.startswith('#'):  # 跳过空行和注释行
                continue

            try:
                parsed_entry = self._parse_line(line)
                if parsed_entry:
                    self.parsed_data.append(parsed_entry)
                    # 生成用户偏好数据
                    self._generate_user_preference_entry(parsed_entry)
            except Exception as e:
                self.printer.print_warning(f"解析第{line_num}行时出错: {line} - 错误: {e}")
                continue

        self.printer.print_success(f"成功解析 {len(self.parsed_data)} 条构造数据，生成 {len(self.user_preference_data)} 条用户偏好数据")
        return self.user_preference_data

    def _generate_user_preference_entry(self, entry: Dict[str, Any]):
        """
        根据解析的条目生成用户偏好数据
        """
        target_item_id = entry['target_item_id']
        data_type = entry['type'].lower()
        user_id = entry['user_id']

        # 如果存在style keywords和caption，存储到NoOpCacher中
        if 'style_keywords' in entry and 'caption' in entry and 'target_keywords' in entry:
            try:
                self.cacher.save_keywords(
                    user_id,
                    style_kw=entry['style_keywords'],
                    item_kw=entry['target_keywords'],
                    caption=entry['caption']
                )
                self.printer.print_info(f"已将用户 {user_id} 的style keywords和caption存储到内存缓存")
            except Exception as e:
                self.printer.print_warning(f"存储style keywords和caption时出错: {e}")

        if data_type == 'movie' and self.data_type == data_type:
            # 获取目标电影标题
            target_title = ""
            if self.movie_info:
                target_movie = self.movie_info.get_movie_by_id(target_item_id)
                if target_movie is not None and not target_movie.empty:
                    target_title = target_movie.iloc[0]['title'] if 'title' in target_movie.columns else ""

            preference_entry = {
                "history_movie_ids": entry['history_item_ids'],
                "ground_truth_movie_id": target_item_id,
                "ground_truth_title": target_title
            }
            self.user_preference_data[entry["user_id"]] = preference_entry
            return preference_entry

        elif data_type == 'pog' and self.data_type == data_type:
            preference_entry = {
                "history_item_ids": entry['history_item_ids'],
                "target_item_id": target_item_id,
            }
            self.user_preference_data[entry["user_id"]] = preference_entry
            return preference_entry

        else:
            self.printer.print_warning(f"当前数据类型为{self.data_type}，不支持的数据类型: {data_type}")
            return None

    def _parse_line(self, line: str) -> Optional[Dict[str, Any]]:
        """
        解析单行构造数据
        格式: <type>;<user ID>;<history item id>,...,<history item id>,<target item id>
        或者: <type>;<user ID>;<history item id>,...,<history item id>,<target item id>;<style keywords>;<target keywords>;<caption>
        """
        parts = line.split(';')
        if len(parts) not in [3, 6]:
            raise ValueError(f"格式错误，应为3个或6个部分，实际为{len(parts)}个部分")

        # 基本解析
        data_type = parts[0].strip()
        user_id = parts[1].strip()
        item_sequence = parts[2].strip()

        # 解析item序列
        item_ids = [item_id.strip() for item_id in item_sequence.split(',')]
        if len(item_ids) < 2:
            raise ValueError("item序列至少需要包含1个历史item和1个目标item")

        history_item_ids = item_ids[:-1]
        target_item_id = item_ids[-1]
        # print("history_item_ids: ", history_item_ids)
        # print("target_item_id: ", target_item_id)
        result = {
            'type': data_type,
            'user_id': user_id,
            'history_item_ids': history_item_ids,
            'target_item_id': target_item_id,
        }

        # 解析style keywords和caption（如果存在）
        style_keywords = []
        target_keywords = []
        caption = ""
        if len(parts) == 6:
            style_keywords_str = parts[3].strip()  # 第4个部分是style keywords
            target_keywords_str = parts[4].strip()  # 第5个部分是target keywords
            caption = parts[5].strip()  # 第6个部分是caption
            style_keywords = [kw.strip() for kw in style_keywords_str.split(',') if kw.strip()]
            target_keywords = [kw.strip() for kw in target_keywords_str.split(',') if kw.strip()]
            result['style_keywords'] = style_keywords
            result['target_keywords'] = target_keywords
            result['caption'] = caption
            print("style_keywords: ", style_keywords)
            print("target_keywords: ", target_keywords)
            print("caption: ", caption)

        return result

    def _init_movie_loaders(self):
        """
        初始化Movie数据集加载器
        """
        if self.movie_info is None:
            movie_info_path = self.data_config.movie_info_path
            image_dir = self.data_config.image_dir
            ref_dir = self.data_config.reference_dir
            links_path = self.data_config.link_path

            self.movie_info = MovieInfo(movie_info_path, image_dir, ref_dir, links_path=links_path)
            self.printer.print_info("已初始化Movie数据加载器")

    def _init_pog_loaders(self):
        """
        初始化POG数据集加载器
        """
        if self.pog_outfit_info is None:
            pog_base_path = self.data_config.dataset_base_path

            pog_loader = POGSubsetLoader(pog_base_path, max=1200)
            self.pog_outfit_info, self.pog_user_history = pog_loader.load_datasets()
            self.printer.print_info("已初始化POG数据加载器")