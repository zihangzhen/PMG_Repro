import os
import json
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import CLIPModel, CLIPProcessor


class POGOutfitInfo(Dataset):
    """
    用于加载POG服装信息的数据集
    对应MovieInfo，处理item_data_path中的数据
    """
    def __init__(self, dataset_path, image_dir, ref_dir=None):
        """
        Args:
            dataset_path: item_info.json文件路径
            image_dir: 服装图片目录
            ref_dir: 参考图片目录（可选，POG可能不需要）
        """
        with open(dataset_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        rows = []
        for item_id, item_data in data.items():
            row = {
                'item_id': item_id,
                'title': item_data.get('title', ''),
                'genre': item_data.get('genre', ''),  # 对应movie的genres
                'poster_path': item_data.get('poster_path', ''),
                'category': item_data.get('category', ''),  # POG特有字段
            }
            rows.append(row)

        self.df = pd.DataFrame(rows)
        self.image_dir = image_dir
        self.ref_dir = ref_dir

    def __len__(self):
        return len(self.df)

    def get_outfit_by_id(self, item_id):
        """
        根据item_id获取服装信息，返回格式与__getitem__一致
        """
        # 查找对应的行
        try:
            data = self.df[self.df['item_id'] == str(item_id)]
            data = data.to_dict(orient='records')[0]
        except Exception as e:
            self.printer.print_warning(f"获取POG outfit {str(item_id)}信息时出错: {e}")
            data = None
        return data

    def __getitem__(self, idx):
        """
        从item_info.json中获取单个服装条目的数据
        """
        row = self.df.iloc[idx]
        data = {}
        item_id = data["id"] = row['item_id']
        data["title"] = row['title']
        data["overview"] = row['title']  # POG使用title作为描述
        data["genres"] = [row['genre']] if row['genre'] else []  # 转换为列表格式
        data["keywords"] = []  # POG可能没有关键词，设为空列表
        data["cast"] = {}  # POG没有演员信息
        data["director"] = None
        data["year"] = None  # POG可能没有年份信息
        data["category"] = row['category']

        # 加载服装图片 - 使用item_id构建路径
        poster_path = os.path.join(self.image_dir, f"{item_id}.jpg")
        data["poster"] = poster_path

        return data


class POGUserHistory(Dataset):
    """
    用于加载POG用户历史轨迹的数据集
    对应UserHistory，处理user_data_path中的数据
    """
    def __init__(self, user_summary_path, item_info_path, image_dir, clip_model_name="openai/clip-vit-base-patch32"):
        """
        Args:
            user_summary_path: user_info.json文件路径
            item_info_path: item_info.json文件路径
            image_dir: 服装图片目录
            clip_model_name: CLIP模型名称
        """
        with open(user_summary_path, 'r', encoding='utf-8') as f:
            summary_data_raw = json.load(f)

        with open(item_info_path, 'r', encoding='utf-8') as f:
            item_info_raw = json.load(f)

        # 存储item信息
        self.item_info = {}
        for item_id, info in item_info_raw.items():
            self.item_info[item_id] = info

        # 处理用户数据
        summary_data = {}
        for user_id, user_data in summary_data_raw.items():
            history_item_ids = user_data['history_item_ids']
            ground_truth_item_id = user_data['target_item_id']

            summary_data[user_id] = {
                **user_data,
                'history_item_ids': history_item_ids,
                'ground_truth_item_id': ground_truth_item_id
            }

        self.image_dir = image_dir
        self.data = [{"key": key, "value": value} for key, value in summary_data.items()]

    def __len__(self):
        return len(self.data)

    def get_all_users_basic(self):
        """
        获取所有用户的基本信息
        """
        all_users = {}
        for user in self.data:
            user_id = user['key']
            user_value = user['value']
            all_users[user_id] = user_value
        return all_users

    def get_item_info_by_id(self, item_id):
        """
        根据item_id获取服装信息
        """
        return self.item_info.get(str(item_id))

    def get_history_images(self, history_item_ids, image_size=(512, 512)):
        """
        获取历史服装图片
        """
        history_images = []
        for item_id in history_item_ids:
            image_path = os.path.join(self.image_dir, f"{item_id}.jpg")
            if os.path.exists(image_path):
                image = cv2.imread(image_path)
                if image is not None:
                    image = cv2.resize(image, image_size, interpolation=cv2.INTER_LANCZOS4)
                    history_images.append(image)
                else:
                    print(f"Warning: Could not load image at {image_path}")
            else:
                print(f"Warning: Image file not found at {image_path}")

        return history_images

    def __getitem__(self, idx, use_hint=False):
        """
        获取单个用户的数据，包括历史轨迹和真值
        完全兼容MovieLens UserHistory的接口
        """
        user_data = self.data[idx]
        user_id = user_data['key']
        user_value = user_data['value']
        history_item_ids = user_value['history_item_ids']
        target_item_id = user_value['target_item_id']

        # 获取目标服装信息
        target_item = self.get_item_info_by_id(target_item_id)
        if target_item is None:
            print(f"Warning: Target item not found for user {user_id} and target item id {target_item_id}")
            target_item = {}

        target_image_path = os.path.join(self.image_dir, f"{target_item_id}.jpg")

        return {
            'user_id': user_id,
            'target_item_id': target_item_id,
            'target_item': target_item,
            'target_image_path': target_image_path,
            'history_movie_ids': history_item_ids,  # 使用与MovieLens一致的字段名
        }


class POGSubsetLoader:
    """
    POG数据集子集加载器
    用于加载预处理好的POG子数据集
    """
    def __init__(self, data_dir, max=None):
        """
        Args:
            data_dir: POG数据集目录
        """
        self.data_dir = data_dir
        file_suffix = f"_{max}" if max != None else ""
        self.user_info_path = os.path.join(data_dir, f'user_info{file_suffix}.json')
        self.item_info_path = os.path.join(data_dir, f'item_info{file_suffix}.json')
        self.image_dir = os.path.join(data_dir, 'images')

    def check_data_files(self):
        """
        检查必要的数据文件是否存在
        """
        files_to_check = [
            self.user_info_path,
            self.item_info_path,
        ]

        missing_files = []
        for file_path in files_to_check:
            if not os.path.exists(file_path):
                missing_files.append(file_path)

        if not os.path.exists(self.image_dir):
            missing_files.append(self.image_dir)

        return missing_files

    def load_datasets(self):
        """
        加载POG数据集
        """
        missing_files = self.check_data_files()
        if missing_files:
            raise FileNotFoundError(f"Missing required files: {missing_files}")

        # 创建数据集实例
        outfit_info = POGOutfitInfo(
            dataset_path=self.item_info_path,
            image_dir=self.image_dir
        )

        user_history = POGUserHistory(
            user_summary_path=self.user_info_path,
            item_info_path=self.item_info_path,
            image_dir=self.image_dir
        )

        return outfit_info, user_history