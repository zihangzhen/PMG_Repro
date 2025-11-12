import os
import json
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import CLIPModel, CLIPProcessor


class MovieInfo(Dataset):
    """
    用于加载电影信息的数据集
    """
    def __init__(self, dataset_path, image_dir, ref_dir, links_path):
        with open(dataset_path, 'r') as f:
            data = json.load(f)

        rows = []
        for movie_id, movie_data in data.items():
            # movie_id = self.id_mapper.get_movie_id(tmdb_id)
            if movie_id is None:
                continue

            poster_path = os.path.join(image_dir, f"{movie_id}.jpg")
            row = {
                'movie_id': movie_id,
                'title': movie_data['title'],
                'release_date': movie_data['release_date'],
                'overview': movie_data['overview'],
                'genres': movie_data['genres'],
                'keywords': movie_data['keywords'],
                'cast': movie_data['cast'],
                'crew': None,
                'poster_path': poster_path
            }
            rows.append(row)

        self.df = pd.DataFrame(rows)
        self.image_dir = image_dir
        self.ref_dir = ref_dir

    def get_movie_by_id(self, id):
        return self.df[self.df['movie_id'] == id]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        """
        从电影信息movies_info.json中获取单个电影条目的数据，用于构建用户历史轨迹和真值
        """
        row = self.df.iloc[idx]
        data = {}
        movie_id = data["id"] = row['movie_id']
        data["title"] = row['title']
        data["overview"] = row['overview']
        data["genres"] = row['genres']
        data["keywords"] = row['keywords']
        cast = row['cast']
        data["director"] = row['crew']
        data["year"] = row['release_date']

        # 加载海报 - 使用movieId构建路径
        poster_path = os.path.join(self.image_dir, f"{movie_id}.jpg")
        # poster_image = Image.open(poster_path).convert('RGB')
        data["poster"] = poster_path

        # 加载演员参考图片 - 使用tmdbId
        item_ref_dir = f"{self.ref_dir}/{movie_id}/"
        for actor_id, actor_info in cast.items(): # 修改演员参考图的path
            # 兼容旧字段名references_tmdb，优先使用references
            ref_path = actor_info.get('references') or actor_info.get('references_tmdb')
            if not ref_path:
                actor_info['image'] = None
            else:
                actor_info['image'] = os.path.join(item_ref_dir, ref_path)

        data["cast"] = cast
        return data


class UserHistory(Dataset):
    """
    用于加载用户历史轨迹的数据集
    """
    def __init__(self, user_summary_path, movie_info_path, image_dir, links_path, clip_model_name="openai/clip-vit-base-patch32"):
        with open(user_summary_path, 'r') as f:
            summary_data_raw = json.load(f)

        with open(movie_info_path, 'r') as f:
            movie_info_raw = json.load(f)

        # Convert movie_info keys from tmdbId to movieId
        self.movie_info = {}
        for movie_id, info in movie_info_raw.items():
            self.movie_info[movie_id] = info

        # Convert summary data to use movieId
        summary_data = {}
        for user_id, user_data in summary_data_raw.items():
            history_movie_ids = user_data['history_movie_ids']
            ground_truth_movie_id = user_data['ground_truth_movie_id']

            summary_data[user_id] = {
                **user_data,
                'history_movie_ids': history_movie_ids,
                'ground_truth_movie_id': ground_truth_movie_id
            }

        self.image_dir = image_dir
        self.data = [{"key": key, "value": value} for key, value in summary_data.items()]

    def __len__(self):
        return len(self.data)

    def get_all_users_basic(self):
        all_users = {}
        for user in self.data:
            user_id = user['key']
            user_value = user['value']
            all_users[user_id] = user_value
        return all_users

    def get_item_info_by_id(self, movie_id):
        return self.movie_info.get(str(int(movie_id)))

    def get_history_images(self, history_movie_ids, image_size=(512, 512)):  # Add default image size
        history_images = []
        for movie_id in history_movie_ids:
            image_path = os.path.join(self.image_dir, f"{movie_id}.jpg")
            if os.path.exists(image_path):
                image = cv2.imread(image_path)
                if image is not None:  # Check if image was loaded successfully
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
        """
        user_data = self.data[idx]
        user_id = user_data['key']
        user_value = user_data['value']
        history_movie_ids = user_value['history_movie_ids']
        target_item_id = user_value['ground_truth_movie_id']

        # 获取目标电影信息
        target_item = self.get_item_info_by_id(target_item_id)
        if target_item is None:
            print(f"Warning: Target movie not found for user {user_id} and target movie id {target_item_id}")
            target_item = {}

        target_image_path = os.path.join(self.image_dir, f"{target_item_id}.jpg")

        return {
            'user_id': user_id,
            'target_item_id': target_item_id,
            'target_item': target_item,
            'target_image_path': target_image_path,
            'history_movie_ids': history_movie_ids,
        }

