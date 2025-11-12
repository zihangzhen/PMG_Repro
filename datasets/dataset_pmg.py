import torch
from torch.utils.data import Dataset, DataLoader
import json
from PIL import Image
import os
import sys
import numpy as np
import re
import random
import torchvision.transforms as transforms
import glob
from tqdm import tqdm
from typing import List, Dict, Any, Optional
from copy import deepcopy
import pickle
from sklearn.model_selection import train_test_split

# Add the parent directory to path to import from datasets folder
from pmg.datasets.dataset_movielens import MovieInfo, UserHistory
from pmg.datasets.dataset_pog import POGOutfitInfo, POGUserHistory, POGSubsetLoader
from pmg.datasets.dataset_constructed import UserPreferenceParser, ConstructedUserHistory
from pmg.modules.config_manager import ConfigManager
from pmg.modules.callbacks import PrintManager, PrintLevel


class PMGPersonalizedDataset(Dataset):
    """
    A dataset for personalized movie generation using the PMG approach.
    Uses the custom dataset classes from the user's datasets folder.
    Enhanced with multiple negative sampling strategies and caption support.
    Supports dynamic negative sampling per epoch without pre-expanding the dataset.
    """
    def __init__(self, scene, config:ConfigManager, num_negatives=1, use_augmentation=False,
                 augmentation_factor=2, dataset_mode='train', print_level=PrintLevel.INFO,
                 constructed_data_path=None, cacher=None):
        self.scene = scene
        self.data = []
        self.config_data = config.data
        self.user_history = None # Will be initialized in _init_movie_dataset
        self.cacher = cacher  # Store cacher for passing to UserPreferenceParser

        # Initialize printer
        self.printer = PrintManager(print_level)

        # Negative sampling strategy and count
        self.num_negatives = num_negatives  # Number of negative samples per positive sample

        # Data augmentation parameters - now used to control dynamic negative sampling
        self.use_augmentation = use_augmentation
        self.augmentation_factor = augmentation_factor  # Keep parameter for compatibility
        self.dataset_mode = dataset_mode  # 'train', 'valid', 'test'

        # Dynamic negative sampling parameters
        self.enable_dynamic_negatives = use_augmentation and dataset_mode == 'train'
        self.current_epoch = 0  # Track current epoch for random negative sampling

        # Store all movie IDs for negative sampling
        self.all_movie_ids = set()

        # Store movies grouped by genre for hard negative sampling
        self.movies_by_genre = {}

        # Initialize the appropriate dataset based on scene and constructed data path
        if scene == 'movie':
            self._init_movie_dataset(constructed_data_path)
        elif scene == 'POG':
            self._init_pog_dataset(constructed_data_path)
        else:
            raise ValueError(f"Unsupported scene type: {scene}")

        # Keep original data without pre-expansion
        self.original_data = self.data.copy()

        if self.enable_dynamic_negatives:
            self.printer.print_info(f"Dynamic negative sampling enabled: Dataset size remains {len(self.data)} (different negatives per epoch)")
        else:
            if self.dataset_mode != 'train':
                self.printer.print_info(f"{self.dataset_mode} set uses fixed negative sampling, dataset size: {len(self.data)}")
            else:
                self.printer.print_info(f"Training set uses fixed negative sampling, dataset size: {len(self.data)}")

    def set_epoch(self, epoch):
        """Set current epoch to control randomness of negative sampling"""
        self.current_epoch = epoch
        if self.enable_dynamic_negatives:
            self.printer.print_debug(f"Set epoch to {epoch}, affecting negative sample selection randomness")

    def _init_movie_dataset(self, constructed_data_path=None):
        """Initialize movie dataset using pmg_cr approach with constructed dataset support"""
        # Load dataset paths from config and resolve placeholders

        # Resolve paths with placeholders
        dataset_base_path = self.config_data.dataset_base_path
        user_summary_path = self.config_data.user_summary_path
        movie_info_path = self.config_data.movie_info_path
        image_dir = self.config_data.image_dir
        ref_dir = self.config_data.reference_dir
        cache_dir = self.config_data.cache_dir
        links_path = self.config_data.link_path

        self.printer.print_info(f"Loading movie dataset from:")
        self.printer.print_info(f"  User summary: {user_summary_path}")
        self.printer.print_info(f"  Movie info: {movie_info_path}")
        self.printer.print_info(f"  Poster directory: {image_dir}")
        self.printer.print_info(f"  Reference directory: {ref_dir}")
        self.printer.print_info(f"  Cache directory: {cache_dir}")
        self.printer.print_info(f"  Links path: {links_path}")

        # 如果提供了构造数据集路径，使用构造数据集
        if constructed_data_path and os.path.exists(constructed_data_path):
            self.printer.print_info(f"Using constructed dataset from: {constructed_data_path}")

            # 解析构造数据集为用户偏好格式
            preference_parser = UserPreferenceParser(
                constructed_data_path=constructed_data_path,
                data_type='movie',
                data_config=self.config_data,
                print_level=self.printer.level,
                cacher=self.cacher
            )
            user_preference_data = preference_parser.parse_to_user_preference()

            # 创建ConstructedUserHistory来替换self.user_history
            self.user_history = ConstructedUserHistory(
                user_preference_data=user_preference_data,
                data_type='movie',
                movie_info=preference_parser.movie_info,
                image_dir=image_dir,
                print_level=self.printer.level
            )
        else:
            # Load movie info and user history
            # movie_info = MovieInfo(movie_info_path, image_dir, ref_dir, links_path=links_path)
            self.user_history = UserHistory(user_summary_path, movie_info_path, image_dir, links_path=links_path)

        # Process each user's history
        total_users = self.user_history.__len__()
        self.printer.print_info(f"Processing {total_users} users...")

        processed_count = 0
        skipped_no_target = 0
        skipped_no_poster = 0

        # 禁用tqdm自动更新，改为手动控制，避免覆盖调试输出
        progress_bar = tqdm(total=total_users, desc="Processing users", disable=False, leave=True, position=0)

        for i in range(total_users):
            try:
                data_entry = self.user_history.__getitem__(i)

                # Important! 这里的更新剔除了信息不够的item，后面都是使用这里更新的data
                if not data_entry['target_item']: # Check if target_item exists
                    skipped_no_target += 1
                    progress_bar.update(1)
                    continue

                # Check if poster exists - add timeout protection
                poster_path = data_entry['target_image_path']
                if not poster_path or not os.path.exists(poster_path):
                    self.printer.print_warning(f"Poster not exists for {poster_path}")
                    skipped_no_poster += 1
                    progress_bar.update(1)
                    continue

                # Store movie ID for negative sampling
                self.all_movie_ids.add(data_entry["target_item_id"])

                # Create data entry
                data_entry['is_positive'] = True
                self.data.append(data_entry)
                processed_count += 1

                # 更新进度条
                progress_bar.update(1)

                # Print progress every 100 users - 暂停进度条更新以显示调试信息
                if (i + 1) % 100 == 0:
                    progress_bar.write(f"🔍 [DEBUG] Processed {i+1}/{total_users} users, valid: {processed_count}")

            except Exception as e:
                progress_bar.write(f"⚠️ [WARNING] Error processing user {i}: {e}")
                progress_bar.update(1)
                continue

        progress_bar.close()

        self.printer.print_info(f"Processing summary: {processed_count} valid, {skipped_no_target} no target, {skipped_no_poster} no poster")

        self.printer.print_success(f"Loaded {len(self.data)} positive samples from {len(self.all_movie_ids)} unique movies")

    def _init_pog_dataset(self, constructed_data_path=None):
        """Initialize POG dataset using POG approach, following MovieLens pattern"""
        from pmg.datasets.dataset_pog import POGSubsetLoader

        # 如果提供了构造数据集路径，使用构造数据集
        if constructed_data_path and os.path.exists(constructed_data_path):
            self.printer.print_info(f"Using constructed dataset from: {constructed_data_path}")

            # 解析构造数据集为用户偏好格式
            preference_parser = UserPreferenceParser(
                constructed_data_path=constructed_data_path,
                data_type='pog',
                data_config=self.config_data,
                print_level=self.printer.level,
                cacher=self.cacher
            )
            user_preference_data = preference_parser.parse_to_user_preference()

            # 创建ConstructedUserHistory来替换self.user_history
            self.user_history = ConstructedUserHistory(
                user_preference_data=user_preference_data,
                data_type='pog',
                pog_outfit_info=preference_parser.pog_outfit_info,
                image_dir=self.config_data.image_dir,
                print_level=self.printer.level
            )

            # 收集所有item_ids用于负采样
            all_item_ids = set()
            for item_id in preference_parser.pog_outfit_info.df['item_id']:
                all_item_ids.add(str(item_id))
            self.all_movie_ids = all_item_ids  # 保持与movie数据集一致的命名

        else:
            # 获取POG数据集路径
            pog_base_path = self.config_data.dataset_base_path
            image_dir = self.config_data.image_dir

            self.printer.print_info(f"Loading POG dataset from: {pog_base_path}")
            self.printer.print_info(f"  Image directory: {image_dir}")

            # 创建POG数据加载器
            pog_loader = POGSubsetLoader(pog_base_path, max=1200)

            # 检查数据文件
            missing_files = pog_loader.check_data_files()
            if missing_files:
                self.printer.print_error(f"Missing POG data files: {missing_files}")
                raise FileNotFoundError(f"Missing required POG files: {missing_files}")

            # 加载POG数据集
            outfit_info, user_history = pog_loader.load_datasets()
            self.user_history = user_history

            # 收集所有item_ids用于负采样
            all_item_ids = set()
            for item_id in outfit_info.df['item_id']:
                all_item_ids.add(str(item_id))
            self.all_movie_ids = all_item_ids  # 保持与movie数据集一致的命名

        # 处理每个用户的历史，采用与MovieLens相同的处理模式
        total_users = self.user_history.__len__()
        self.printer.print_info(f"Processing {total_users} users...")

        processed_count = 0
        skipped_no_target = 0
        skipped_no_poster = 0

        # 使用与MovieLens相同的进度条和处理逻辑
        progress_bar = tqdm(total=total_users, desc="Processing users", disable=False, leave=True, position=0)

        for i in range(total_users):
            # try:
            data_entry = self.user_history.__getitem__(i)

            # 检查target_item是否存在
            if not data_entry['target_item']:
                skipped_no_target += 1
                progress_bar.update(1)
                continue

            # 检查图片是否存在
            poster_path = data_entry['target_image_path']
            if not poster_path or not os.path.exists(poster_path):
                self.printer.print_warning(f"Poster not exists for {poster_path}")
                skipped_no_poster += 1
                progress_bar.update(1)
                continue

            # 存储item ID用于负采样
            self.all_movie_ids.add(data_entry["target_item_id"])

            # 创建数据条目
            data_entry['is_positive'] = True
            self.data.append(data_entry)
            processed_count += 1

            # 更新进度条
            progress_bar.update(1)

            # 每100个用户打印一次进度
            if (i + 1) % 100 == 0:
                progress_bar.write(f"🔍 [DEBUG] Processed {i+1}/{total_users} users, valid: {processed_count}")

            # except Exception as e:
            #     progress_bar.write(f"⚠️ [WARNING] Error processing user {i}: {e}")
            #     progress_bar.update(1)
            #     continue

        progress_bar.close()

        self.printer.print_info(f"Processing summary: {processed_count} valid, {skipped_no_target} no target, {skipped_no_poster} no poster")
        self.printer.print_success(f"Loaded {len(self.data)} positive samples from {len(self.all_movie_ids)} unique items")

    def _get_negative_samples(self, positive_movie_id, history_movie_ids, num_negatives=1):
        """Get negative samples based on the sampling strategy"""
        negative_samples = []

        # Get user's watched movies to avoid them as negatives
        watched_movies = set(history_movie_ids)
        watched_movies.add(positive_movie_id)

        # Available movies for negative sampling (excluding watched ones and positive movie)
        available_movies = self.all_movie_ids - watched_movies

        if len(available_movies) < num_negatives:
            # If not enough movies, use all available
            available_movies = list(available_movies)
            num_negatives = len(available_movies)
        else:
            available_movies = list(available_movies)

        # Random sampling
        seed = hash((positive_movie_id, self.current_epoch)) % (2**32)
        random.seed(seed)
        negative_samples = random.sample(available_movies, num_negatives)

        return negative_samples

    def get_item_info_by_ids(self, movie_ids):
        """Get movie/item information by IDs (compatible with both MovieLens and POG)"""
        movie_infos = []
        for movie_id in movie_ids:
            # Find movie info from user_history
            movie_info = self.user_history.get_item_info_by_id(movie_id)
            if movie_info:
                movie_infos.append(movie_info)
        return movie_infos

    def __len__(self):
        # Return size of positive samples only
        return len(self.data)

    def __getitem__(self, idx):
        # Get positive sample
        positive_sample = self.data[idx]

        # For dynamic negative sampling, generate negatives on-the-fly
        if self.enable_dynamic_negatives:
            user_id = positive_sample['user_id']
            target_item_id = positive_sample['target_item_id']
            history_movie_ids = positive_sample['history_movie_ids']
            negative_movie_ids = self._get_negative_samples(target_item_id, history_movie_ids, self.num_negatives)

            # Create negative samples
            negative_samples = []
            for negative_target_id in negative_movie_ids:
                # Find movie/item info for negative sample
                negative_target_item = self.user_history.get_item_info_by_id(negative_target_id)
                poster_path = os.path.join(self.config_data.image_dir, f"{negative_target_id}.jpg")

                if negative_target_item:
                    negative_sample = {
                        'user_id': user_id,
                        'target_item_id': negative_target_id,
                        'target_item': negative_target_item,
                        'target_image_path': poster_path,
                        'history_movie_ids': history_movie_ids,
                        'is_positive': False
                    }
                    negative_samples.append(negative_sample)

            # Return both positive and negative samples
            return {
                'positive': positive_sample,
                'negatives': negative_samples
            }
        else:
            # For fixed negative sampling, return only positive sample
            return positive_sample


def pmg_collate_fn(batch):
    """Custom collate function to handle mixed batch structures"""
    # Since PMG is designed to work with batch_size=1, we should always get a single item
    if len(batch) != 1:
        raise ValueError(f"PMG trainer expects batch_size=1, got {len(batch)} items")

    # Return the single item
    return batch[0]


def create_data_loader(dataset, batch_size=1, shuffle=True, num_workers=0, collate_fn=None):
    """Create data loader with proper settings optimized for memory"""
    # Use custom collate function if none provided
    if collate_fn is None:
        collate_fn = pmg_collate_fn

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,  # 0 workers to avoid multiprocessing issues
        collate_fn=collate_fn,
        pin_memory=False,  # Disable pin_memory to save GPU memory
        persistent_workers=False,  # Disable persistent workers to save memory
        drop_last=False,  # Don't drop last batch
        timeout=0  # Disable timeout
    )


def create_dataloaders(config_manager:ConfigManager, print_level=PrintLevel.INFO, constructed_data_path=None, cacher=None):
    """
    Create dataloaders based on PMGPersonalizedDataset with configurable train/val/test splits

    训练集：启用动态负采样进行对比学习，每个epoch负样本都不同
    验证集/测试集：只使用正样本生成图片，不进行对比学习

    二分类模式：当val_ratio=0时，创建train/test分割（没有验证集）
    三分类模式：当val_ratio>0时，创建train/val/test分割
    构造数据集模式：当提供constructed_data_path时，不进行数据集划分，直接作为完整测试集

    Args:
        config_manager: Complete configuration manager
        print_level: Print level for logging
        constructed_data_path: Path to constructed dataset (if provided, no data splitting)

    Returns:
        Tuple of (train_dataloader, val_dataloader, test_dataloader)
        二分类模式: (train_dataloader, None, test_dataloader)
        三分类模式: (train_dataloader, val_dataloader, test_dataloader)
        构造数据集模式: (None, None, test_dataloader)
    """
    training_config = config_manager.training
    data_config = config_manager.data

    # Initialize printer
    printer = PrintManager(print_level)

    # 如果提供了构造数据集路径，则不进行数据集划分，直接作为测试集
    if constructed_data_path:
        printer.print_info(f"使用构造数据集模式: {constructed_data_path}")

        # 创建构造数据集作为测试集
        test_dataset = PMGPersonalizedDataset(
            scene=data_config.scene,
            config=config_manager,
            num_negatives=data_config.num_negatives,
            use_augmentation=False,  # 构造数据集不使用动态负采样
            augmentation_factor=data_config.augmentation_factor,
            dataset_mode='test',
            print_level=print_level,
            constructed_data_path=constructed_data_path,
            cacher=cacher
        )

        # 检查数据集是否为空
        if len(test_dataset) == 0:
            printer.print_error("构造数据集为空，无法进行测试！请检查数据路径和数据处理逻辑。")
            raise ValueError("构造数据集大小为0，无法创建数据加载器")

        # 创建测试数据加载器
        test_dataloader = create_data_loader(
            test_dataset,
            batch_size=training_config.test_batch_size,
            shuffle=False,  # 测试集不需要shuffle
            num_workers=data_config.num_workers,
            collate_fn=pmg_collate_fn
        )

        printer.print_success(f"构造数据集加载器创建完成:")
        printer.print_info(f"  训练集: None (构造数据集模式)")
        printer.print_info(f"  验证集: None (构造数据集模式)")
        printer.print_info(f"  测试集: {len(test_dataloader)} batches (构造数据集，共{len(test_dataset)}个样本)")

        return None, None, test_dataloader

    # 验证划分比例
    total_ratio = data_config.train_ratio + data_config.val_ratio + data_config.test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"数据集划分比例之和必须为1.0，当前为: {total_ratio}")

    # 创建基础数据集用于划分索引
    base_dataset = PMGPersonalizedDataset(
        scene=data_config.scene,
        config=config_manager,
        num_negatives=data_config.num_negatives,
        use_augmentation=False,  # 基础数据集不使用增强
        augmentation_factor=data_config.augmentation_factor,
        dataset_mode='train',
        print_level=print_level,
        constructed_data_path=None,  # 正常模式不使用构造数据集
        cacher=cacher
    )

    # 获取数据集大小
    dataset_size = len(base_dataset)
    printer.print_info(f"完整数据集大小: {dataset_size}")

    # 检查数据集是否为空
    if dataset_size == 0:
        printer.print_error("数据集为空，无法进行训练！请检查数据路径和数据处理逻辑。")
        raise ValueError("数据集大小为0，无法创建数据加载器")

    # 计算各个子集的大小
    train_size = int(dataset_size * data_config.train_ratio)
    val_size = int(dataset_size * data_config.val_ratio)
    test_size = dataset_size - train_size - val_size

    # 判断是二分类还是三分类模式
    is_binary_split = data_config.val_ratio == 0
    if is_binary_split:
        printer.print_info(f"二分类模式 - 数据集划分: 训练集={train_size}, 测试集={test_size}")
    else:
        printer.print_info(f"三分类模式 - 数据集划分: 训练集={train_size}, 验证集={val_size}, 测试集={test_size}")

    # 使用train_test_split进行数据划分
    indices = list(range(dataset_size))

    if is_binary_split:
        # 二分类模式：train/test分割（没有验证集）
        train_indices, test_indices = train_test_split(
            indices,
            test_size=test_size,
            random_state=data_config.random_seed,
            shuffle=True
        )
        val_indices = []
        printer.print_debug(f"二分类分割完成: train={len(train_indices)}, test={len(test_indices)}")
    else:
        # 三分类模式：train/val/test分割
        train_indices, temp_indices = train_test_split(
            indices,
            test_size=(val_size + test_size),
            random_state=data_config.random_seed,
            shuffle=True
        )

        val_indices, test_indices = train_test_split(
            temp_indices,
            test_size=test_size,
            random_state=data_config.random_seed,
            shuffle=True
        )
        printer.print_debug(f"三分类分割完成: train={len(train_indices)}, val={len(val_indices)}, test={len(test_indices)}")

    # 创建训练数据集 - 启用动态负采样进行对比学习
    train_dataset_full = PMGPersonalizedDataset(
        scene=data_config.scene,
        config=config_manager,
        num_negatives=data_config.num_negatives,
        use_augmentation=True,  # 训练集启用动态负采样
        augmentation_factor=data_config.augmentation_factor,
        dataset_mode='train',
        print_level=print_level,
        constructed_data_path=None,  # 正常模式不使用构造数据集
        cacher=cacher
    )
    train_dataset = torch.utils.data.Subset(train_dataset_full, train_indices)

    # 根据分割模式创建验证集和测试集
    if is_binary_split:
        # 二分类模式：没有验证集，只有测试集
        val_dataset = None

        # 创建测试数据集 - 只使用正样本
        test_dataset_full = PMGPersonalizedDataset(
            scene=data_config.scene,
            config=config_manager,
            num_negatives=data_config.num_negatives,
            use_augmentation=False,  # 测试集不使用动态负采样
            augmentation_factor=data_config.augmentation_factor,
            dataset_mode='test',
            print_level=print_level,
            constructed_data_path=None,  # 正常模式不使用构造数据集
            cacher=cacher
        )
        test_dataset = torch.utils.data.Subset(test_dataset_full, test_indices)
    else:
        # 三分类模式：分别创建验证集和测试集
        val_dataset_full = PMGPersonalizedDataset(
            scene=data_config.scene,
            config=config_manager,
            num_negatives=data_config.num_negatives,
            use_augmentation=False,  # 验证集不使用动态负采样
            augmentation_factor=data_config.augmentation_factor,
            dataset_mode='valid',
            print_level=print_level,
            constructed_data_path=None,  # 正常模式不使用构造数据集
            cacher=cacher
        )
        val_dataset = torch.utils.data.Subset(val_dataset_full, val_indices)

        # 创建测试数据集 - 只使用正样本
        test_dataset_full = PMGPersonalizedDataset(
            scene=data_config.scene,
            config=config_manager,
            num_negatives=data_config.num_negatives,
            use_augmentation=False,  # 测试集不使用动态负采样
            augmentation_factor=data_config.augmentation_factor,
            dataset_mode='test',
            print_level=print_level,
            constructed_data_path=None,  # 正常模式不使用构造数据集
            cacher=cacher
        )
        test_dataset = torch.utils.data.Subset(test_dataset_full, test_indices)

    # 创建数据加载器
    train_dataloader = create_data_loader(
        train_dataset,
        batch_size=training_config.train_batch_size,
        shuffle=data_config.shuffle,
        num_workers=data_config.num_workers,
        collate_fn=pmg_collate_fn
    )

    # 根据分割模式创建验证集和测试集加载器
    val_dataloader = None
    if val_dataset is not None:
        val_dataloader = create_data_loader(
            val_dataset,
            batch_size=training_config.vaild_batch_size,
            shuffle=False,  # 验证集不需要shuffle
            num_workers=data_config.num_workers,
            collate_fn=pmg_collate_fn
        )

    test_dataloader = None
    if test_dataset is not None:
        test_dataloader = create_data_loader(
            test_dataset,
            batch_size=training_config.test_batch_size,
            shuffle=False,  # 测试集不需要shuffle
            num_workers=data_config.num_workers,
            collate_fn=pmg_collate_fn
        )

    printer.print_success(f"数据加载器创建完成:")
    printer.print_info(f"  训练集: {len(train_dataloader)} batches (启用动态负采样对比学习)")

    if is_binary_split:
        printer.print_info(f"  验证集: None (二分类模式)")
        if test_dataloader:
            printer.print_info(f"  测试集: {len(test_dataloader)} batches (仅正样本生成)")
    else:
        if val_dataloader:
            printer.print_info(f"  验证集: {len(val_dataloader)} batches (仅正样本生成)")
        if test_dataloader:
            printer.print_info(f"  测试集: {len(test_dataloader)} batches (仅正样本生成)")

    return train_dataloader, val_dataloader, test_dataloader


def set_train_dataset_epoch(train_dataloader, epoch):
    """
    设置训练数据集的epoch，用于控制动态负采样的随机性

    Args:
        train_dataloader: 训练数据加载器
        epoch: 当前epoch数
    """
    if hasattr(train_dataloader.dataset, 'dataset'):
        # 如果是Subset，获取底层数据集
        underlying_dataset = train_dataloader.dataset.dataset
        if hasattr(underlying_dataset, 'set_epoch'):
            underlying_dataset.set_epoch(epoch)
            print(f"已设置训练数据集epoch为 {epoch}，负采样将使用新的随机种子")
    elif hasattr(train_dataloader.dataset, 'set_epoch'):
        # 直接设置数据集epoch
        train_dataloader.dataset.set_epoch(epoch)
        print(f"已设置训练数据集epoch为 {epoch}，负采样将使用新的随机种子")