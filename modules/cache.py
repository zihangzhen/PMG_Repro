import os
import json
import pickle
import hashlib
from tkinter import NO
import torch
import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Union
from pathlib import Path
from datetime import datetime
from datetime import timedelta

class GenericCache:
    """
    通用缓存系统
    支持任意类型数据的缓存、加载和路径管理
    支持内存优先模式和磁盘优先模式
    """

    def __init__(self, cache_dir: str, cache_version: str = "v1.0", use_memory_first: bool = True):
        """
        初始化缓存系统

        Args:
            cache_dir: 缓存目录路径
            cache_version: 缓存版本，用于兼容性管理
            use_memory_first: 是否优先使用内存缓存。True时先从内存读写，硬盘只用于持久化；False时只从硬盘读写
        """
        self.cache_dir = Path(cache_dir)
        self.cache_version = cache_version
        self.use_memory_first = use_memory_first

        # 创建缓存根目录
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # 使用printer控制打印输出
        from .callbacks import PrintManager, PrintLevel
        self.printer = PrintManager(PrintLevel.INFO)

        # 内存缓存系统
        self._memory_cache = {}
        self._memory_access_order = []  # 用于LRU管理
        self._max_memory_items = 1000  # 内存缓存最大条目数

    def _get_cache_path(self, cache_type: str, cache_key: str, file_extension: str = ".json") -> Path:
        """
        获取缓存文件路径

        Args:
            cache_type: 缓存类型（如 'keywords', 'embeddings', 'metadata'）
            cache_key: 缓存键（如 user_id）
            file_extension: 文件扩展名

        Returns:
            Path: 缓存文件路径
        """
        cache_type_dir = self.cache_dir / cache_type
        cache_type_dir.mkdir(parents=True, exist_ok=True)
        return cache_type_dir / f"{cache_key}{file_extension}"

    def _generate_hash(self, data: Any) -> str:
        """
        生成数据的哈希值，用于检测数据变化

        Args:
            data: 要生成哈希的数据

        Returns:
            str: 哈希值
        """
        if isinstance(data, (dict, list)):
            data_str = json.dumps(data, sort_keys=True, ensure_ascii=False)
        else:
            data_str = str(data)

        return hashlib.md5(data_str.encode('utf-8')).hexdigest()

    def save_data(self,
                  cache_type: str,
                  cache_key: str,
                  data: Any,
                  metadata: Optional[Dict] = None,
                  file_extension: str = None) -> bool:
        """
        保存数据到缓存

        Args:
            cache_type: 缓存类型（如 'keywords', 'embeddings'）
            cache_key: 缓存键（如 user_id）
            data: 要缓存的数据
            metadata: 可选的元数据
            file_extension: 文件扩展名，如果不指定则根据数据类型自动判断

        Returns:
            bool: 是否保存成功
        """
        try:
            # 准备保存的数据
            save_data = {
                'data': data,
                'timestamp': datetime.now().isoformat(),
                'cache_version': self.cache_version
            }

            if metadata:
                save_data.update(metadata)

            memory_key = f"{cache_type}_{cache_key}"

            if self.use_memory_first:
                # 内存优先模式：先保存到内存，然后异步保存到磁盘
                self._update_memory_cache(memory_key, save_data)

                # 同时保存到磁盘作为持久化
                self._save_to_disk(cache_type, cache_key, save_data, file_extension)

                self.printer.print_debug(f"Data cached to memory (with disk backup): {cache_type}/{cache_key}")
            else:
                # 磁盘优先模式：只保存到磁盘
                success = self._save_to_disk(cache_type, cache_key, save_data, file_extension)
                if not success:
                    return False

                self.printer.print_debug(f"Data cached to disk: {cache_type}/{cache_key}")

            return True

        except Exception as e:
            self.printer.print_error(f"Failed to save cache {cache_type}/{cache_key}: {e}")
            return False

    def _save_to_disk(self, cache_type: str, cache_key: str, save_data: Dict, file_extension: str = None) -> bool:
        """
        保存数据到磁盘

        Args:
            cache_type: 缓存类型
            cache_key: 缓存键
            save_data: 要保存的数据
            file_extension: 文件扩展名

        Returns:
            bool: 是否保存成功
        """
        try:
            data = save_data['data']

            # 自动判断文件扩展名
            if file_extension is None:
                if isinstance(data, np.ndarray) or (isinstance(data, dict) and
                    any(isinstance(v, np.ndarray) for v in data.values())):
                    file_extension = ".npz"
                elif isinstance(data, (dict, list)):
                    file_extension = ".json"
                else:
                    file_extension = ".pkl"

            cache_path = self._get_cache_path(cache_type, cache_key, file_extension)

            # 根据文件类型保存
            if file_extension == ".npz":
                if isinstance(data, dict):
                    # 如果是字典，展开保存
                    np.savez_compressed(cache_path, **data, **{k: v for k, v in save_data.items() if k != 'data'})
                else:
                    # 如果是单个数组
                    np.savez_compressed(cache_path, data=data, **{k: v for k, v in save_data.items() if k != 'data'})
            elif file_extension == ".json":
                with open(cache_path, 'w', encoding='utf-8') as f:
                    json.dump(save_data, f, ensure_ascii=False, indent=2, default=str)
            else:
                with open(cache_path, 'wb') as f:
                    pickle.dump(save_data, f)

            return True

        except Exception as e:
            self.printer.print_error(f"Failed to save to disk {cache_type}/{cache_key}: {e}")
            return False

    def load_data(self,
                  cache_type: str,
                  cache_key: str,
                  file_extension: str = None) -> Optional[Dict[str, Any]]:
        """
        从缓存加载数据

        Args:
            cache_type: 缓存类型
            cache_key: 缓存键
            file_extension: 文件扩展名，如果不指定则尝试常见扩展名

        Returns:
            Optional[Dict[str, Any]]: 加载的数据，包含 'data', 'timestamp', 'cache_version' 等字段
        """
        memory_key = f"{cache_type}_{cache_key}"

        if self.use_memory_first:
            # 内存优先模式：先检查内存缓存
            if memory_key in self._memory_cache:
                self._update_access_order(memory_key)  # 更新访问顺序
                self.printer.print_debug(f"Memory cache hit: {cache_type}/{cache_key}")
                return self._memory_cache[memory_key]

            # 内存中没有，尝试从磁盘加载并缓存到内存
            disk_data = self._load_from_disk(cache_type, cache_key, file_extension)
            if disk_data:
                self._update_memory_cache(memory_key, disk_data)
                self.printer.print_debug(f"Disk cache hit, loaded to memory: {cache_type}/{cache_key}")
                return disk_data
        else:
            # 磁盘优先模式：直接从磁盘读取
            disk_data = self._load_from_disk(cache_type, cache_key, file_extension)
            if disk_data:
                self.printer.print_debug(f"Disk cache hit: {cache_type}/{cache_key}")
                return disk_data

        self.printer.print_debug(f"Cache miss: {cache_type}/{cache_key}")
        return None

    def _load_from_disk(self, cache_type: str, cache_key: str, file_extension: str = None) -> Optional[Dict[str, Any]]:
        """
        从磁盘加载数据

        Args:
            cache_type: 缓存类型
            cache_key: 缓存键
            file_extension: 文件扩展名

        Returns:
            Optional[Dict[str, Any]]: 加载的数据
        """
        # 如果没有指定扩展名，尝试常见的扩展名
        if file_extension is None:
            extensions = [".json", ".npz", ".pkl"]
        else:
            extensions = [file_extension]

        for ext in extensions:
            cache_path = self._get_cache_path(cache_type, cache_key, ext)
            if cache_path.exists():
                try:
                    if ext == ".npz":
                        with np.load(cache_path, allow_pickle=True) as npz_data:
                            # 重构npz数据
                            loaded_data = {}
                            for key in npz_data.files:
                                loaded_data[key] = npz_data[key].item() if npz_data[key].ndim == 0 else npz_data[key]

                            # 如果有单独的data字段，使用它；否则将所有非元数据字段作为data
                            if 'data' in loaded_data:
                                data = loaded_data['data']
                            else:
                                # 分离数据和元数据
                                metadata_keys = {'timestamp', 'cache_version'}
                                data = {k: v for k, v in loaded_data.items() if k not in metadata_keys}

                            result = {
                                'data': data,
                                'timestamp': loaded_data.get('timestamp'),
                                'cache_version': loaded_data.get('cache_version')
                            }

                    elif ext == ".json":
                        with open(cache_path, 'r', encoding='utf-8') as f:
                            result = json.load(f)
                    else:
                        with open(cache_path, 'rb') as f:
                            result = pickle.load(f)

                    return result

                except Exception as e:
                    self.printer.print_error(f"Failed to load cache {cache_type}/{cache_key} from {cache_path}: {e}")
                    continue

        return None

    def exists(self, cache_type: str, cache_key: str) -> bool:
        """
        检查缓存是否存在

        Args:
            cache_type: 缓存类型
            cache_key: 缓存键

        Returns:
            bool: 缓存是否存在
        """
        # 检查内存缓存
        memory_key = f"{cache_type}_{cache_key}"
        if memory_key in self._memory_cache:
            return True

        # 检查磁盘缓存
        for ext in [".json", ".npz", ".pkl"]:
            cache_path = self._get_cache_path(cache_type, cache_key, ext)
            if cache_path.exists():
                return True

        return False

    def delete(self, cache_type: str, cache_key: str) -> bool:
        """
        删除缓存

        Args:
            cache_type: 缓存类型
            cache_key: 缓存键

        Returns:
            bool: 是否删除成功
        """
        success = True

        # 删除内存缓存
        memory_key = f"{cache_type}_{cache_key}"
        self._memory_cache.pop(memory_key, None)

        # 删除磁盘缓存
        for ext in [".json", ".npz", ".pkl"]:
            cache_path = self._get_cache_path(cache_type, cache_key, ext)
            if cache_path.exists():
                try:
                    cache_path.unlink()
                except OSError as e:
                    self.printer.print_error(f"Error removing cache file {cache_path}: {e}")
                    success = False

        if success:
            self.printer.print_info(f"Cache deleted: {cache_type}/{cache_key}")

        return success

    def _update_memory_cache(self, key: str, data: Any):
        """
        更新内存缓存，并实现LRU管理
        """
        if not self.use_memory_first:
            return  # 磁盘优先模式下不使用内存缓存

        # 如果已存在，先移除旧的访问记录
        if key in self._memory_cache:
            self._memory_access_order.remove(key)
        elif len(self._memory_cache) >= self._max_memory_items:
            # 移除最旧的条目（LRU）
            oldest_key = self._memory_access_order.pop(0)
            self._memory_cache.pop(oldest_key, None)

        # 添加新数据
        self._memory_cache[key] = data
        self._memory_access_order.append(key)

    def _update_access_order(self, key: str):
        """
        更新访问顺序（LRU）
        """
        if key in self._memory_access_order:
            self._memory_access_order.remove(key)
            self._memory_access_order.append(key)

    def get_cache_stats(self) -> Dict[str, Any]:
        """
        获取缓存统计信息
        """
        total_size = sum(f.stat().st_size for f in self.cache_dir.rglob('*') if f.is_file()) / (1024 * 1024)  # MB

        # 统计各类型缓存数量
        type_counts = {}
        for cache_type_dir in self.cache_dir.iterdir():
            if cache_type_dir.is_dir():
                count = len(list(cache_type_dir.glob('*')))
                type_counts[cache_type_dir.name] = count

        return {
            "total_cache_size_mb": round(total_size, 2),
            "memory_cache_items": len(self._memory_cache),
            "cache_types": type_counts
        }

    def cleanup_old_cache(self, cache_type: str = None, days_old: int = 30):
        """
        清理超过指定天数的旧缓存

        Args:
            cache_type: 要清理的缓存类型，如果为None则清理所有类型
            days_old: 超过多少天的缓存被认为是旧的
        """
        cutoff = datetime.now() - timedelta(days=days_old)

        if cache_type:
            cache_dirs = [self.cache_dir / cache_type]
        else:
            cache_dirs = [d for d in self.cache_dir.iterdir() if d.is_dir()]

        for cache_dir in cache_dirs:
            if not cache_dir.exists():
                continue

            for cache_file in cache_dir.glob('*'):
                try:
                    # 检查文件修改时间
                    file_time = datetime.fromtimestamp(cache_file.stat().st_mtime)
                    if file_time < cutoff:
                        cache_file.unlink()
                        self.printer.print_info(f"Cleaned up old cache file: {cache_file}")
                except Exception as e:
                    self.printer.print_warning(f"Failed to process cache file {cache_file}: {e}")


class PMGCacher(GenericCache):
    """
    PMG专用缓存系统，统一处理关键词和embedding的保存、读取和更新
    """

    def __init__(self, cache_dir: str = "cache", printer=None, use_memory_first: bool = True):
        """
        初始化PMGCacher

        Args:
            cache_dir: 缓存目录
            printer: 打印器对象
            use_memory_first: 是否优先使用内存缓存，默认为True
        """
        super().__init__(cache_dir, printer, use_memory_first=use_memory_first)
        self.scene = None  # 场景类型，由外部设置

    def set_scene(self, scene: str):
        """设置场景类型（如 'movie', 'POG'）"""
        self.scene = scene

    # ==================== 关键词缓存方法 ====================

    def save_keywords(self,user_id, style_kw: List[str], item_kw: List[str], caption: str) -> bool:
        """
        保存关键词到缓存

        Args:
            user_id: 用户ID
            style_kw: 风格关键词列表
            item_kw: 项目关键词列表
            caption: 描述文本

        Returns:
            bool: 是否保存成功
        """
        if not user_id:
            return False

        cache_type = f"keywords/{self.scene}" if self.scene else "keywords"
        cache_key = str(int(user_id)) if isinstance(user_id, int) else user_id

        cache_data = {
            'style_kw': style_kw if style_kw else [],
            'item_kw': item_kw if item_kw else [],
            'caption': caption if caption else ""
        }

        return self.save_data(cache_type, cache_key, cache_data)

    def load_keywords(self,user_id) -> Optional[Tuple[List[str], List[str], str]]:
        """
        从缓存加载关键词

        Args:
            user_id: 用户ID

        Returns:
            Optional[Tuple[style_kw, item_kw, caption]]: 缓存的关键词，如果没有则返回None
        """
        if not user_id:
            return None

        cache_type = f"keywords/{self.scene}" if self.scene else "keywords"
        cache_key = str(int(user_id)) if isinstance(user_id, int) else user_id

        cached_data = self.load_data(cache_type, cache_key)
        if cached_data and 'data' in cached_data:
            data = cached_data['data']
            style_kw = data.get('style_kw', None)
            item_kw = data.get('item_kw', None)
            caption = data.get('caption', None)
            return style_kw, item_kw, caption

        return None

    def keywords_exists(self,user_id, keyword=None) -> bool:
        """
        检查用户关键词缓存是否存在

        Args:
            user_id: 用户ID
            keyword: 更具体的key是否存在（如style_kw）。如果指定，则检查该字段是否存在且有值

        Returns:
            bool: 缓存是否存在（如果指定keyword，则检查该字段是否有值）
        """
        if not user_id:
            return False

        cache_type = f"keywords/{self.scene}" if self.scene else "keywords"
        cache_key = str(int(user_id)) if isinstance(user_id, int) else user_id

        # 如果没有指定具体的keyword，只检查文件是否存在
        if keyword is None:
            return self.exists(cache_type, cache_key)

        # 如果指定了keyword，需要加载文件内容并检查该字段是否存在且有值
        cached_data = self.load_data(cache_type, cache_key)
        if cached_data and 'data' in cached_data:
            data = cached_data['data']
            field_value = data.get(keyword, None)
            # 检查字段是否存在且有值（不为None、空字符串或空列表）
            if field_value is not None:
                if isinstance(field_value, (list, str)):
                    return len(field_value) > 0
                else:
                    return True

        return False

    # ==================== Embedding缓存方法 ====================

    def save_embeddings(self,user_id, embeddings: Dict[str, Any]) -> bool:
        """
        保存embeddings到缓存

        Args:
            user_id: 用户ID
            embeddings: embedding数据字典

        Returns:
            bool: 是否保存成功
        """
        if not user_id or not embeddings:
            return False

        cache_type = f"embeddings/{self.scene}" if self.scene else "embeddings"
        cache_key = str(int(user_id)) if isinstance(user_id, int) else user_id
        cache_data = embeddings

        return self.save_data(cache_type, cache_key, cache_data)

    def load_embeddings(self,user_id) -> Optional[Dict[str, Any]]:
        """
        从缓存加载embeddings

        Args:
            user_id: 用户ID

        Returns:
            Optional[Dict[str, Any]]: 缓存的embeddings，如果没有则返回None
        """
        if not user_id:
            return None

        cache_type = f"embeddings/{self.scene}" if self.scene else "embeddings"
        cache_key = str(int(user_id)) if isinstance(user_id, int) else user_id

        cached_data = self.load_data(cache_type, cache_key)
        if cached_data and 'data' in cached_data:
            data = cached_data['data']
            hard_emb = data.get('hard_emb', None)
            target_emb = data.get('target_emb', None)
            caption_emb = data.get('caption_emb', None)

            return hard_emb, target_emb, caption_emb

        return None

    def embeddings_exists(self,user_id) -> bool:
        """
        检查用户embeddings缓存是否存在

        Args:
            user_id: 用户ID

        Returns:
            bool: 缓存是否存在
        """
        if not user_id:
            return False

        cache_type = f"embeddings/{self.scene}" if self.scene else "embeddings"
        cache_key = str(int(user_id)) if isinstance(user_id, int) else user_id
        return self.exists(cache_type, cache_key)

    # ==================== 组合缓存方法 ====================

    def save_keywords_and_embeddings(self,user_id, style_kw: List[str], item_kw: List[str],
                                   caption: str, embeddings: Dict[str, Any]) -> bool:
        """
        同时保存关键词和embeddings

        Args:
            user_id: 用户ID
            style_kw: 风格关键词列表
            item_kw: 项目关键词列表
            caption: 描述文本
            embeddings: embedding数据字典

        Returns:
            bool: 是否保存成功
        """
        keywords_success = self.save_keywords(user_id, style_kw, item_kw, caption)
        embeddings_success = self.save_embeddings(user_id, embeddings)
        return keywords_success and embeddings_success

    def load_keywords_and_embeddings(self,user_id) -> Tuple[Optional[Tuple[List[str], List[str], str]], Optional[Dict[str, Any]]]:
        """
        同时加载关键词和embeddings

        Args:
            user_id: 用户ID

        Returns:
            Tuple[keywords_data, embeddings_data]: 关键词和embeddings数据
        """
        keywords_data = self.load_keywords(user_id)
        embeddings_data = self.load_embeddings(user_id)
        return keywords_data, embeddings_data

    # ==================== 更新方法（预留） ====================

    def update_keywords(self,user_id, style_kw: List[str] = None, item_kw: List[str] = None,
                       caption: str = None, force_update: bool = False) -> bool:
        """
        更新关键词缓存，支持增量更新和强制更新

        Args:
            user_id: 用户ID
            style_kw: 风格关键词列表，None表示不更新该字段
            item_kw: 项目关键词列表，None表示不更新该字段
            caption: 描述文本，None表示不更新该字段
            force_update: 是否强制更新。True时直接替换有值的字段；False时先检查当前是否有值再决定更新

        Returns:
            bool: 是否更新成功
        """
        if not user_id:
            return False

        # 如果所有字段都为None，无需更新
        if style_kw is None and item_kw is None and caption is None:
            return True

        cache_type = f"keywords/{self.scene}" if self.scene else "keywords"
        cache_key = str(int(user_id)) if isinstance(user_id, int) else user_id

        if force_update:
            # 强制更新模式：直接替换有值的字段
            current_data = self.load_data(cache_type, cache_key)
            if current_data and 'data' in current_data:
                data = current_data['data'].copy()
            else:
                data = {'style_kw': [], 'item_kw': [], 'caption': ''}

            # 只更新非None的字段
            if style_kw is not None:
                data['style_kw'] = style_kw
            if item_kw is not None:
                data['item_kw'] = item_kw
            if caption is not None:
                data['caption'] = caption

            return self.save_data(cache_type, cache_key, data)
        else:
            # 智能更新模式：先检查当前是否有值再决定更新
            current_data = self.load_data(cache_type, cache_key)
            if current_data and 'data' in current_data:
                data = current_data['data'].copy()
            else:
                data = {'style_kw': [], 'item_kw': [], 'caption': ''}

            updated = False

            # 检查并更新style_kw
            if style_kw is not None:
                current_style_kw = data.get('style_kw', [])
                if not current_style_kw or len(current_style_kw) == 0:
                    data['style_kw'] = style_kw
                    updated = True

            # 检查并更新item_kw
            if item_kw is not None:
                current_item_kw = data.get('item_kw', [])
                if not current_item_kw or len(current_item_kw) == 0:
                    data['item_kw'] = item_kw
                    updated = True

            # 检查并更新caption
            if caption is not None:
                current_caption = data.get('caption', '')
                if not current_caption or len(current_caption.strip()) == 0:
                    data['caption'] = caption
                    updated = True

            # 只有在有更新时才保存
            if updated:
                return self.save_data(cache_type, cache_key, data)
            else:
                return True  # 没有更新但也算成功

    def update_embeddings(self,user_id, hard_emb: Any = None, target_emb: Any = None,
                         caption_emb: Any = None, force_update: bool = False) -> bool:
        """
        更新embeddings缓存，支持增量更新和强制更新

        Args:
            user_id: 用户ID
            hard_emb: 硬embedding，None表示不更新该字段
            target_emb: 目标embedding，None表示不更新该字段
            caption_emb: 描述embedding，None表示不更新该字段
            force_update: 是否强制更新。True时直接替换有值的字段；False时先检查当前是否有值再决定更新

        Returns:
            bool: 是否更新成功
        """
        if not user_id:
            return False

        # 如果所有字段都为None，无需更新
        if hard_emb is None and target_emb is None and caption_emb is None:
            return True

        cache_type = f"embeddings/{self.scene}" if self.scene else "embeddings"
        cache_key = str(int(user_id)) if isinstance(user_id, int) else user_id

        if force_update:
            # 强制更新模式：直接替换有值的字段
            current_data = self.load_data(cache_type, cache_key)
            if current_data and 'data' in current_data:
                data = current_data['data'].copy()
            else:
                data = {'hard_emb': None, 'target_emb': None, 'caption_emb': None}

            # 只更新非None的字段
            if hard_emb is not None:
                data['hard_emb'] = hard_emb
            if target_emb is not None:
                data['target_emb'] = target_emb
            if caption_emb is not None:
                data['caption_emb'] = caption_emb

            return self.save_data(cache_type, cache_key, data)
        else:
            # 智能更新模式：先检查当前是否有值再决定更新
            current_data = self.load_data(cache_type, cache_key)
            if current_data and 'data' in current_data:
                data = current_data['data'].copy()
            else:
                data = {'hard_emb': None, 'target_emb': None, 'caption_emb': None}

            updated = False

            # 检查并更新hard_emb
            if hard_emb is not None:
                current_hard_emb = data.get('hard_emb', None)
                if current_hard_emb is None:
                    data['hard_emb'] = hard_emb
                    updated = True

            # 检查并更新target_emb
            if target_emb is not None:
                current_target_emb = data.get('target_emb', None)
                if current_target_emb is None:
                    data['target_emb'] = target_emb
                    updated = True

            # 检查并更新caption_emb
            if caption_emb is not None:
                current_caption_emb = data.get('caption_emb', None)
                if current_caption_emb is None:
                    data['caption_emb'] = caption_emb
                    updated = True

            # 只有在有更新时才保存
            if updated:
                return self.save_data(cache_type, cache_key, data)
            else:
                return True  # 没有更新但也算成功

    # ==================== 清理方法 ====================

    def clear_user_cache(self,user_id) -> bool:
        """
        清理指定用户的所有缓存

        Args:
            user_id: 用户ID

        Returns:
            bool: 是否清理成功
        """
        if not user_id:
            return False

        cache_key = str(int(user_id)) if isinstance(user_id, int) else user_id
        success = True

        # 清理关键词缓存
        keywords_type = f"keywords/{self.scene}" if self.scene else "keywords"
        if self.exists(keywords_type, cache_key):
            success &= self.delete(keywords_type, cache_key)

        # 清理embeddings缓存
        embeddings_type = f"embeddings/{self.scene}" if self.scene else "embeddings"
        if self.exists(embeddings_type, cache_key):
            success &= self.delete(embeddings_type, cache_key)

        return success


class NoOpCacher:
    """
    内存缓存器，用于在构造数据集模式下仅使用内存缓存style keywords和caption
    实现与PMGCacher相同的接口，但只在内存中存储数据，不写入磁盘
    """

    def __init__(self, cache_dir: str = None, printer=None, use_memory_first: bool = True):
        """
        初始化NoOpCacher

        Args:
            cache_dir: 缓存目录（忽略）
            printer: 打印器对象
            use_memory_first: 是否优先使用内存缓存（忽略）
        """
        self.scene = None
        self.use_memory_first = use_memory_first

        # 初始化内存缓存相关属性，用于存储style keywords和caption
        self._memory_cache = {}
        self._memory_access_order = []
        self._max_memory_items = 1000

        if printer:
            self.printer = printer
        else:
            from .callbacks import PrintManager, PrintLevel
            self.printer = PrintManager(PrintLevel.INFO)

        self.printer.print_info("使用NoOpCacher - 仅使用内存缓存style keywords和caption")

    def set_scene(self, scene: str):
        """设置场景类型（无操作）"""
        self.scene = scene

    def save_keywords(self, user_id, style_kw: List[str], item_kw: List[str], caption: str) -> bool:
        """保存关键词到内存缓存"""
        try:
            # 使用与PMGCacher一致的缓存键格式
            cache_type = f"keywords/{self.scene}" if self.scene else "keywords"
            cache_key = str(int(user_id)) if isinstance(user_id, int) else user_id
            full_cache_key = f"{cache_type}_{cache_key}"

            data = {
                'style_kw': style_kw,
                'item_kw': item_kw,
                'caption': caption
            }
            self._update_memory_cache(full_cache_key, data)
            self.printer.print_debug(f"save_keywords: {full_cache_key}, style_kw: {data['style_kw']}, item_kw: {data['item_kw']}, caption: {data['caption']}")
            return True
        except Exception as e:
            if hasattr(self, 'printer'):
                self.printer.print_error(f"保存关键词到内存失败: {e}")
            return False

    def load_keywords(self, user_id) -> Optional[Tuple[List[str], List[str], str]]:
        """从内存缓存加载关键词"""
        try:
            # 使用与PMGCacher一致的缓存键格式
            cache_type = f"keywords/{self.scene}" if self.scene else "keywords"
            cache_key = str(int(user_id)) if isinstance(user_id, int) else user_id
            full_cache_key = f"{cache_type}_{cache_key}"

            if full_cache_key in self._memory_cache:
                data = self._memory_cache[full_cache_key]
                self._update_access_order(full_cache_key)
                self.printer.print_debug(f"load_keywords: {full_cache_key}, style_kw: {data['style_kw']}, item_kw: {data['item_kw']}, caption: {data['caption']}")
                return (data['style_kw'], data['item_kw'], data['caption'])
            else:
                self.printer.print_error(f"load_keywords error! full_cache_key: {full_cache_key} not found in cache")
                self.printer.print_warning(f"Available keys in cache: {list(self._memory_cache.keys())}")
                pass
            return None
        except Exception as e:
            if hasattr(self, 'printer'):
                self.printer.print_error(f"从内存加载关键词失败: {e}")
            return None

    def keywords_exists(self, user_id, keyword=None) -> bool:
        """检查关键词是否存在于内存缓存中"""
        # 使用与PMGCacher一致的缓存键格式
        cache_type = f"keywords/{self.scene}" if self.scene else "keywords"
        cache_key = str(int(user_id)) if isinstance(user_id, int) else user_id
        full_cache_key = f"{cache_type}_{cache_key}"
        return full_cache_key in self._memory_cache

    def save_embeddings(self, user_id, embeddings: Dict[str, Any]) -> bool:
        """保存embeddings（无操作）"""
        return True

    def load_embeddings(self, user_id) -> Optional[Dict[str, Any]]:
        """加载embeddings（无操作）"""
        return None

    def embeddings_exists(self, user_id) -> bool:
        """检查embeddings是否存在（无操作）"""
        return False

    def save_keywords_and_embeddings(self, user_id, style_kw: List[str], item_kw: List[str],
                                   caption: str, embeddings: Dict[str, Any]) -> bool:
        """保存关键词和embeddings（无操作）"""
        return True

    def load_keywords_and_embeddings(self, user_id) -> Tuple[Optional[Tuple[List[str], List[str], str]], Optional[Dict[str, Any]]]:
        """加载关键词和embeddings（无操作）"""
        return None, None

    def update_keywords(self, user_id, style_kw: List[str] = None, item_kw: List[str] = None,
                       caption: str = None, force_update: bool = False) -> bool:
        """更新关键词（无操作）"""
        return True

    def update_embeddings(self, user_id, hard_emb: Any = None, target_emb: Any = None,
                         caption_emb: Any = None, force_update: bool = False) -> bool:
        """更新embeddings（无操作）"""
        return True

    def clear_user_cache(self, user_id) -> bool:
        """清理用户缓存（无操作）"""
        return True

    def _update_memory_cache(self, key: str, data: Any):
        """
        更新内存缓存
        """
        # 如果缓存已满，移除最旧的项
        if len(self._memory_cache) >= self._max_memory_items and key not in self._memory_cache:
            if self._memory_access_order:
                oldest_key = self._memory_access_order.pop(0)
                if oldest_key in self._memory_cache:
                    del self._memory_cache[oldest_key]

        # 添加或更新缓存项
        self._memory_cache[key] = data
        self._update_access_order(key)

    def _update_access_order(self, key: str):
        """
        更新访问顺序
        """
        # 如果key已存在，先移除
        if key in self._memory_access_order:
            self._memory_access_order.remove(key)
        # 添加到末尾（最新访问）
        self._memory_access_order.append(key)

    def get_cache_stats(self) -> Dict[str, Any]:
        """
        获取缓存统计信息
        """
        total_size = sum(f.stat().st_size for f in self.cache_dir.rglob('*') if f.is_file()) / (1024 * 1024)  # MB

        # 统计各类型缓存数量
        type_counts = {}
        for cache_type_dir in self.cache_dir.iterdir():
            if cache_type_dir.is_dir():
                count = len(list(cache_type_dir.glob('*')))
                type_counts[cache_type_dir.name] = count

        return {
            "total_cache_size_mb": round(total_size, 2),
            "memory_cache_items": len(self._memory_cache),
            "cache_types": type_counts
        }

    def cleanup_old_cache(self, cache_type: str = None, days_old: int = 30):
        """
        清理超过指定天数的旧缓存

        Args:
            cache_type: 要清理的缓存类型，如果为None则清理所有类型
            days_old: 超过多少天的缓存被认为是旧的
        """
        cutoff = datetime.now() - timedelta(days=days_old)

        if cache_type:
            cache_dirs = [self.cache_dir / cache_type]
        else:
            cache_dirs = [d for d in self.cache_dir.iterdir() if d.is_dir()]

        for cache_dir in cache_dirs:
            if not cache_dir.exists():
                continue

            for cache_file in cache_dir.glob('*'):
                try:
                    # 检查文件修改时间
                    file_time = datetime.fromtimestamp(cache_file.stat().st_mtime)
                    if file_time < cutoff:
                        cache_file.unlink()
                        self.printer.print_info(f"Cleaned up old cache file: {cache_file}")
                except Exception as e:
                    self.printer.print_warning(f"Failed to process cache file {cache_file}: {e}")