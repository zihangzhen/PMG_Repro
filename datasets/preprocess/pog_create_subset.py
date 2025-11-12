#!/usr/bin/env python3
"""
POG数据集子集构造脚本
构造前1200个用户的子数据集，并只下载需要的item图片
"""

import os
import json
import requests
import time
from urllib.parse import urlparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
from tqdm import tqdm
from collections import defaultdict, Counter

def fix_url(url):
    """
    修复不完整的URL，添加http:前缀
    """
    if not url:
        return None

    url = url.strip()
    if url.startswith('//'):
        return 'http:' + url
    elif url.startswith('http://') or url.startswith('https://'):
        return url
    else:
        return 'http://' + url

def parse_user_data(file_path, max_users=1200):
    """
    解析user_data.txt文件，获取前max_users个用户的数据
    格式: user_id,item_id;item_id;...,outfit_id
    去掉最后的outfit_id，将最后一个item_id作为target

    Returns:
        dict: {user_id: {'history_item_ids': [item_ids...], 'target_item_id': target_item_id}}
    """
    user_data = {}
    user_count = 0

    print(f"正在解析用户数据，限制前{max_users}个用户...")

    with open(file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            if user_count >= max_users:
                break

            line = line.strip()
            if not line:
                continue

            try:
                # 格式为: user_id,item_id1;item_id2;...;item_idN,outfit_id
                parts = line.split(',')
                if len(parts) >= 3:  # user_id, item_ids_str, outfit_id
                    user_id = parts[0].strip()
                    item_ids_str = parts[1].strip()
                    # parts[2] 是 outfit_id，我们忽略它

                    if user_id and item_ids_str:
                        # 解析item_ids
                        item_ids = [item_id.strip() for item_id in item_ids_str.split(';') if item_id.strip()]

                        if len(item_ids) >= 2:  # 至少需要2个item，一个作为历史，一个作为target
                            # 最后一个item作为target，其余作为history
                            target_item = item_ids[-1]
                            history_items = item_ids[:-1]

                            user_data[user_id] = {
                                'history_item_ids': history_items,
                                'target_item_id': target_item
                            }
                            user_count += 1

                            if user_count % 100 == 0:
                                print(f"已处理 {user_count} 个用户...")

            except Exception as e:
                print(f"解析第{line_num}行时出错: {e}")
                continue

    print(f"成功解析 {len(user_data)} 个用户的数据")
    return user_data

def parse_item_data(file_path, needed_item_ids):
    """
    解析item_data.txt文件，只保留需要的item
    格式: item_id,cate_id,pic_url,title

    Returns:
        dict: {item_id: { 'title': title, 'poster_path': pic_url, 'genre': cate_id}}
    """
    item_data = {}
    needed_item_set = set(needed_item_ids)

    print(f"正在解析item数据，需要的item数量: {len(needed_item_set)}")

    with open(file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue

            try:
                # 格式为: item_id,cate_id,pic_url,title
                parts = line.split(',')
                if len(parts) >= 4:
                    item_id = parts[0].strip()
                    cate_id = parts[1].strip()
                    pic_url = parts[2].strip()
                    title = parts[3].strip()

                    if item_id in needed_item_set:
                        # 处理pic_url，补充http:前缀
                        if pic_url and not pic_url.startswith(('http://', 'https://')):
                            if pic_url.startswith('//'):
                                pic_url = 'http:' + pic_url
                            elif not pic_url.startswith('http'):
                                pic_url = 'http://' + pic_url

                        item_data[item_id] = {
                            'title': title,
                            'poster_path': pic_url,
                            'genre': cate_id
                        }

                        if len(item_data) % 1000 == 0:
                            print(f"已找到 {len(item_data)} 个需要的item...")

                        # 如果已找到所有需要的item，可以提前退出
                        if len(item_data) >= len(needed_item_set):
                            break

            except Exception as e:
                print(f"解析第{line_num}行时出错: {e}")
                continue

    print(f"成功解析 {len(item_data)} 个需要的item")
    return item_data

def download_image(item_id, pic_url, output_dir, timeout=30, max_retries=3):
    """
    下载单张图片
    """
    if not pic_url:
        return item_id, False, "Empty URL"

    fixed_url = fix_url(pic_url)
    if not fixed_url:
        return item_id, False, "Invalid URL"

    output_path = os.path.join(output_dir, f"{item_id}.jpg")

    if os.path.exists(output_path):
        return item_id, True, "Already exists"

    for attempt in range(max_retries):
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            }

            response = requests.get(fixed_url, headers=headers, timeout=timeout, stream=True)
            response.raise_for_status()

            content_type = response.headers.get('content-type', '').lower()
            if not any(img_type in content_type for img_type in ['image/', 'jpeg', 'jpg', 'png', 'gif', 'webp']):
                return item_id, False, f"Not an image: {content_type}"

            with open(output_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)

            return item_id, True, "Downloaded successfully"

        except requests.exceptions.RequestException as e:
            if attempt == max_retries - 1:
                return item_id, False, f"Download failed after {max_retries} attempts: {str(e)}"
            time.sleep(1)
        except Exception as e:
            return item_id, False, f"Unexpected error: {str(e)}"

    return item_id, False, "Unknown error"

def save_subset_data(user_data, item_data, args):
    """
    保存子数据集
    """
    output_dir = args.output_dir
    max_user_num = args.max_users

    # 保存为JSON文件
    subset_file = os.path.join(output_dir, f'user_info_{max_user_num}.json')
    with open(subset_file, 'w', encoding='utf-8') as f:
        json.dump(user_data, f, ensure_ascii=False, indent=2)

    subset_file = os.path.join(output_dir, f'item_info_{max_user_num}.json')
    with open(subset_file, 'w', encoding='utf-8') as f:
        json.dump(item_data, f, ensure_ascii=False, indent=2)

    print(f"子数据集已保存到: {subset_file}")

    # 保存统计信息
    stats_file = os.path.join(output_dir, f'pog_subset{max_user_num}_stats.txt')
    with open(stats_file, 'w', encoding='utf-8') as f:
        f.write(f"POG子数据集统计信息\n")
        f.write(f"创建时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"用户数量: {len(user_data)}\n")
        f.write(f"Item数量: {len(item_data)}\n")

        # 统计每个用户的item数量
        user_history_counts = [len(user_info['history_item_ids']) for user_info in user_data.values()]
        user_total_counts = [len(user_info['history_item_ids']) + 1 for user_info in user_data.values()]  # +1 for target
        f.write(f"\n用户item统计:\n")
        f.write(f"平均每用户历史item数: {sum(user_history_counts) / len(user_history_counts):.2f}\n")
        f.write(f"平均每用户总item数: {sum(user_total_counts) / len(user_total_counts):.2f}\n")
        f.write(f"最多历史item数: {max(user_history_counts)}\n")
        f.write(f"最少历史item数: {min(user_history_counts)}\n")

    print(f"统计信息已保存到: {stats_file}")
    return subset_file

def main():
    parser = argparse.ArgumentParser(description='构造POG数据集子集并下载图片')
    parser.add_argument('--data_dir', type=str,
                       default='/data-nfs/gpu3/.tmp/data/dataset/pog',
                       help='POG数据集目录')
    parser.add_argument('--output_dir', type=str,
                       default='/data-nfs/gpu3/.tmp/data/dataset/pog',
                       help='输出目录')
    parser.add_argument('--max_users', type=int, default=1200,
                       help='最大用户数量')
    parser.add_argument('--max_workers', type=int, default=10,
                       help='下载线程数')
    parser.add_argument('--download_images', action='store_true',
                       help='是否下载图片')

    args = parser.parse_args()

    print("=" * 60)
    print("POG数据集子集构造器")
    print("=" * 60)

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    # 文件路径
    user_data_path = os.path.join(args.data_dir, 'user_data.txt')
    outfit_data_path = os.path.join(args.data_dir, 'outfit_data.txt')
    item_data_path = os.path.join(args.data_dir, 'item_data.txt')

    # 检查文件是否存在
    for file_path in [user_data_path, outfit_data_path, item_data_path]:
        if not os.path.exists(file_path):
            print(f"错误: 找不到文件 {file_path}")
            return

    # 1. 解析用户数据
    user_data = parse_user_data(user_data_path, args.max_users)
    if not user_data:
        print("没有找到有效的用户数据")
        return

    # 2. 收集所有需要的item_ids
    all_needed_items = set()
    for user_id, user_info in user_data.items():
        all_needed_items.update(user_info['history_item_ids'])
        all_needed_items.add(user_info['target_item_id'])

    print(f"总共需要 {len(all_needed_items)} 个不同的item")

    # 3. 解析item数据，只保留需要的item
    item_data = parse_item_data(item_data_path, all_needed_items)

    # 4. 保存子数据集
    subset_file = save_subset_data(user_data, item_data, args)

    # 5. 生成item_info.json文件
    item_info_file = os.path.join(args.output_dir, 'item_info.json')
    with open(item_info_file, 'w', encoding='utf-8') as f:
        json.dump(item_data, f, ensure_ascii=False, indent=2)
    print(f"Item信息已保存到: {item_info_file}")

    # 6. 下载图片（如果指定）
    if args.download_images:
        print("\n开始下载图片...")

        image_dir = os.path.join(args.output_dir, 'images')
        os.makedirs(image_dir, exist_ok=True)

        # 只下载有poster_path的item
        items_to_download = [(item_id, info['poster_path'])
                           for item_id, info in item_data.items()
                           if info.get('poster_path')]

        print(f"需要下载 {len(items_to_download)} 张图片")

        success_count = 0
        failed_count = 0
        skipped_count = 0

        with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
            future_to_item = {
                executor.submit(download_image, item_id, pic_url, image_dir): (item_id, pic_url)
                for item_id, pic_url in items_to_download
            }

            with tqdm(total=len(items_to_download), desc="下载进度") as pbar:
                for future in as_completed(future_to_item):
                    item_id, pic_url = future_to_item[future]

                    try:
                        item_id_result, success, message = future.result()

                        if success:
                            if "Already exists" in message:
                                skipped_count += 1
                            else:
                                success_count += 1
                        else:
                            failed_count += 1
                            if failed_count <= 10:
                                print(f"\n下载失败 {item_id}: {message}")

                    except Exception as e:
                        failed_count += 1
                        print(f"\n处理 {item_id} 时出错: {e}")

                    pbar.update(1)
                    pbar.set_postfix({
                        '成功': success_count,
                        '跳过': skipped_count,
                        '失败': failed_count
                    })

        print(f"\n图片下载完成:")
        print(f"成功: {success_count}, 跳过: {skipped_count}, 失败: {failed_count}")

    print("\n" + "=" * 60)
    print("子数据集构造完成!")
    print(f"输出目录: {args.output_dir}")
    print(f"子数据集文件: {subset_file}")
    print("=" * 60)

if __name__ == "__main__":
    main()