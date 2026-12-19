# -*- coding: utf-8 -*-
"""
2.split_data.py —— 训练/测试集划分（8:2）

功能：
    遍历 ./flower_images 下每个类别文件夹，
    用固定随机种子 42 打乱图片列表，
    按 8:2 复制到 ./flower_images_split/train 和 ./flower_images_split/test。

运行方式（必须在 flower_recognition/ 目录下）：
    python 2.split_data.py
"""
import os
import random
import shutil

SOURCE_DIR = "flower_images"             # 原始数据目录（按类别分文件夹）
OUTPUT_DIR = "flower_images_split"       # 划分后的数据目录
TRAIN_RATIO = 0.8                     # 训练集比例
RANDOM_SEED = 42                      # 固定随机种子，保证每次划分结果一致、可复现
VALID_EXTS = {'.jpg', '.jpeg', '.png', '.bmp'}   # 合法图片后缀（统一小写）


def collect_images(category_dir):
    """收集一个类别文件夹下的所有图片。

    注意：一次取后缀、转小写、用集合判断，而不是按多个后缀反复 glob。
    否则在 Windows 上 glob 不区分大小写，每张图会被统计两次。
    """
    images = []
    for name in os.listdir(category_dir):
        path = os.path.join(category_dir, name)
        if os.path.isfile(path) and os.path.splitext(name)[1].lower() in VALID_EXTS:
            images.append(path)
    return images


def split_category(category):
    """对单个类别做 8:2 划分，并复制到 train/test 目录（复制而非移动，原始数据保留）"""
    source_path = os.path.join(SOURCE_DIR, category)
    train_path = os.path.join(OUTPUT_DIR, "train", category)
    test_path = os.path.join(OUTPUT_DIR, "test", category)
    os.makedirs(train_path, exist_ok=True)
    os.makedirs(test_path, exist_ok=True)

    images = collect_images(source_path)
    random.shuffle(images)                       # 随机种子已在 main 中固定
    split_idx = int(len(images) * TRAIN_RATIO)   # 前 80% 训练，后 20% 测试
    train_images = images[:split_idx]
    test_images = images[split_idx:]

    for img in train_images:
        shutil.copy2(img, os.path.join(train_path, os.path.basename(img)))
    for img in test_images:
        shutil.copy2(img, os.path.join(test_path, os.path.basename(img)))

    print(f"🍎 「{category}」：总{len(images)}张 → 训练集{len(train_images)}张 | 测试集{len(test_images)}张")
    return len(train_images), len(test_images)


def main():
    if not os.path.isdir(SOURCE_DIR):
        print(f"未找到数据目录 {SOURCE_DIR}，请先运行 1.download_data.py 或手动准备数据。")
        return

    categories = sorted(
        d for d in os.listdir(SOURCE_DIR)
        if os.path.isdir(os.path.join(SOURCE_DIR, d))
    )

    print("========== 开始划分训练集/测试集（8:2）==========")
    random.seed(RANDOM_SEED)
    total_train = 0
    total_test = 0
    for category in categories:
        n_train, n_test = split_category(category)
        total_train += n_train
        total_test += n_test

    print()
    print("========== 数据集划分完成 ==========")
    print(f"📊 整体统计：训练集{total_train}张 | 测试集{total_test}张")


if __name__ == "__main__":
    main()
