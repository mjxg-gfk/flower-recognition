# -*- coding: utf-8 -*-
"""
⑨ 花卉识别 API 测试脚本

依赖安装：
    pip install requests

前置条件：
    先启动服务（二选一）：
        python 8.serve_api.py
        dist\\FlowerApiServer\\FlowerApiServer.exe

用法：
    # 1. 健康检查 + 单张图片预测（默认取测试集第一张）
    python 9.test_api.py

    # 2. 指定图片
    python 9.test_api.py --image flower_images_split/test/tulip/010.jpg

    # 3. 批量评估整个测试集：逐类统计准确率、平均耗时、列出错判样本
    python 9.test_api.py --dir flower_images_split/test

    # 4. 只评估每类前 5 张（快速验证）
    python 9.test_api.py --dir flower_images_split/test --limit 5

    # 5. 换服务地址
    python 9.test_api.py --url http://192.168.1.10:8000
"""
import argparse
import os
import sys
import time

import requests

# Windows 控制台/重定向时统一用 UTF-8 输出，避免中文变成问号
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

VALID_EXTS = ('.jpg', '.jpeg', '.png', '.bmp')


def check_health(base_url):
    """GET /health，确认服务与模型就绪。"""
    resp = requests.get(base_url + "/health", timeout=10)
    resp.raise_for_status()
    return resp.json()


def predict_file(base_url, image_path):
    """POST /predict 上传单张图片，返回 (结果 JSON, 耗时秒)。"""
    with open(image_path, "rb") as f:
        start = time.perf_counter()
        resp = requests.post(
            base_url + "/predict",
            files={"file": (os.path.basename(image_path), f, "image/jpeg")},
            timeout=30,
        )
        elapsed = time.perf_counter() - start
    resp.raise_for_status()
    return resp.json(), elapsed


def find_first_image(root):
    for class_name in sorted(os.listdir(root)):
        class_dir = os.path.join(root, class_name)
        if not os.path.isdir(class_dir):
            continue
        for name in sorted(os.listdir(class_dir)):
            if name.lower().endswith(VALID_EXTS):
                return os.path.join(class_dir, name)
    return None


def evaluate_directory(base_url, root, limit=0):
    """按类别目录批量调用接口，统计准确率与耗时。"""
    per_class = {}
    mismatches = []
    latencies = []

    for class_name in sorted(os.listdir(root)):
        class_dir = os.path.join(root, class_name)
        if not os.path.isdir(class_dir):
            continue
        files = [f for f in sorted(os.listdir(class_dir)) if f.lower().endswith(VALID_EXTS)]
        if limit > 0:
            files = files[:limit]

        correct = 0
        for name in files:
            path = os.path.join(class_dir, name)
            try:
                result, elapsed = predict_file(base_url, path)
            except requests.RequestException as e:
                print(f"[请求失败] {path}：{e}")
                continue
            latencies.append(elapsed)
            if result["class"] == class_name:
                correct += 1
            elif len(mismatches) < 10:
                mismatches.append((path, result["class"], result["confidence"]))

        per_class[class_name] = (correct, len(files))
        print(f"{class_name:10s} {correct}/{len(files)}")

    total_correct = sum(c for c, _ in per_class.values())
    total = sum(t for _, t in per_class.values())
    if total == 0:
        print("没有可评估的图片")
        return

    print("-" * 40)
    print(f"总计：{total_correct}/{total} = {total_correct / total:.4f}（{total_correct / total:.2%}）")
    if latencies:
        avg_ms = sum(latencies) / len(latencies) * 1000
        print(f"平均请求耗时：{avg_ms:.1f} ms（含上传与推理）")

    if mismatches:
        print("\n错判样本（最多列 10 条）：")
        for path, pred, conf in mismatches:
            print(f"  {path} -> {pred}（{conf:.2%}）")


def main():
    parser = argparse.ArgumentParser(description="花卉识别 API 测试脚本")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="服务地址")
    parser.add_argument("--image", help="单张图片路径；不传则使用测试集第一张")
    parser.add_argument("--dir", help="批量评估的目录（应包含按类别划分的子目录）")
    parser.add_argument("--limit", type=int, default=0, help="每类最多评估多少张，0 表示全部")
    args = parser.parse_args()

    base_url = args.url.rstrip("/")

    print(f"服务地址：{base_url}")
    try:
        health = check_health(base_url)
    except requests.RequestException as e:
        print(f"无法连接服务：{e}")
        print("请先启动：python 8.serve_api.py 或 dist\\FlowerApiServer\\FlowerApiServer.exe")
        sys.exit(1)

    print(f"服务状态：{health['status']} | 模型：{health['model']}（{health['arch']}，{health['device']}）")
    print(f"类别：{health['classes']}")

    if args.dir:
        evaluate_directory(base_url, args.dir, args.limit)
        return

    image = args.image or find_first_image(os.path.join("flower_images_split", "test"))
    if not image or not os.path.exists(image):
        print("未找到可测试的图片，请用 --image 指定")
        sys.exit(1)

    result, elapsed = predict_file(base_url, image)
    print(f"\n图片：{image}")
    print(f"结果：{result['class']}（{result['name_cn']}），置信度 {result['confidence']:.2%}")
    print(f"耗时：{elapsed * 1000:.1f} ms")


if __name__ == "__main__":
    main()
