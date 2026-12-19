# -*- coding: utf-8 -*-
"""
⑩ 一键启动：花卉识别 HTTP 服务 + 自动自检

把 8.serve_api.py（服务端）和 9.test_api.py（测试端）合并成一个程序：
双击后自动启动服务 -> 等待就绪 -> 跑一遍接口测试 -> 保持服务运行。

依赖安装：
    pip install fastapi uvicorn python-multipart requests

用法：
    # 一键启动：启动服务 + 单张图片自检，之后保持服务运行（Ctrl+C 退出）
    python 10.api_all_in_one.py

    # 启动后跑完整测试集评估，再保持运行
    python 10.api_all_in_one.py --dir flower_images_split/test

    # 每类只测 3 张
    python 10.api_all_in_one.py --dir flower_images_split/test --limit 3

    # 只测指定图片
    python 10.api_all_in_one.py --image flower_images_split/test/tulip/010.jpg

    # 自检完自动退出（适合脚本/流水线）
    python 10.api_all_in_one.py --exit-after-test

    # 换端口
    python 10.api_all_in_one.py --port 8080
"""
import argparse
import io
import os
import socket
import sys
import threading
import time

import requests
import torch
import torch.nn as nn
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms

# Windows 控制台/重定向时统一用 UTF-8 输出，避免中文变成问号
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

# ---------- 配置 ----------
IMG_SIZE = 224
FALLBACK_CLASSES = ["gardenia", "peony", "plum", "rose", "tulip"]
CN_NAMES = {
    "gardenia": "栀子花",
    "peony": "牡丹",
    "plum": "梅花",
    "rose": "玫瑰",
    "tulip": "郁金香",
}
VALID_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def resolve_model_path():
    """优先用环境变量指定；否则自动挑目录里效果最好的模型。"""
    env_path = os.environ.get("FLOWER_MODEL")
    if env_path:
        return env_path
    for candidate in ("resnet50_finetune_model.pth", "flower_classification_model.pth"):
        if os.path.exists(candidate):
            return candidate
    return "flower_classification_model.pth"


MODEL_PATH = resolve_model_path()

app = FastAPI(title="花卉识别服务", version="1.1.0")

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class FlowerResNet(nn.Module):
    """与训练脚本一致：ResNet18 冻结主干 + 线性分类头。"""

    def __init__(self, num_classes=5):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        for param in self.backbone.parameters():
            param.requires_grad = False
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)


def build_model(checkpoint, num_classes):
    """按 arch 字段重建网络：缺省 ResNet18，3b/3c 的 checkpoint 为 ResNet50。"""
    arch = checkpoint.get("arch", "resnet18")
    if arch == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        model = FlowerResNet(num_classes=num_classes)
    return model, arch


def load_model():
    """启动时加载一次，之后所有请求复用。"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(f"未找到模型文件 {MODEL_PATH}，请先训练或设置 FLOWER_MODEL 环境变量")

    checkpoint = torch.load(MODEL_PATH, map_location=device)
    class_names = checkpoint.get("class_names", FALLBACK_CLASSES)
    model, arch = build_model(checkpoint, len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    print(f"模型已加载：{MODEL_PATH}（{arch}，{len(class_names)} 类，设备 {device}）")
    return model, device, class_names, arch


model, device, class_names, arch = load_model()


@app.get("/")
def read_root():
    return {"message": "花卉识别服务已启动", "docs": "/docs", "classes": class_names}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": MODEL_PATH,
        "arch": arch,
        "device": str(device),
        "classes": class_names,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="上传文件为空")
    try:
        image = Image.open(io.BytesIO(data))
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="无法解析该图片，请上传 jpg/png 文件")

    img_tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        prob = torch.softmax(model(img_tensor), dim=1)[0]
        confidence, index = torch.max(prob, 0)

    pred_name = class_names[index.item()]
    return {
        "class": pred_name,
        "name_cn": CN_NAMES.get(pred_name, pred_name),
        "confidence": round(confidence.item(), 4),
    }


# ---------- 自检（原 9.test_api.py 的功能） ----------
def port_in_use(host, port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def wait_until_ready(base_url, timeout=40):
    """轮询 /health，直到服务就绪。"""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            resp = requests.get(base_url + "/health", timeout=2)
            if resp.status_code == 200:
                return resp.json()
        except requests.RequestException:
            pass
        time.sleep(0.5)
    return None


def find_first_image(root):
    if not os.path.isdir(root):
        return None
    for class_name in sorted(os.listdir(root)):
        class_dir = os.path.join(root, class_name)
        if not os.path.isdir(class_dir):
            continue
        for name in sorted(os.listdir(class_dir)):
            if name.lower().endswith(VALID_EXTS):
                return os.path.join(class_dir, name)
    return None


def predict_file(base_url, image_path):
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


def run_single_test(base_url, image_path):
    result, elapsed = predict_file(base_url, image_path)
    print(f"\n[自检] 图片：{image_path}")
    print(f"[自检] 结果：{result['class']}（{result['name_cn']}），置信度 {result['confidence']:.2%}，耗时 {elapsed * 1000:.1f} ms")
    return result


def run_batch_test(base_url, root, limit=0):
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
        print(f"[自检] {class_name:10s} {correct}/{len(files)}")

    total_correct = sum(c for c, _ in per_class.values())
    total = sum(t for _, t in per_class.values())
    if total == 0:
        print("[自检] 没有可评估的图片")
        return

    print(f"[自检] 总计：{total_correct}/{total} = {total_correct / total:.4f}（{total_correct / total:.2%}）")
    if latencies:
        print(f"[自检] 平均请求耗时：{sum(latencies) / len(latencies) * 1000:.1f} ms")
    if mismatches:
        print("[自检] 错判样本（最多 10 条）：")
        for path, pred, conf in mismatches:
            print(f"        {path} -> {pred}（{conf:.2%}）")


def main():
    parser = argparse.ArgumentParser(description="一键启动花卉识别服务并自检")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址，默认 127.0.0.1")
    parser.add_argument("--port", type=int, default=8000, help="监听端口，默认 8000")
    parser.add_argument("--image", help="自检用的单张图片")
    parser.add_argument("--dir", help="自检用的批量目录（按类别分子目录）")
    parser.add_argument("--limit", type=int, default=0, help="批量自检每类最多多少张，0 为全部")
    parser.add_argument("--no-test", action="store_true", help="只启动服务，不跑自检")
    parser.add_argument("--exit-after-test", action="store_true", help="自检完成后自动退出")
    args = parser.parse_args()

    if port_in_use(args.host, args.port):
        print(f"端口 {args.port} 已被占用：请先关闭占用该端口的程序，或换一个 --port")
        sys.exit(1)

    base_url = f"http://{args.host}:{args.port}"
    config = uvicorn.Config(app, host=args.host, port=args.port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    info = wait_until_ready(base_url)
    if info is None:
        print("服务启动失败：等待 /health 超时")
        sys.exit(1)

    print(f"服务已就绪：{base_url}")
    print(f"接口文档：{base_url}/docs")
    print(f"模型：{info['model']}（{info['arch']}，{info['device']}）")

    if not args.no_test:
        if args.dir:
            run_batch_test(base_url, args.dir, args.limit)
        else:
            image = args.image or find_first_image(os.path.join("flower_images_split", "test"))
            if image and os.path.exists(image):
                run_single_test(base_url, image)
            else:
                print("[自检] 未找到测试图片，跳过（可用 --image 指定）")

    if args.exit_after_test:
        server.should_exit = True
        thread.join(timeout=5)
        print("自检完成，服务已退出")
        return

    print("\n服务运行中，按 Ctrl+C 停止")
    try:
        while thread.is_alive():
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n正在停止服务……")
        server.should_exit = True
        thread.join(timeout=5)
    print("服务已停止")


if __name__ == "__main__":
    main()
