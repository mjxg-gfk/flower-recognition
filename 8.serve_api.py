# -*- coding: utf-8 -*-
"""
⑧ 花卉识别 HTTP 推理服务（FastAPI）

依赖安装：
    pip install fastapi uvicorn python-multipart

运行方式（在 flower_recognition/ 目录下）：
    python 8.serve_api.py

启动后：
    健康检查  GET  http://127.0.0.1:8000/health
    上传预测  POST http://127.0.0.1:8000/predict   （form-data，字段名 file）
    接口文档  http://127.0.0.1:8000/docs

模型：
    优先读取 ./resnet50_finetune_model.pth（效果最好），不存在时回退到
    ./flower_classification_model.pth；也可用环境变量 FLOWER_MODEL 指定其他 .pth。
    服务会按 checkpoint 的 arch 字段自动识别 ResNet18 / ResNet50。
"""
import io
import os

import torch
import torch.nn as nn
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms

# ---------- 配置 ----------
# 优先用环境变量指定；否则自动挑目录里效果最好的模型（ResNet50 微调 > ResNet18 默认）
def resolve_model_path():
    env_path = os.environ.get("FLOWER_MODEL")
    if env_path:
        return env_path
    for candidate in ("resnet50_finetune_model.pth", "flower_classification_model.pth"):
        if os.path.exists(candidate):
            return candidate
    return "flower_classification_model.pth"


MODEL_PATH = resolve_model_path()
IMG_SIZE = 224
FALLBACK_CLASSES = ["gardenia", "peony", "plum", "rose", "tulip"]
CN_NAMES = {
    "gardenia": "栀子花",
    "peony": "牡丹",
    "plum": "梅花",
    "rose": "玫瑰",
    "tulip": "郁金香",
}

app = FastAPI(title="花卉识别服务", version="1.0.0")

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
    """服务启动时加载一次，之后所有请求复用。"""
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
    """健康检查：返回服务状态、当前模型与类别列表。"""
    return {
        "status": "ok",
        "model": MODEL_PATH,
        "arch": arch,
        "device": str(device),
        "classes": class_names,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """上传一张图片，返回预测类别（英文 + 中文）与置信度。"""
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


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
