# 花卉识别模型部署说明

本文档说明如何将 `flower_classification_model.pth` 部署到推理环境：本地脚本推理、HTTP 接口服务、以及可选的 ONNX 导出。文中所有加载方式与预处理参数均已在本机实测验证。

## 1. 模型概述

| 项目 | 内容 |
| --- | --- |
| 模型文件 | `flower_classification_model.pth`（约 44.8 MB） |
| 网络结构 | ResNet18（ImageNet 预训练主干，冻结）+ 线性分类头（512 → 5） |
| 输入 | RGB 图片，固定缩放 224 × 224 |
| 预处理 | `ToTensor` + ImageNet 归一化（mean `[0.485, 0.456, 0.406]`，std `[0.229, 0.224, 0.225]`） |
| 输出 | 5 类 logits，经 Softmax 得到各类概率 |
| 类别顺序 | `['gardenia', 'peony', 'plum', 'rose', 'tulip']`（必须与 checkpoint 内 `class_names` 保持一致） |
| 指标 | 测试集准确率 **92.47%（135/146）**，最佳轮次 Epoch 6 |
| 推理耗时 | 本机 CPU 单张约 15 ms（前向计算） |

> 重要：类别名不是写死在代码里的，而是随 checkpoint 保存。推理端一律从 `ckpt["class_names"]` 读取，禁止自行重排或按字母序硬编码，否则会出现“模型置信度很高但结果全错”。

## 2. Checkpoint 文件结构

`torch.load("flower_classification_model.pth", map_location="cpu")` 的返回值为 dict：

```python
{
    "model_state_dict": {...},      # 权重，key 以 "backbone." 开头
    "optimizer_state_dict": {...},  # 仅用于继续训练，推理时可忽略
    "class_names": ["gardenia", "peony", "plum", "rose", "tulip"],
    "final_accuracy": 0.9247,       # 最佳权重在测试集上的准确率
    "best_epoch": 6,
    "epochs": 15,
    "history": {...}                # 训练曲线数据，推理时可忽略
}
```

## 3. 运行环境

已验证版本（Linux / Windows 均可）：

```text
Python      3.8.10
torch       2.4.1+cpu
torchvision 0.19.1+cpu
numpy       1.24.4
pillow      10.4.0
```

安装命令（国内网络建议使用镜像源）：

```bash
pip install torch==2.4.1 torchvision==0.19.1 numpy==1.24.4 pillow \
    -i https://mirrors.aliyun.com/pypi/simple/
```

如需 HTTP 服务，再安装：

```bash
pip install fastapi uvicorn python-multipart -i https://mirrors.aliyun.com/pypi/simple/
```

如需导出 ONNX，再安装（已验证 onnx 1.17.0）：

```bash
pip install onnx==1.17.0 -i https://mirrors.aliyun.com/pypi/simple/
```

> 提示：torch 2.4 加载 checkpoint 时会提示 `FutureWarning: weights_only=False`，属正常现象，不影响推理。

## 4. 加载模型（关键步骤）

训练脚本中的模型是一个包装类 `FlowerResNet`，其内部 `backbone` 属性导致权重 key 带有 `backbone.` 前缀。部署端不要复用该类，按下面的方式重建即可（无需复制训练脚本、无需联网）：

```python
import torch
import torch.nn as nn
from torchvision import models

ckpt = torch.load("flower_classification_model.pth", map_location="cpu")
class_names = ckpt["class_names"]

state = {k.replace("backbone.", "", 1): v for k, v in ckpt["model_state_dict"].items()}
model = models.resnet18(weights=None)          # 不要用 IMAGENET1K_V1，否则会触发联网下载
model.fc = nn.Linear(model.fc.in_features, len(class_names))
model.load_state_dict(state)                   # 无 missing / unexpected key
model.eval()
```

## 5. 单张图片推理（可直接运行）

```python
# predict.py
import sys

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

MODEL_PATH = "flower_classification_model.pth"

ckpt = torch.load(MODEL_PATH, map_location="cpu")
class_names = ckpt["class_names"]

state = {k.replace("backbone.", "", 1): v for k, v in ckpt["model_state_dict"].items()}
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(class_names))
model.load_state_dict(state)
model.eval()

# 必须与训练时验证集预处理完全一致：只做 Resize，不要加 CenterCrop
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def predict(image_path):
    image = Image.open(image_path).convert("RGB")   # 统一转 RGB，兼容灰度图/透明通道
    tensor = transform(image).unsqueeze(0)
    with torch.no_grad():
        prob = torch.softmax(model(tensor), dim=1)[0]
    confidence, index = torch.max(prob, 0)
    return class_names[index.item()], confidence.item()


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "flower_images_split/test/gardenia/001.jpg"
    name, conf = predict(path)
    print(f"{path} -> {name}（置信度 {conf:.2%}）")
```

运行示例：

```bash
python predict.py flower_images_split/test/gardenia/001.jpg
# 输出：flower_images_split/test/gardenia/001.jpg -> gardenia（置信度 66.30%）
```

## 6. HTTP 服务部署（FastAPI）

```python
# serve.py
import io

import torch
import torch.nn as nn
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms

MODEL_PATH = "flower_classification_model.pth"

app = FastAPI(title="花卉识别服务")

ckpt = torch.load(MODEL_PATH, map_location="cpu")
CLASS_NAMES = ckpt["class_names"]
state = {k.replace("backbone.", "", 1): v for k, v in ckpt["model_state_dict"].items()}
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
model.load_state_dict(state)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def predict(image):
    tensor = transform(image.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        prob = torch.softmax(model(tensor), dim=1)[0]
    confidence, index = torch.max(prob, 0)
    return {"class": CLASS_NAMES[index.item()], "confidence": round(confidence.item(), 4)}


@app.get("/health")
def health():
    return {"status": "ok", "classes": CLASS_NAMES}


@app.post("/predict")
async def predict_api(file: UploadFile = File(...)):
    data = await file.read()
    try:
        image = Image.open(io.BytesIO(data))
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="无法解析该图片，请上传 jpg/png 文件")
    return predict(image)
```

启动服务：

```bash
uvicorn serve:app --host 0.0.0.0 --port 8000
```

调用示例：

```bash
curl.exe -X POST "http://127.0.0.1:8000/predict" \
    -F "file=@flower_images_split/test/gardenia/001.jpg"
```

返回：

```json
{"class": "gardenia", "confidence": 0.663}
```

## 7. 导出 ONNX（可选，供非 Python 环境集成）

```python
# export_onnx.py
import torch
import torch.nn as nn
from torchvision import models

ckpt = torch.load("flower_classification_model.pth", map_location="cpu")
class_names = ckpt["class_names"]

state = {k.replace("backbone.", "", 1): v for k, v in ckpt["model_state_dict"].items()}
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(class_names))
model.load_state_dict(state)
model.eval()

dummy = torch.randn(1, 3, 224, 224)
torch.onnx.export(
    model, dummy, "flower_classification_model.onnx",
    input_names=["input"], output_names=["logits"],
    dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    opset_version=17,
)

with open("flower_class_names.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(class_names))     # 类别顺序必须与模型输出索引对应
print("已导出 flower_classification_model.onnx")
```

ONNX 推理端注意：

- 输入张量需自行完成 Resize(224×224)、`ToTensor`（除以 255、CHW 排布）、ImageNet 归一化。
- 输出为 logits，需自行做 Softmax；类别名按 `flower_class_names.txt` 的行号对应。

## 8. 部署正确性验收

部署完成后，建议用测试集跑一遍验收，输出应为 **135/146 = 92.47%**；若明显偏低，说明预处理或类别顺序有问题。

```python
import os

correct = total = 0
for name in class_names:
    folder = os.path.join("flower_images_split", "test", name)
    for f in os.listdir(folder):
        if not f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
            continue
        label, _ = predict(os.path.join(folder, f))
        correct += int(label == name)
        total += 1
print(f"{correct}/{total} = {correct / total:.4f}")
```

## 9. 注意事项

1. **类别顺序**：永远以 checkpoint 中的 `class_names` 为准，不要在部署端重新排序。
2. **预处理一致性**：只做 `Resize((224, 224))` + `ToTensor` + ImageNet 归一化；加 `CenterCrop`、换尺寸或换归一化参数都会掉准确率。
3. **不要加载预训练权重**：使用 `models.resnet18(weights=None)`；若用 `weights="IMAGENET1K_V1"`，首次运行会联网下载 46.8 MB 权重，离线环境会阻塞。
4. **权重 key 前缀**：直接 `load_state_dict(ckpt["model_state_dict"])` 到裸 `resnet18` 会报大量 `Missing key(s) ... backbone.conv1.weight`，必须先去掉 `backbone.` 前缀。
5. **图片解码**：统一 `convert("RGB")`；损坏图片会抛 `UnidentifiedImageError`，服务端应捕获并返回 400。
6. **版本固定**：checkpoint 由 torch 2.4.1 保存，跨大版本加载可能报 `PytorchStreamReader failed` 等错误，务必固定 torch / torchvision 版本。
7. **资源占用**：模型 44.8 MB，进程常驻内存约 300–500 MB；CPU 部署建议单进程 + 多线程，单张约 15 ms，可支撑每秒几十次请求；高并发场景应限制上传图片大小（如 ≤ 5 MB），避免大图解码占满内存。
8. **安全**：`torch.load` 基于 pickle 反序列化，只能加载可信来源的模型文件，不要直接加载用户上传的权重。

## 10. 常见问题

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| `Missing key(s) ... backbone.*` | 直接用裸 resnet18 加载带前缀权重 | 按第 4 节去掉 `backbone.` 前缀 |
| 预测类别与图片完全不符、置信度却很高 | 类别顺序错位 | 从 `ckpt["class_names"]` 读取类别 |
| 首次启动卡住数十秒 | 使用了预训练权重参数触发下载 | 改为 `weights=None` |
| 准确率明显低于 92.47% | 预处理不一致（尺寸、归一化、裁剪） | 按第 5 节预处理重写 |
| `UnidentifiedImageError` | 图片损坏或格式不支持 | 跳过该图或返回 400 |
| `ModuleNotFoundError: torch` | 未安装依赖 | 按第 3 节安装 |
| `PytorchStreamReader failed` | torch 版本与 checkpoint 不匹配 | 固定 torch 2.4.1 |
| ONNX 导出报 `Module onnx is not installed!` | 缺少 onnx 包 | `pip install onnx==1.17.0` |
