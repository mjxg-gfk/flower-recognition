# -*- coding: utf-8 -*-
"""
③ CNN 模型训练与评估脚本

依赖安装：
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    pip install pillow numpy matplotlib tqdm

运行方式（在 flower_recognition/ 目录下）：
    python 3.train_cnn.py

输入：
    ./flower_images_split/train/<类别>/ 与 ./flower_images_split/test/<类别>/

输出（全部写入当前目录，不新建文件夹）：
    ./flower_classification_model.pth   训练好的模型（含类别名）
    ./training_history.png              准确率 / 损失曲线
    ./prediction_<类别>.png             测试样例预测结果
"""
import copy
import os
import random

import matplotlib
matplotlib.use('Agg')                    # 无 GUI 环境只画图到文件，不弹窗
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchvision.datasets import DatasetFolder
from tqdm import tqdm

# ---------- 配置 ----------
DATA_DIR = "flower_images_split"          # 划分后的数据目录（train/ test/）
MODEL_PATH = "flower_classification_model.pth"   # 模型文件（当前目录）
HISTORY_PATH = "training_history.png"     # 训练曲线图片
IMG_SIZE = 224                            # 输入图片尺寸（与 ResNet 预训练一致）
BATCH_SIZE = 16
EPOCHS = 15
LEARNING_RATE = 0.001
NUM_WORKERS = 0                           # Windows 下必须为 0，不要改
SEED = 42                                 # 固定随机种子，保证多次训练结果可复现
VALID_EXTS = ('.jpg', '.jpeg', '.png', '.bmp')


def set_seed(seed):
    """固定 Python / NumPy / PyTorch 的随机种子。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def custom_image_loader(path):
    """按二进制流读图并强制转 RGB，灰度图/带透明通道的图也能正常参与训练。"""
    try:
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('RGB')
    except Exception as e:
        print(f"跳过损坏/无效图片：{path} ({e})")
        return None


class FilteredDataset(Dataset):
    """只保留能正常解码的样本，避免个别坏图中断整个训练。"""

    def __init__(self, samples, targets, transform=None):
        self.samples = samples
        self.targets = targets
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img = self.samples[idx]
        if self.transform is not None:
            img = self.transform(img)
        return img, self.targets[idx]


def build_dataset(root, transform):
    """扫描类别文件夹 -> 读取并校验图片 -> 过滤无效样本 -> 返回数据集与类别名。"""
    raw = DatasetFolder(root=root, loader=custom_image_loader,
                        extensions=VALID_EXTS, transform=None)
    valid_samples, valid_targets = [], []
    for idx in range(len(raw)):
        sample, target = raw[idx]
        if sample is not None:
            valid_samples.append(sample)
            valid_targets.append(target)
    print(f"{root}：共 {len(raw)} 张，有效 {len(valid_samples)} 张")
    return FilteredDataset(valid_samples, valid_targets, transform), raw.classes


class FlowerResNet(nn.Module):
    """基于 ImageNet 预训练 ResNet18 的迁移学习模型：冻结主干，只训练分类头。"""

    def __init__(self, num_classes=5):
        super().__init__()
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        for param in self.backbone.parameters():
            param.requires_grad = False          # 冻结卷积主干，避免小数据集上破坏预训练特征
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, num_classes)   # 只替换并训练分类头

    def forward(self, x):
        return self.backbone(x)


def train_one_epoch(model, loader, criterion, optimizer, device):
    """训练一个 epoch，损失按样本数加权求平均。"""
    model.train()
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()            # 主干冻结时 BN 保持推理模式，避免统计量被小批量带偏
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in tqdm(loader, desc="[Train]", leave=False):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


def evaluate(model, loader, criterion, device):
    """在测试集上评估，不计算梯度。"""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total


def plot_history(history):
    """左图准确率、右图损失；无 GUI 环境下直接保存为文件。"""
    try:
        epochs = np.arange(1, len(history['train_loss']) + 1)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

        axes[0].plot(epochs, history['train_acc'], 'o-', label='Train Acc')
        axes[0].plot(epochs, history['val_acc'], 's-', label='Test Acc')
        axes[0].set_title('Accuracy')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy')
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        axes[1].plot(epochs, history['train_loss'], 'o-', label='Train Loss')
        axes[1].plot(epochs, history['val_loss'], 's-', label='Test Loss')
        axes[1].set_title('Loss')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(HISTORY_PATH, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"训练曲线已保存：{HISTORY_PATH}")
    except Exception as e:
        print(f"训练曲线保存失败：{e}")
        for i in range(len(history['train_loss'])):
            print(f"Epoch {i + 1}: train_loss={history['train_loss'][i]:.4f} "
                  f"train_acc={history['train_acc'][i]:.4f} "
                  f"val_loss={history['val_loss'][i]:.4f} "
                  f"val_acc={history['val_acc'][i]:.4f}")


def predict_sample(model, class_names, device):
    """从测试集中取一张图片预测，结果保存为 prediction_<类别>.png。"""
    test_root = os.path.join(DATA_DIR, "test")
    sample_path = None
    for category in sorted(os.listdir(test_root)):
        category_dir = os.path.join(test_root, category)
        if not os.path.isdir(category_dir):
            continue
        for name in sorted(os.listdir(category_dir)):
            if os.path.splitext(name)[1].lower() in VALID_EXTS:
                sample_path = os.path.join(category_dir, name)
                break
        if sample_path:
            break
    if sample_path is None:
        print("测试集中没有可用图片，跳过预测示例。")
        return

    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    image = Image.open(sample_path).convert('RGB')
    tensor = transform(image).unsqueeze(0).to(device)   # 单张图也要凑成 batch
    model.eval()
    with torch.no_grad():
        outputs = model(tensor)
        prob = torch.softmax(outputs, dim=1)
        confidence, idx = torch.max(prob, 1)
    pred_name = class_names[idx.item()]
    print(f"预测示例：{sample_path} -> {pred_name}（置信度 {confidence.item():.4f}）")

    try:
        fig, ax = plt.subplots(figsize=(4.5, 4.5))
        ax.imshow(image)
        ax.set_title(f"Prediction: {pred_name} ({confidence.item():.2%})")
        ax.axis('off')
        plt.tight_layout()
        plt.savefig(f"prediction_{pred_name}.png", dpi=150, bbox_inches='tight')
        plt.close()
    except Exception as e:
        print(f"预测示例图保存失败：{e}")


def main():
    train_dir = os.path.join(DATA_DIR, "train")
    test_dir = os.path.join(DATA_DIR, "test")
    if not os.path.isdir(train_dir) or not os.path.isdir(test_dir):
        print(f"未找到数据集目录 {DATA_DIR}/train 或 {DATA_DIR}/test，请先运行 2.split_data.py。")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用计算设备：{device}")
    set_seed(SEED)
    print(f"随机种子：{SEED}")

    # 训练集做数据增强；测试集只做缩放和标准化，保证评估结果可复现
    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomRotation(20),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dataset, class_names = build_dataset(train_dir, train_transform)
    test_dataset, test_classes = build_dataset(test_dir, val_transform)
    if class_names != test_classes:
        print(f"训练集与测试集类别不一致：{class_names} vs {test_classes}")
        return
    if len(train_dataset) == 0 or len(test_dataset) == 0:
        print("数据集中没有有效图片，无法训练。")
        return

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=NUM_WORKERS)

    model = FlowerResNet(num_classes=len(class_names)).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"可训练参数：{trainable}")
    print("模型结构：")
    print(model)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_acc, best_epoch, best_state = 0.0, 0, None
    print("开始训练模型...")
    for epoch in range(EPOCHS):
        print(f"Epoch {epoch + 1}/{EPOCHS}")
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, test_loader, criterion, device)

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        print(f"Epoch {epoch + 1} 总结：")
        print(f"训练损失: {train_loss:.4f} | 训练准确率: {train_acc:.4f}")
        print(f"测试损失: {val_loss:.4f} | 测试准确率: {val_acc:.4f}")

        if val_acc > best_acc:
            best_acc, best_epoch = val_acc, epoch + 1
            best_state = copy.deepcopy(model.state_dict())
            print(f"发现更优模型：Epoch {best_epoch}，测试准确率 {best_acc:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"已加载最佳模型：Epoch {best_epoch}（测试准确率 {best_acc:.4f}）")

    final_loss, final_acc = evaluate(model, test_loader, criterion, device)
    correct = int(round(final_acc * len(test_dataset)))
    print(f"测试集最终准确率：{final_acc:.4f} ({correct}/{len(test_dataset)})")

    plot_history(history)
    predict_sample(model, class_names, device)

    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'class_names': class_names,      # 类别名必须随模型一起保存，否则推理时索引对不上
        'final_accuracy': final_acc,     # 加载最佳权重后在测试集上的准确率
        'best_epoch': best_epoch,
        'epochs': EPOCHS,
        'history': history,
    }, MODEL_PATH)
    print(f"模型已保存：{MODEL_PATH}")


if __name__ == "__main__":
    main()
