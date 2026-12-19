# -*- coding: utf-8 -*-
"""
③-c ResNet50 预训练模型微调（ImageNet 预训练权重 + 自有花卉数据）

依赖安装：
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    pip install pillow numpy matplotlib tqdm

运行方式（在 flower_recognition/ 目录下）：
    python 3c.train_resnet50_finetune.py

输入：
    ./flower_images_split/train/<类别>/ 与 ./flower_images_split/test/<类别>/

输出（全部写入当前目录）：
    ./resnet50_finetune_model.pth      训练好的模型（含类别名）
    ./resnet50_finetune_history.png    准确率 / 损失曲线
    ./prediction_resnet50_finetune_<类别>.png  测试样例预测结果

说明：
    第一次运行会联网下载 ImageNet 预训练权重（约 98 MB），之后使用本地缓存。
    微调策略：冻结 conv1~layer3，只训练 layer4 与分类头，学习率调小到 1e-4。
    数据增强额外加入颜色扰动、模糊、更小的花朵占比，用于提升摄像头实拍/拍屏幕场景的鲁棒性。
"""
import os
import random

import matplotlib
matplotlib.use('Agg')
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
DATA_DIR = "flower_images_split"
MODEL_PATH = "resnet50_finetune_model.pth"
HISTORY_PATH = "resnet50_finetune_history.png"
IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 10
LEARNING_RATE = 0.0001                    # 微调用小学习率，避免破坏预训练特征
NUM_WORKERS = 0
SEED = 42
VALID_EXTS = ('.jpg', '.jpeg', '.png', '.bmp')


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def custom_image_loader(path):
    try:
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('RGB')
    except Exception as e:
        print(f"跳过损坏/无效图片：{path} ({e})")
        return None


class FilteredDataset(Dataset):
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


def build_model(num_classes):
    """ResNet50 + ImageNet 预训练权重；冻结 conv1~layer3，只训练 layer4 和 fc。"""
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    for param in model.parameters():
        param.requires_grad = False
    for param in model.layer4.parameters():
        param.requires_grad = True
    for param in model.fc.parameters():
        param.requires_grad = True
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    # 冻结层里的 BN 保持推理模式，避免小批量统计量污染预训练参数
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            if module.weight is None or not module.weight.requires_grad:
                module.eval()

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


def predict_sample(model, class_names, device):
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
    tensor = transform(image).unsqueeze(0).to(device)
    model.eval()
    with torch.no_grad():
        prob = torch.softmax(model(tensor), dim=1)
        confidence, idx = torch.max(prob, 1)
    pred_name = class_names[idx.item()]
    print(f"预测示例：{sample_path} -> {pred_name}（置信度 {confidence.item():.4f}）")

    try:
        fig, ax = plt.subplots(figsize=(4.5, 4.5))
        ax.imshow(image)
        ax.set_title(f"Prediction: {pred_name} ({confidence.item():.2%})")
        ax.axis('off')
        plt.tight_layout()
        plt.savefig(f"prediction_resnet50_finetune_{pred_name}.png", dpi=150, bbox_inches='tight')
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
    print("训练模式：ResNet50 预训练微调（IMAGENET1K_V2，冻结 layer1~3）")

    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomRotation(20),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.55, 1.0)),   # 允许花在画面中占比更小
        transforms.ColorJitter(brightness=0.35, contrast=0.3,
                               saturation=0.3, hue=0.06),           # 模拟屏幕偏色/白平衡漂移
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.35),  # 模拟拍屏幕的模糊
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

    model = build_model(len(class_names)).to(device)
    print(f"可训练参数：{sum(p.numel() for p in model.parameters() if p.requires_grad)}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam([p for p in model.parameters() if p.requires_grad],
                           lr=LEARNING_RATE)

    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_acc, best_state, best_epoch = 0.0, None, 0

    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch + 1}/{EPOCHS}")
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, test_loader, criterion, device)

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        print(f"Train Loss: {train_loss:.4f}  Train Acc: {train_acc:.4f}  "
              f"Test Loss: {val_loss:.4f}  Test Acc: {val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"发现更优模型，已记录（准确率 {best_acc:.4f}）")

    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"\n训练完成：最佳测试准确率 {best_acc:.4f}（Epoch {best_epoch}）")

    torch.save({
        'model_state_dict': model.state_dict(),
        'class_names': class_names,
        'final_accuracy': best_acc,
        'best_epoch': best_epoch,
        'epochs': EPOCHS,
        'history': history,
        'arch': 'resnet50',
        'pretrained': True,
    }, MODEL_PATH)
    print(f"模型已保存：{MODEL_PATH}")

    plot_history(history)
    predict_sample(model, class_names, device)


if __name__ == "__main__":
    main()
