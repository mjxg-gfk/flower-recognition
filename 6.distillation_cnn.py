# -*- coding: utf-8 -*-
"""
⑥ 知识蒸馏训练脚本（教师 → 学生）

依赖安装：
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    pip install pillow numpy tqdm

运行方式（在 flower_recognition/ 目录下）：
    python 6.distillation_cnn.py

输入：
    ./flower_classification_model.pth   教师模型（3.train_cnn.py / 3c 的输出均可）
    ./flower_images_split/train|test/   数据集

输出：
    ./distilled_flower_model.pth        蒸馏后的学生模型（含类别名与蒸馏超参）

说明：
    教师模型按 checkpoint 的 arch 字段自动选择 ResNet18 / ResNet50；
    学生模型固定为轻量的 FlowerResNet（ResNet18 冻结主干 + 线性分类头），
    这样蒸馏的实际意义是"用大模型教小模型"。
    损失函数按本项目 5.5.3 节的实现：alpha * KL(软标签) + 1.0 * CrossEntropy(硬标签)。
"""
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchvision.datasets import DatasetFolder
from tqdm import tqdm

# ---------- 配置 ----------
DATA_DIR = "flower_images_split"
TEACHER_PATH = "flower_classification_model.pth"
MODEL_PATH = "distilled_flower_model.pth"
IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 50
LEARNING_RATE = 0.001
TEMPERATURE = 2.0
ALPHA = 2.0                      # 与 5.5.3 节记录的实现保持一致（实验性超参）
NUM_WORKERS = 0
SEED = 42
VALID_EXTS = ('.jpg', '.jpeg', '.png', '.bmp')
FALLBACK_CLASSES = ["gardenia", "peony", "plum", "rose", "tulip"]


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


class FlowerResNet(nn.Module):
    """学生模型：ResNet18 冻结主干 + 线性分类头（与 3.train_cnn.py 一致）。"""

    def __init__(self, num_classes=5):
        super().__init__()
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        for param in self.backbone.parameters():
            param.requires_grad = False
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)


def build_teacher(checkpoint, num_classes):
    """教师按 arch 字段重建：旧模型是带 backbone. 前缀的 ResNet18，3b/3c 是裸 ResNet50。"""
    arch = checkpoint.get("arch", "resnet18")
    if arch == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        model = FlowerResNet(num_classes=num_classes)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model, arch


class DistillationLoss(nn.Module):
    """软标签 KL 散度（乘 T² 还原梯度尺度）+ 硬标签交叉熵。"""

    def __init__(self, temperature=2.0, alpha=2.0):
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha

    def forward(self, student_logits, teacher_logits, labels):
        soft_student = F.log_softmax(student_logits / self.temperature, dim=1)
        soft_teacher = F.softmax(teacher_logits / self.temperature, dim=1)
        soft_loss = F.kl_div(soft_student, soft_teacher, reduction='batchmean')
        soft_loss = soft_loss * (self.temperature ** 2)
        hard_loss = F.cross_entropy(student_logits, labels)
        return self.alpha * soft_loss + 1.0 * hard_loss


def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
    return correct / max(total, 1)


def train_one_epoch(student, teacher, loader, criterion, optimizer, device):
    student.train()
    for module in student.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()            # 主干冻结时 BN 保持推理模式

    total_loss, correct, total = 0.0, 0, 0
    for images, labels in tqdm(loader, desc="[Distill]", leave=False):
        images, labels = images.to(device), labels.to(device)
        with torch.no_grad():
            teacher_logits = teacher(images)     # 教师只做推理

        student_logits = student(images)
        loss = criterion(student_logits, teacher_logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        _, predicted = torch.max(student_logits, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


def main():
    train_dir = os.path.join(DATA_DIR, "train")
    test_dir = os.path.join(DATA_DIR, "test")
    if not os.path.isdir(train_dir) or not os.path.isdir(test_dir):
        print(f"未找到数据集目录 {DATA_DIR}/train 或 {DATA_DIR}/test，请先运行 2.split_data.py。")
        return
    if not os.path.exists(TEACHER_PATH):
        print(f"未找到教师模型 {TEACHER_PATH}，请先运行 3.train_cnn.py。")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用计算设备：{device}")
    set_seed(SEED)
    print(f"随机种子：{SEED}")
    print(f"蒸馏配置：T={TEMPERATURE}，alpha={ALPHA}，epochs={EPOCHS}")

    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomRotation(20),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # 教师模型的类别顺序是唯一权威，学生必须与其一致
    checkpoint = torch.load(TEACHER_PATH, map_location=device)
    class_names = checkpoint.get("class_names", FALLBACK_CLASSES)

    train_dataset, train_classes = build_dataset(train_dir, train_transform)
    test_dataset, test_classes = build_dataset(test_dir, val_transform)
    if train_classes != class_names or test_classes != class_names:
        print(f"数据集类别 {train_classes} 与教师模型类别 {class_names} 不一致，请检查数据目录。")
        return

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=NUM_WORKERS)

    teacher, arch = build_teacher(checkpoint, len(class_names))
    teacher = teacher.to(device)
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad = False

    teacher_acc = evaluate(teacher, test_loader, device)
    print(f"教师模型（{arch}）在测试集上的准确率：{teacher_acc:.4f} ({teacher_acc:.2%})")

    student = FlowerResNet(num_classes=len(class_names)).to(device)
    print(f"学生模型可训练参数：{sum(p.numel() for p in student.parameters() if p.requires_grad)}")

    criterion = DistillationLoss(temperature=TEMPERATURE, alpha=ALPHA)
    optimizer = optim.Adam([p for p in student.parameters() if p.requires_grad],
                           lr=LEARNING_RATE)

    best_acc, best_state, best_epoch = 0.0, None, 0
    for epoch in range(EPOCHS):
        train_loss, train_acc = train_one_epoch(student, teacher, train_loader,
                                                criterion, optimizer, device)
        test_acc = evaluate(student, test_loader, device)
        print(f"Epoch {epoch + 1} 总结：")
        print(f"平均训练损失：{train_loss:.4f}")
        print(f"学生模型测试准确率：{test_acc:.4f} ({test_acc:.2%})")
        print(f"教师模型基准准确率：{teacher_acc:.4f} ({teacher_acc:.2%})")

        if test_acc > best_acc:
            best_acc = test_acc
            best_epoch = epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
            print(f"✅ 最优模型已保存（测试准确率：{test_acc:.4f}）")

    if best_state is not None:
        student.load_state_dict(best_state)

    torch.save({
        "model_state_dict": student.state_dict(),
        "class_names": class_names,
        "best_test_acc": best_acc,
        "epoch": best_epoch,
        "temperature": TEMPERATURE,
        "alpha": ALPHA,
        "teacher_acc": teacher_acc,
        "epochs": EPOCHS,
    }, MODEL_PATH)
    print(f"蒸馏模型保存路径：{MODEL_PATH}")
    print(f"最终结果：学生 {best_acc:.4f} ({best_acc:.2%})，教师 {teacher_acc:.4f} ({teacher_acc:.2%})，最佳 Epoch {best_epoch}")


if __name__ == "__main__":
    main()
