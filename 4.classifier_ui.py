# -*- coding: utf-8 -*-
"""
④ 图形界面版花卉分类器（本地图片）

依赖安装：
    pip install torch torchvision pillow

运行方式（在 flower_recognition/ 目录下）：
    python 4.classifier_ui.py

输入：
    ./flower_classification_model.pth   （由 3.train_cnn.py 训练输出）
    ./user_info.txt                     （登录账号，每行一条）

流程：
    登录窗口 → 选择花图片 → 开始预测 → 显示类别与置信度
"""
import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import torch
import torch.nn as nn
from PIL import Image, ImageTk
from torchvision import models, transforms

# ---------- 配置 ----------
MODEL_PATH = "flower_classification_model.pth"   # 训练输出，与本文件同目录
USER_INFO_PATH = "user_info.txt"                 # 登录账号文件
IMG_SIZE = 224                                   # 必须与训练时的输入尺寸一致
FALLBACK_CLASSES = ["gardenia", "peony", "plum", "rose", "tulip"]
CN_NAMES = {
    "gardenia": "栀子花",
    "peony": "牡丹",
    "plum": "梅花",
    "rose": "玫瑰",
    "tulip": "郁金香",
}

# 推理预处理必须与 3.train_cnn.py 的 val_transform 完全一致
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class FlowerResNet(nn.Module):
    """与 3.train_cnn.py 结构一致：ResNet18 冻结主干 + 线性分类头。"""

    def __init__(self, num_classes=5):
        super().__init__()
        self.backbone = models.resnet18(weights=None)   # 推理端不下载预训练权重
        for param in self.backbone.parameters():
            param.requires_grad = False
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)


def build_model(checkpoint, num_classes):
    """按 checkpoint 的 arch 字段重建网络。

    旧模型（3.train_cnn.py）没有 arch 字段，默认按 ResNet18 处理；
    3b/3c 保存的 checkpoint 带 arch='resnet50'，对应裸 ResNet50（无 backbone. 前缀）。
    """
    arch = checkpoint.get("arch", "resnet18")
    if arch == "resnet50":
        model = models.resnet50(weights=None)          # 推理端不下载预训练权重
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        model = FlowerResNet(num_classes=num_classes)
    return model


def load_user_info(path=USER_INFO_PATH):
    """读取账号文件，兼容 `user:pass`、`user / pass`、`user pass` 三种写法。

    用户名忽略大小写，密码区分大小写并去掉首尾空格；无分隔符的行直接跳过。
    """
    users = {}
    if not os.path.exists(path):
        return users
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if ":" in line:
                parts = line.split(":", 1)
            elif "/" in line:
                parts = line.split("/", 1)
            else:
                parts = line.split()
            if len(parts) != 2:
                continue
            users[parts[0].strip().lower()] = parts[1].strip()
    return users


def load_model(model_path=MODEL_PATH):
    """加载指定 checkpoint；模型缺失或损坏时返回 None，保证界面仍可运行。"""
    if not os.path.exists(model_path):
        messagebox.showwarning("提示", f"未找到模型文件：{model_path}\n仍可运行界面，但无法预测")
        return None, torch.device("cpu"), FALLBACK_CLASSES

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        checkpoint = torch.load(model_path, map_location=device)
        class_names = checkpoint.get("class_names", FALLBACK_CLASSES)
        model = build_model(checkpoint, num_classes=len(class_names))
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        model.eval()
        return model, device, class_names
    except Exception as e:
        messagebox.showerror("错误", f"模型加载失败：{e}")
        return None, device, FALLBACK_CLASSES


def list_model_files():
    """扫描当前目录下的 .pth，供界面下拉框切换模型。"""
    files = [f for f in os.listdir(".") if f.lower().endswith(".pth")]
    return sorted(files)


MODEL_LABELS = (
    ("distilled", "蒸馏学生 · ResNet18（93.84%）"),
    ("clean97", "ResNet50 · 微调 · 干净数据（97.95%）"),
    ("scratch", "ResNet50 · 从零训练（63.01%）"),
    ("finetune", "ResNet50 · 微调 · 摄像头增强（97.95%）"),
    ("bak", "ResNet18 · 备份"),
    ("resnet18", "ResNet18 · 原版（92.47%）"),
)


def model_display_name(filename):
    """把权重文件名翻译成中文下拉项；无法识别时原样显示文件名。"""
    name = filename.lower()
    for key, label in MODEL_LABELS:
        if key in name:
            return label
    if name == MODEL_PATH.lower():
        return "主模型（默认）"
    return filename


def model_display_map():
    """中文名 → 文件名。"""
    return {model_display_name(f): f for f in list_model_files()}


def predict_image(model, device, image_path, class_names):
    """单张图片推理，返回 (类别名, 置信度百分比)。"""
    image = Image.open(image_path).convert("RGB")          # 统一转 RGB，兼容 PNG / 灰度
    img_tensor = transform(image).unsqueeze(0).to(device)  # 增加 batch 维度 [1,3,224,224]
    with torch.no_grad():
        outputs = model(img_tensor)
        prob = torch.softmax(outputs, dim=1)               # logits → 概率
        confidence, pred_idx = torch.max(prob, 1)
    return class_names[pred_idx.item()], round(confidence.item() * 100, 2)


class FlowerClassifierUI:
    """主界面：选图 → 预测 → 显示类别与置信度。"""

    def __init__(self, root, username):
        self.root = root
        self.username = username
        self.model_path = MODEL_PATH
        self.model, self.device, self.class_names = load_model(self.model_path)
        self.current_image = None
        self._build_ui()

    def _build_ui(self):
        self.root.title("花卉图像分类系统")
        self.root.geometry("640x660")
        self.root.resizable(False, False)

        tk.Label(self.root, text=f"当前用户：{self.username}", fg="#666").pack(pady=(10, 0))

        model_bar = tk.Frame(self.root)
        model_bar.pack(pady=(6, 0))
        tk.Label(model_bar, text="模型：").pack(side=tk.LEFT)
        self.model_display = model_display_map()
        self.model_display.setdefault(model_display_name(self.model_path), self.model_path)
        self.model_var = tk.StringVar(value=model_display_name(self.model_path))
        self.model_combo = ttk.Combobox(model_bar, textvariable=self.model_var,
                                        state="readonly", width=44,
                                        values=list(self.model_display.keys()))
        self.model_combo.pack(side=tk.LEFT)
        self.model_combo.bind("<<ComboboxSelected>>", self.switch_model)

        # 图片显示区：固定尺寸，避免大图把下方控件挤出窗口
        self.image_frame = tk.Frame(self.root, width=520, height=300, bg="#f0f0f0")
        self.image_frame.pack(pady=5, padx=40)
        self.image_frame.pack_propagate(False)
        self.image_label = tk.Label(self.image_frame, text="尚未选择图片", bg="#f0f0f0")
        self.image_label.pack(expand=True)

        button_bar = tk.Frame(self.root)
        button_bar.pack(pady=8)

        self.select_button = tk.Button(button_bar, text="选择花图片", width=14,
                                       command=self.select_image)
        self.select_button.pack(side=tk.LEFT, padx=8)

        # 未选图前预测按钮不可用
        self.predict_button = tk.Button(button_bar, text="开始预测", width=14,
                                        state=tk.DISABLED, command=self.predict)
        self.predict_button.pack(side=tk.LEFT, padx=8)

        tk.Button(button_bar, text="退出", width=10, command=self.root.destroy).pack(
            side=tk.LEFT, padx=8)

        self.result_label = tk.Label(self.root, text="", wraplength=500, justify=tk.CENTER,
                                     font=("Microsoft YaHei", 14))
        self.result_label.pack(pady=10)

        if self.model is None:
            self.result_label.config(text="模型未加载，无法预测（可下拉切换其他模型）", fg="#c00")

    def switch_model(self, _event=None):
        """下拉切换模型：加载失败则回退到原模型。"""
        path = self.model_display.get(self.model_var.get())
        if path is None or path == self.model_path:
            return
        model, device, class_names = load_model(path)
        if model is None:
            self.model_var.set(model_display_name(self.model_path))
            return
        self.model, self.device, self.class_names = model, device, class_names
        self.model_path = path
        self.result_label.config(text=f"已切换模型：{model_display_name(path)}", fg="#000")

    def select_image(self):
        path = filedialog.askopenfilename(
            title="选择花图片",
            filetypes=[("图片文件", "*.jpg *.jpeg *.png *.bmp"), ("所有文件", "*.*")],
        )
        if not path:
            return
        try:
            image = Image.open(path).convert("RGB")
        except Exception as e:
            messagebox.showerror("错误", f"无法打开该图片：{e}")
            return
        self.current_image = path
        image.thumbnail((500, 280))                 # 等比缩放到显示区域
        photo = ImageTk.PhotoImage(image)
        self.image_label.config(image=photo, text="")
        self.image_label.photo = photo              # ★ 不保存引用会被垃圾回收，导致空白
        self.result_label.config(text=f"已选择：{os.path.basename(path)}", fg="#000")
        self.predict_button.config(state=tk.NORMAL)

    def predict(self):
        if self.model is None:
            messagebox.showwarning("提示", "模型未加载，无法预测")
            return
        if not self.current_image:
            messagebox.showwarning("提示", "请先选择花图片！")
            return
        try:
            pred_name, confidence = predict_image(self.model, self.device,
                                                  self.current_image, self.class_names)
        except Exception as e:
            messagebox.showerror("错误", f"预测失败：{e}")
            return
        cn_name = CN_NAMES.get(pred_name, pred_name)
        self.result_label.config(
            text=f"预测结果：{pred_name}（{cn_name}）\n置信度：{confidence:.2f}%", fg="#000"
        )


def build_login_window():
    """登录窗口：校验通过后销毁本窗口，再创建主界面（避免多窗口事件循环冲突）。"""
    login = tk.Tk()
    login.title("登录 - 花卉图像分类系统")
    login.geometry("360x230")
    login.resizable(False, False)

    tk.Label(login, text="花卉图像分类系统", font=("Microsoft YaHei", 15)).pack(pady=15)

    form = tk.Frame(login)
    form.pack()
    tk.Label(form, text="用户名：").grid(row=0, column=0, pady=5, sticky=tk.E)
    entry_user = tk.Entry(form, width=20)
    entry_user.grid(row=0, column=1, pady=5)

    tk.Label(form, text="密　码：").grid(row=1, column=0, pady=5, sticky=tk.E)
    entry_pwd = tk.Entry(form, width=20, show="*")
    entry_pwd.grid(row=1, column=1, pady=5)

    def do_login(_event=None):
        users = load_user_info()
        if not users:
            messagebox.showerror("错误", f"未找到账号文件 {USER_INFO_PATH}，\n请先创建并写入「用户名:密码」。",
                                 parent=login)
            return
        username = entry_user.get().strip().lower()     # 用户名忽略大小写
        password = entry_pwd.get().strip()              # 密码去首尾空格、区分大小写
        if users.get(username) == password:
            login.destroy()
            root = tk.Tk()
            FlowerClassifierUI(root, username)
            root.mainloop()
        else:
            messagebox.showerror("登录失败", "用户名或密码错误", parent=login)

    tk.Button(login, text="登录", width=12, command=do_login).pack(pady=12)
    login.bind("<Return>", do_login)                    # 回车直接登录
    entry_user.focus_set()
    login.mainloop()


if __name__ == "__main__":
    build_login_window()
