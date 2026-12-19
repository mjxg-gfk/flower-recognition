# -*- coding: utf-8 -*-
"""
⑤ 图形界面版花卉分类器（支持摄像头）

依赖安装：
    pip install torch torchvision pillow opencv-python numpy

运行方式（在 flower_recognition/ 目录下）：
    python 5.classifier_camera_ui.py

输入：
    ./flower_classification_model.pth   （由 3.train_cnn.py 训练输出）
    ./user_info.txt                     （登录账号，每行一条）

流程：
    登录窗口 → 打开摄像头 / 选择本地图片 → 拍照预测 → 显示类别与置信度
"""
import os
import queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageTk
from torchvision import models, transforms

# ---------- 配置 ----------
MODEL_PATH = "flower_classification_model.pth"
USER_INFO_PATH = "user_info.txt"
IMG_SIZE = 224
CAM_WIDTH, CAM_HEIGHT = 700, 380          # 取景框尺寸（与界面一致）
CAM_CROP_RATIO = 0.75                     # 拍照预测前保留中心多少比例的短边区域
FALLBACK_CLASSES = ["gardenia", "peony", "plum", "rose", "tulip"]
CN_NAMES = {
    "gardenia": "栀子花",
    "peony": "牡丹",
    "plum": "梅花",
    "rose": "玫瑰",
    "tulip": "郁金香",
}

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class FlowerResNet(nn.Module):
    """与 3.train_cnn.py 结构一致：ResNet18 冻结主干 + 线性分类头。"""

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
    """按 checkpoint 的 arch 字段重建网络：旧模型默认 ResNet18，3b/3c 为 ResNet50。"""
    arch = checkpoint.get("arch", "resnet18")
    if arch == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        model = FlowerResNet(num_classes=num_classes)
    return model


def load_user_info(path=USER_INFO_PATH):
    """读取账号文件，兼容 `user:pass`、`user / pass`、`user pass` 三种写法。"""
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
    """加载指定 checkpoint；模型缺失或损坏时返回 None，界面仍可运行。"""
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


def center_square_crop(image, ratio=CAM_CROP_RATIO):
    """按短边从画面中心裁出正方形，避免宽幅画面被拉伸变形、背景占比过大。"""
    width, height = image.size
    side = int(min(width, height) * ratio)
    left = (width - side) // 2
    top = (height - side) // 2
    return image.crop((left, top, left + side, top + side))


def predict_pil_image(model, device, image, class_names):
    """对 PIL 图片推理，返回 (类别名, 置信度百分比)。"""
    img_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(img_tensor)
        prob = torch.softmax(outputs, dim=1)
        confidence, pred_idx = torch.max(prob, 1)
    return class_names[pred_idx.item()], round(confidence.item() * 100, 2)


def open_camera(index=0, width=CAM_WIDTH, height=CAM_HEIGHT, warmup_reads=5):
    """DSHOW 优先、MSMF 兜底；预热丢掉无效首帧，两个后端都失败才返回 None。"""
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF):
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        for _ in range(warmup_reads):
            ret, _ = cap.read()
            if ret:
                return cap
            time.sleep(0.1)
        cap.release()
    return None


class FlowerCameraUI:
    """主界面：摄像头实时预览 + 拍照预测，也保留本地图片预测。"""

    def __init__(self, root, username):
        self.root = root
        self.username = username
        self.model_path = MODEL_PATH
        self.model, self.device, self.class_names = load_model(self.model_path)

        self.cap = None
        self.is_camera_open = False
        self.frame_queue = queue.Queue(maxsize=1)   # 只保留最新一帧
        self.camera_thread = None
        self.current_frame = None                   # 原始 BGR 帧，用于拍照预测
        self.current_image = None                   # 本地图片路径

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def _build_ui(self):
        self.root.title("花卉图像分类系统 · 摄像头版")
        self.root.geometry("760x680")
        self.root.resizable(False, False)

        tk.Label(self.root, text=f"当前用户：{self.username}", fg="#666").pack(pady=(8, 0))

        model_bar = tk.Frame(self.root)
        model_bar.pack(pady=(6, 0))
        tk.Label(model_bar, text="模型：").pack(side=tk.LEFT)
        self.model_display = model_display_map()
        self.model_display.setdefault(model_display_name(self.model_path), self.model_path)
        self.model_var = tk.StringVar(value=model_display_name(self.model_path))
        self.model_combo = ttk.Combobox(model_bar, textvariable=self.model_var,
                                        state="readonly", width=52,
                                        values=list(self.model_display.keys()))
        self.model_combo.pack(side=tk.LEFT)
        self.model_combo.bind("<<ComboboxSelected>>", self.switch_model)

        # 取景区：固定尺寸，避免画面把下方控件挤出窗口
        self.display_frame = tk.Frame(self.root, width=CAM_WIDTH, height=CAM_HEIGHT, bg="#000")
        self.display_frame.pack(pady=5, padx=20)
        self.display_frame.pack_propagate(False)
        self.display_label = tk.Label(self.display_frame, text="摄像头未打开", bg="#000", fg="#fff")
        self.display_label.pack(expand=True)

        bar = tk.Frame(self.root)
        bar.pack(pady=6)

        self.open_button = tk.Button(bar, text="打开摄像头", width=12, command=self.open_camera)
        self.open_button.pack(side=tk.LEFT, padx=5)

        self.close_button = tk.Button(bar, text="关闭摄像头", width=12,
                                      state=tk.DISABLED, command=self.close_camera)
        self.close_button.pack(side=tk.LEFT, padx=5)

        self.shot_button = tk.Button(bar, text="拍照预测", width=12,
                                     state=tk.DISABLED, command=self.predict)
        self.shot_button.pack(side=tk.LEFT, padx=5)

        self.select_button = tk.Button(bar, text="选择花图片", width=12, command=self.select_image)
        self.select_button.pack(side=tk.LEFT, padx=5)

        tk.Button(bar, text="退出", width=8, command=self.on_close).pack(side=tk.LEFT, padx=5)

        self.result_label = tk.Label(self.root, text="", wraplength=700, justify=tk.CENTER,
                                     font=("Microsoft YaHei", 14))
        self.result_label.pack(pady=8)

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

    # ---------- 摄像头 ----------
    def open_camera(self):
        if self.is_camera_open:
            return
        cap = open_camera()
        if cap is None:
            messagebox.showerror("打开摄像头失败",
                                 "请检查：摄像头是否被其他程序占用、\n"
                                 "Windows 相机隐私权限是否开启，或尝试其他索引（0/1）。")
            return
        self.cap = cap
        self.is_camera_open = True
        self.open_button.config(state=tk.DISABLED)
        self.close_button.config(state=tk.NORMAL)
        self.shot_button.config(state=tk.NORMAL)
        self.result_label.config(text="请让花朵占满画面中央，再点「拍照预测」", fg="#000")

        self.camera_thread = threading.Thread(target=self._camera_loop, daemon=True)
        self.camera_thread.start()
        self.root.after(30, self._update_display)   # 约 33 FPS 刷新

    def _camera_loop(self):
        """子线程：只读帧、只操作队列，绝不碰 Tk 控件。"""
        while self.is_camera_open and self.cap:
            ret, frame = self.cap.read()
            if not ret:
                self.is_camera_open = False
                if self.cap:
                    self.cap.release()
                    self.cap = None
                self.root.after(0, self._reset_camera_ui)
                break

            self.current_frame = frame.copy()       # 原图，用于拍照预测
            small = cv2.resize(frame, (CAM_WIDTH, CAM_HEIGHT))
            try:
                self.frame_queue.put_nowait(small)
            except queue.Full:
                self.frame_queue.get_nowait()       # 丢旧帧，保证实时性
                self.frame_queue.put_nowait(small)

    def _update_display(self):
        """主线程：取帧 → BGR 转 RGB → 创建 PhotoImage 并刷新。"""
        if not self.is_camera_open:
            return
        try:
            frame = self.frame_queue.get_nowait()
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)   # OpenCV BGR → RGB
            photo = ImageTk.PhotoImage(image=Image.fromarray(img_rgb))
            self.display_label.config(image=photo, text="")
            self.display_label.photo = photo                   # ★ 必须持有引用
        except queue.Empty:
            pass
        self.root.after(30, self._update_display)

    def close_camera(self):
        if not self.is_camera_open:
            return
        self.is_camera_open = False
        if self.cap:
            self.cap.release()                      # ★ 释放，否则下次打不开
            self.cap = None
        self._reset_camera_ui()

    def _reset_camera_ui(self):
        self.current_frame = None
        self.display_label.config(image="", text="摄像头已关闭")
        self.display_label.photo = None
        self.open_button.config(state=tk.NORMAL)
        self.close_button.config(state=tk.DISABLED)
        self.shot_button.config(state=tk.DISABLED)

    # ---------- 图片与预测 ----------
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
        if self.is_camera_open:
            self.close_camera()                     # 本地图片与摄像头二选一
        image.thumbnail((CAM_WIDTH, CAM_HEIGHT))
        photo = ImageTk.PhotoImage(image)
        self.display_label.config(image=photo, text="")
        self.display_label.photo = photo
        self.result_label.config(text=f"已选择：{os.path.basename(path)}", fg="#000")

    def predict(self):
        if self.model is None:
            messagebox.showwarning("提示", "模型未加载，无法预测")
            return

        if self.is_camera_open and self.current_frame is not None:
            image = Image.fromarray(cv2.cvtColor(self.current_frame, cv2.COLOR_BGR2RGB))
            image = center_square_crop(image)      # 只取画面中心区域，去掉两侧背景
            source = "摄像头"
        elif self.current_image:
            image = Image.open(self.current_image).convert("RGB")
            source = os.path.basename(self.current_image)
        else:
            messagebox.showwarning("提示", "请先打开摄像头拍照，或选择本地图片！")
            return

        try:
            pred_name, confidence = predict_pil_image(self.model, self.device,
                                                      image, self.class_names)
        except Exception as e:
            messagebox.showerror("错误", f"预测失败：{e}")
            return

        cn_name = CN_NAMES.get(pred_name, pred_name)
        self.result_label.config(
            text=f"预测结果：{pred_name}（{cn_name}）\n置信度：{confidence:.2f}%　来源：{source}",
            fg="#000",
        )

    # ---------- 退出 ----------
    def on_close(self):
        self.is_camera_open = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self.root.destroy()


def build_login_window():
    """登录窗口：校验通过后销毁本窗口，再创建主界面。"""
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
        username = entry_user.get().strip().lower()
        password = entry_pwd.get().strip()
        if users.get(username) == password:
            login.destroy()
            root = tk.Tk()
            FlowerCameraUI(root, username)
            root.mainloop()
        else:
            messagebox.showerror("登录失败", "用户名或密码错误", parent=login)

    tk.Button(login, text="登录", width=12, command=do_login).pack(pady=12)
    login.bind("<Return>", do_login)
    entry_user.focus_set()
    login.mainloop()


if __name__ == "__main__":
    build_login_window()
