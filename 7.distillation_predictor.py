# -*- coding: utf-8 -*-
"""
⑦ 集成预测界面（教师 + 学生，支持单模型 / 集成三种模式）

依赖安装：
    pip install torch torchvision pillow opencv-python numpy

运行方式（在 flower_recognition/ 目录下）：
    python 7.distillation_predictor.py

输入：
    ./flower_classification_model.pth   教师模型（3.train_cnn.py 或 3c 的输出）
    ./distilled_flower_model.pth        学生模型（6.distillation_cnn.py 的输出）
    ./user_info.txt                     登录账号

流程：
    登录 → 自动加载两个模型并校验类别顺序 → 选择模式（教师/学生/集成）
         → 选择本地图片或打开摄像头 → 执行预测 → 显示类别、置信度与模式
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
TEACHER_MODEL_PATH = "flower_classification_model.pth"
STUDENT_MODEL_PATH = "distilled_flower_model.pth"
USER_INFO_PATH = "user_info.txt"
IMG_SIZE = 224
CAM_WIDTH, CAM_HEIGHT = 780, 400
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
    """教师/学生通用的轻量结构：ResNet18 冻结主干 + 线性分类头。"""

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
    if name == TEACHER_MODEL_PATH.lower():
        return "教师主模型（默认）"
    return filename


def model_display_map():
    """中文名 → 文件名。"""
    return {model_display_name(f): f for f in list_model_files()}


def load_single_model(model_path, device):
    """加载单个 checkpoint，返回 (model, class_names)；失败返回 (None, [])。"""
    if not os.path.exists(model_path):
        messagebox.showwarning("提示", f"未找到模型文件：{model_path}")
        return None, []
    try:
        checkpoint = torch.load(model_path, map_location=device)
        class_names = checkpoint.get("class_names", FALLBACK_CLASSES)
        model = build_model(checkpoint, num_classes=len(class_names))
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        model.eval()
        return model, class_names
    except Exception as e:
        messagebox.showerror("错误", f"模型加载失败：{model_path}\n{e}")
        return None, []


def load_ensemble_models(teacher_path, student_path):
    """加载教师 + 学生，并校验类别数/类别顺序完全一致。"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher_model, teacher_classes = load_single_model(teacher_path, device)
    student_model, student_classes = load_single_model(student_path, device)

    if teacher_model is None or student_model is None:
        return None, None, device, []
    if len(teacher_classes) != len(student_classes):
        messagebox.showerror(
            "错误",
            f"类别数不一致！教师：{len(teacher_classes)} | 学生：{len(student_classes)}",
        )
        return None, None, device, []
    if teacher_classes != student_classes:
        messagebox.showerror(
            "错误",
            f"类别顺序不一致，集成结果会错位！\n教师：{teacher_classes}\n学生：{student_classes}",
        )
        return None, None, device, []
    return teacher_model, student_model, device, teacher_classes


def to_pil_image(frame):
    """统一输入：摄像头帧（BGR ndarray）或本地图片（PIL）。"""
    if isinstance(frame, np.ndarray):
        return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    return frame.convert("RGB")


def predict_single_frame(frame, model, class_names, device):
    """单模型预测，返回 (类别名, 置信度百分比)。"""
    image = to_pil_image(frame)
    img_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(img_tensor)
        prob = torch.softmax(logits, dim=1)
        confidence, pred_idx = torch.max(prob, 1)
    return class_names[pred_idx.item()], round(confidence.item() * 100, 2)


def predict_ensemble_frame(frame, teacher_model, student_model, class_names, device):
    """集成预测：先平均 logits，再 softmax（不是平均概率）。"""
    image = to_pil_image(frame)
    img_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        teacher_logits = teacher_model(img_tensor)
        student_logits = student_model(img_tensor)
        ensemble_logits = (teacher_logits + student_logits) / 2.0
        prob = torch.softmax(ensemble_logits, dim=1)
        confidence, pred_idx = torch.max(prob, 1)
    return class_names[pred_idx.item()], round(confidence.item() * 100, 2)


def open_camera(index=0, width=CAM_WIDTH, height=CAM_HEIGHT, warmup_reads=5):
    """DSHOW 优先、MSMF 兜底；预热丢掉无效首帧。"""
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


class FlowerClassifierApp:
    """集成预测主界面：模式选择 + 本地图片 / 摄像头 + 统一预测入口。"""

    def __init__(self, root, teacher_path, student_path):
        self.root = root
        self.teacher_path = teacher_path
        self.student_path = student_path
        self.teacher_model, self.student_model, self.device, self.class_names = \
            load_ensemble_models(teacher_path, student_path)

        self.cap = None
        self.is_camera_open = False
        self.frame_queue = queue.Queue(maxsize=1)
        self.current_frame = None        # 原始 BGR 帧
        self.current_image = None        # 本地图片 PIL
        self.eval_result_queue = queue.Queue()

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def _build_ui(self):
        self.root.title("花卉图像分类系统 · 集成预测")
        self.root.geometry("840x740")
        self.root.resizable(False, False)

        tk.Label(self.root, text="花卉识别 · 教师 / 学生 / 集成", font=("Microsoft YaHei", 15)).pack(pady=8)

        # 模型选择
        model_bar = tk.Frame(self.root)
        model_bar.pack(pady=(0, 4))
        self.model_display = model_display_map()
        self.model_display.setdefault(model_display_name(self.teacher_path), self.teacher_path)
        self.model_display.setdefault(model_display_name(self.student_path), self.student_path)
        models = list(self.model_display.keys())
        tk.Label(model_bar, text="教师：").pack(side=tk.LEFT)
        self.teacher_var = tk.StringVar(value=model_display_name(self.teacher_path))
        ttk.Combobox(model_bar, textvariable=self.teacher_var, state="readonly",
                     width=30, values=models).pack(side=tk.LEFT, padx=(0, 12))
        tk.Label(model_bar, text="学生：").pack(side=tk.LEFT)
        self.student_var = tk.StringVar(value=model_display_name(self.student_path))
        ttk.Combobox(model_bar, textvariable=self.student_var, state="readonly",
                     width=30, values=models).pack(side=tk.LEFT)
        tk.Button(model_bar, text="切换", width=6, command=self.switch_models).pack(side=tk.LEFT, padx=6)

        self.display_frame = tk.Frame(self.root, width=CAM_WIDTH, height=CAM_HEIGHT, bg="#000")
        self.display_frame.pack(pady=5)
        self.display_frame.pack_propagate(False)
        self.display_label = tk.Label(self.display_frame, text="摄像头未打开 / 未选择图片",
                                      bg="#000", fg="#fff")
        self.display_label.pack(expand=True)

        # 模式选择
        mode_bar = tk.Frame(self.root)
        mode_bar.pack(pady=6)
        tk.Label(mode_bar, text="预测模式：").pack(side=tk.LEFT)
        self.mode_var = tk.StringVar(value="ensemble")
        for text, value in (("单模型 · 教师", "teacher"),
                            ("单模型 · 学生", "student"),
                            ("集成模型", "ensemble")):
            tk.Radiobutton(mode_bar, text=text, value=value, variable=self.mode_var).pack(side=tk.LEFT, padx=6)

        # 操作按钮
        btn_bar = tk.Frame(self.root)
        btn_bar.pack(pady=4)
        self.open_button = tk.Button(btn_bar, text="打开摄像头", width=11, command=self.open_camera)
        self.open_button.pack(side=tk.LEFT, padx=4)
        self.close_button = tk.Button(btn_bar, text="关闭摄像头", width=11,
                                      state=tk.DISABLED, command=self.close_camera)
        self.close_button.pack(side=tk.LEFT, padx=4)
        tk.Button(btn_bar, text="选择本地图片", width=12, command=self.select_image).pack(side=tk.LEFT, padx=4)
        tk.Button(btn_bar, text="执行预测", width=10, command=self.predict_button_click).pack(side=tk.LEFT, padx=4)
        tk.Button(btn_bar, text="退出", width=7, command=self.on_close).pack(side=tk.LEFT, padx=4)

        self.result_label = tk.Label(self.root, text="", wraplength=760, justify=tk.CENTER,
                                     font=("Microsoft YaHei", 14))
        self.result_label.pack(pady=10)

        if self.teacher_model is None or self.student_model is None:
            self.result_label.config(text="模型未就绪，无法预测（可在上方下拉切换模型）", fg="#c00")

    def switch_models(self):
        """切换教师/学生模型，重新校验类别一致性；失败则回退原组合。"""
        teacher_path = self.model_display.get(self.teacher_var.get())
        student_path = self.model_display.get(self.student_var.get())
        if teacher_path is None or student_path is None:
            return
        if teacher_path == self.teacher_path and student_path == self.student_path:
            return
        teacher, student, device, class_names = load_ensemble_models(teacher_path, student_path)
        if teacher is None or student is None:
            self.teacher_var.set(model_display_name(self.teacher_path))
            self.student_var.set(model_display_name(self.student_path))
            return
        self.teacher_model, self.student_model = teacher, student
        self.device, self.class_names = device, class_names
        self.teacher_path, self.student_path = teacher_path, student_path
        self.result_label.config(
            text=f"已切换模型：教师 {model_display_name(teacher_path)} / 学生 {model_display_name(student_path)}",
            fg="#000")

    # ---------- 摄像头 ----------
    def open_camera(self):
        if self.is_camera_open:
            return
        cap = open_camera()
        if cap is None:
            messagebox.showerror("打开摄像头失败",
                                 "请检查摄像头是否被占用、Windows 相机隐私权限是否开启。")
            return
        self.cap = cap
        self.is_camera_open = True
        self.open_button.config(state=tk.DISABLED)
        self.close_button.config(state=tk.NORMAL)
        self.result_label.config(text="请让花朵占满画面中央，再点「执行预测」", fg="#000")
        threading.Thread(target=self._camera_loop, daemon=True).start()
        self.root.after(30, self._update_display)

    def _camera_loop(self):
        """子线程：只读帧、只写队列，绝不操作 Tk 控件。"""
        while self.is_camera_open and self.cap:
            ret, frame = self.cap.read()
            if not ret:
                self.is_camera_open = False
                if self.cap:
                    self.cap.release()
                    self.cap = None
                self.root.after(0, self._reset_camera_ui)
                break
            self.current_frame = frame.copy()
            small = cv2.resize(frame, (CAM_WIDTH, CAM_HEIGHT))
            try:
                self.frame_queue.put_nowait(small)
            except queue.Full:
                self.frame_queue.get_nowait()
                self.frame_queue.put_nowait(small)

    def _update_display(self):
        if not self.is_camera_open:
            return
        try:
            frame = self.frame_queue.get_nowait()
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            photo = ImageTk.PhotoImage(image=Image.fromarray(img_rgb))
            self.display_label.config(image=photo, text="")
            self.display_label.photo = photo
        except queue.Empty:
            pass
        self.root.after(30, self._update_display)

    def close_camera(self):
        if not self.is_camera_open:
            return
        self.is_camera_open = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self._reset_camera_ui()

    def _reset_camera_ui(self):
        self.current_frame = None
        self.display_label.config(image="", text="摄像头已关闭")
        self.display_label.photo = None
        self.open_button.config(state=tk.NORMAL)
        self.close_button.config(state=tk.DISABLED)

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
        if self.is_camera_open:
            self.close_camera()
        self.current_image = image
        preview = image.copy()
        preview.thumbnail((CAM_WIDTH, CAM_HEIGHT))
        photo = ImageTk.PhotoImage(preview)
        self.display_label.config(image=photo, text="")
        self.display_label.photo = photo
        self.result_label.config(text=f"已选择：{os.path.basename(path)}", fg="#000")

    def predict_button_click(self):
        if self.teacher_model is None or self.student_model is None:
            messagebox.showwarning("提示", "模型未就绪，无法预测")
            return
        if self.is_camera_open and self.current_frame is not None:
            self._predict_with_frame(self.current_frame, "摄像头")
        elif self.current_image is not None:
            self._predict_with_frame(self.current_image, "本地图片")
        else:
            messagebox.showwarning("提示", "请先选择本地图片或打开摄像头！")

    def _predict_with_frame(self, frame, source):
        mode = self.mode_var.get()
        try:
            if mode == "teacher":
                pred_name, confidence = predict_single_frame(
                    frame, self.teacher_model, self.class_names, self.device)
                mode_text = "单模型 · 教师"
            elif mode == "student":
                pred_name, confidence = predict_single_frame(
                    frame, self.student_model, self.class_names, self.device)
                mode_text = "单模型 · 学生"
            else:
                pred_name, confidence = predict_ensemble_frame(
                    frame, self.teacher_model, self.student_model, self.class_names, self.device)
                mode_text = "集成模型"
        except Exception as e:
            messagebox.showerror("错误", f"预测失败：{e}")
            return

        cn_name = CN_NAMES.get(pred_name, pred_name)
        self.result_label.config(
            text=f"预测结果：{pred_name}（{cn_name}）\n"
                 f"置信度：{confidence:.2f}%　模式：{mode_text}　来源：{source}",
            fg="#000",
        )

    # ---------- 集成准确率评估（预留，可自行接按钮） ----------
    def eval_ensemble_accuracy(self):
        threading.Thread(target=self._eval_worker, daemon=True).start()
        self.root.after(100, self._poll_eval_result)

    def _eval_worker(self):
        test_root = os.path.join("flower_images_split", "test")
        if not os.path.isdir(test_root):
            self.eval_result_queue.put("未找到测试集目录 flower_images_split/test")
            return
        correct = {"teacher": 0, "student": 0, "ensemble": 0}
        total = 0
        with torch.no_grad():
            for name in self.class_names:
                folder = os.path.join(test_root, name)
                if not os.path.isdir(folder):
                    continue
                for f in sorted(os.listdir(folder)):
                    if not f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                        continue
                    image = Image.open(os.path.join(folder, f)).convert("RGB")
                    tensor = transform(image).unsqueeze(0).to(self.device)
                    t_logits = self.teacher_model(tensor)
                    s_logits = self.student_model(tensor)
                    e_logits = (t_logits + s_logits) / 2.0
                    correct["teacher"] += int(torch.argmax(t_logits, 1).item() == self.class_names.index(name))
                    correct["student"] += int(torch.argmax(s_logits, 1).item() == self.class_names.index(name))
                    correct["ensemble"] += int(torch.argmax(e_logits, 1).item() == self.class_names.index(name))
                    total += 1
        if total == 0:
            self.eval_result_queue.put("测试集为空，无法评估")
            return
        msg = (f"教师：{correct['teacher']}/{total}（{correct['teacher'] / total:.2%}）\n"
               f"学生：{correct['student']}/{total}（{correct['student'] / total:.2%}）\n"
               f"集成：{correct['ensemble']}/{total}（{correct['ensemble'] / total:.2%}）")
        self.eval_result_queue.put(msg)

    def _poll_eval_result(self):
        try:
            msg = self.eval_result_queue.get_nowait()
            messagebox.showinfo("集成准确率评估", msg, parent=self.root)
        except queue.Empty:
            self.root.after(100, self._poll_eval_result)

    # ---------- 退出 ----------
    def on_close(self):
        self.is_camera_open = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self.root.destroy()


def build_login_window():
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
            messagebox.showerror("错误", f"未找到账号文件 {USER_INFO_PATH}，请先创建。", parent=login)
            return
        username = entry_user.get().strip().lower()
        password = entry_pwd.get().strip()
        if users.get(username) == password:
            login.destroy()
            root = tk.Tk()
            FlowerClassifierApp(root, TEACHER_MODEL_PATH, STUDENT_MODEL_PATH)
            root.mainloop()
        else:
            messagebox.showerror("登录失败", "用户名或密码错误", parent=login)

    tk.Button(login, text="登录", width=12, command=do_login).pack(pady=12)
    login.bind("<Return>", do_login)
    entry_user.focus_set()
    login.mainloop()


if __name__ == "__main__":
    build_login_window()
