# 花卉识别系统

基于 ResNet50 迁移学习的五种花卉识别系统：**FastAPI + MySQL 后端 / Vue 3 前端**，支持图片、摄像头与批量识别，识别记录管理、分类统计，以及花卉图鉴、花卉百科、病害诊断、花期预测、地区推荐等科普功能。

## 模型下载（必读）

模型权重 `resnet50_finetune_model.pth`（90 MB）**不在仓库中**，请从 Release 下载：

<https://github.com/mjxg-gfk/flower-recognition/releases/download/v1.0/resnet50_finetune_model.pth>

下载后放到**项目根目录**（与 `11.serve_api_mysql.py` 同级）即可，服务启动时会自动加载；也可用环境变量 `FLOWER_MODEL` 指定其他模型路径。

## 训练数据（仅复现训练时需要）

需要重新训练时，从 Release 下载数据集 `flower-images.zip`（101 MB，718 张五类原始图片）：

<https://github.com/mjxg-gfk/flower-recognition/releases/download/v1.0/flower-images.zip>

解压后把 `flower_images/` 放到项目根目录，执行 `python 2.split_data.py` 切分成 8:1:1，再运行训练脚本即可；只做识别演示则无需下载。

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 下载模型（见上一节）并放到项目根目录
#    resnet50_finetune_model.pth

# 3. 启动服务（需本机 MySQL，默认 root/123456，库表自动创建）
python 11.serve_api_mysql.py

# 4. 浏览器打开
#    http://127.0.0.1:8000
```

默认账号：`admin / 123456`（管理员）、`user / 123456`（普通用户）。

MySQL 密码不同时先设置环境变量：`set MYSQL_PASSWORD=你的密码`（或直接给 `DB_URL`）。

## 其他运行方式

| 方式 | 命令 | 说明 |
|---|---|---|
| 桌面分类器 | `python 4.classifier_ui.py` | 图形界面选图识别，不需要数据库 |
| 摄像头分类器 | `python 5.classifier_camera_ui.py` | 打开摄像头实时识别 |
| 纯接口服务 | `python 8.serve_api.py` | 无需 MySQL，接口文档见 `/docs` |
| 一键启动自检 | `python 10.api_all_in_one.py` | 启动服务并跑一遍接口测试 |

## 训练流程

```bash
python 1.download_data.py        # 下载数据集
python 2.split_data.py           # 划分训练/验证/测试集
python 3c.train_resnet50_finetune.py   # ResNet50 迁移学习（最终模型）
python 6.distillation_cnn.py     # 知识蒸馏（可选，压缩模型）
```

## 目录结构

```
├── 1.download_data.py ~ 11.serve_api_mysql.py   # 训练 / 推理 / 服务脚本
├── frontend/                                    # Vue 3 前端源码
├── 图像分类项目开发说明文档.md                     # 完整开发说明
├── requirements.txt
└── *.spec                                       # PyInstaller 打包配置
```

前端已构建产物不随仓库分发，需要改界面时：

```bash
cd frontend
npm install
npm run build
```

## 说明文档

完整的接口说明、数据结构、实测数据见 [图像分类项目开发说明文档.md](图像分类项目开发说明文档.md)。
