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

## 自己采集数据（可选）

也可以不下载数据集，用 `1.download_data.py` 自己抓取。脚本会驱动本机 **Edge** 浏览器，从 Bing 图片搜索下载指定花卉的图片。

**1. 安装依赖**

```bash
pip install selenium requests
```

Selenium 4.6+ 会自动匹配并下载 Edge 驱动，不需要手动装驱动。

**2. 修改配置**（脚本顶部）

```python
MAX_IMAGES = 150        # 每个类别最多下载张数
MAX_SCROLLS = 10        # 向下滚动次数，抓不够就调大

CATEGORIES = {
    "gardenia": "栀子花",   # 英文文件夹名: 中文搜索关键词
    "peony": "牡丹",
    "plum": "梅花",
    "rose": "玫瑰",
    "tulip": "郁金香",
}
```

想抓别的花就加一行，例如 `"sunflower": "向日葵"`；关键词越具体越准，可加「特写」「花朵」过滤插画与全景图。

**3. 运行**

```bash
python 1.download_data.py
```

运行后会弹出 Edge 窗口自动翻页抓图，图片存到 `flower_images/<类别>/001.jpg` 这样的路径。

**注意事项**

- 脚本只负责下载，**不判断内容是否相关**，抓完需人工剔除跑题图、插画与带水印的图片
- 不要调小限速参数（`IMAGE_INTERVAL`、`SCROLL_INTERVAL`），否则容易触发反爬
- 建议先抓 30 张试水，确认关键词合理再放大到 150
- 需要能访问 `cn.bing.com`；重复运行会覆盖同编号文件
- 抓取的图片仅用于课程学习，请勿商用

**常见问题**

| 报错/现象 | 处理 |
|---|---|
| `未安装 selenium` | 执行 `pip install selenium requests` |
| 浏览器启动后立即退出 | Edge 版本过旧，更新 Edge |
| 抓到的图片不相关 | 换更具体的关键词，或每类配多个关键词分别抓 |
| 抓不够目标数量 | 增大 `MAX_SCROLLS` 或 `NO_GROWTH_LIMIT` |
| 下载失败率高 | 网络抖动，重跑即可（会覆盖重写） |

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

## 管理端与用户端

同一份页面按账号角色切换成两种界面，登录后自动进入各自的首页：

| 维度 | 管理端（admin） | 用户端（user） |
|---|---|---|
| 主题 | 深色控制台：藏青 + 金色、方格底纹、方形徽标，不显示小花与吉祥物 | 花卉主题：玫瑰粉 + 奶油底、小花装饰、昔涟吉祥物 |
| 首页 | 管理概览（账号总数、全局识别次数、平均置信度、覆盖类别、分类分布、最近活动） | 图片识别 |
| 标签 | 管理概览 / 用户管理 / 全局统计 / 全部记录 / 识别工具 / 花卉图鉴 / 花卉百科 / 账号设置 | 图片识别 / 花卉图鉴 / 花卉百科 / 花园助手 / 分类统计 / 识别记录 / 帮助 / 设置 |
| 数据范围 | `/records`、`/stats` 返回全部用户数据，可新增/删除账号 | 只能读写自己的识别记录 |
| 提示 | 顶部「管理员模式」提示条说明当前是全局数据 | 无管理入口，直接调用管理接口返回 403 |

普通用户即使手动请求 `/admin/users` 也会被后端拦截（`require_admin`），界面上的隐藏只是第一道防线。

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
