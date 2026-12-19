# -*- coding: utf-8 -*-
"""
⑪ 花卉识别 HTTP 服务（FastAPI + MySQL 持久化 + 登录/角色）

在 10.api_all_in_one.py 的基础上，把每次识别结果写入 MySQL，并提供查询/统计接口。
新增登录与角色：管理员（admin）看全部记录、可删除任意记录、可管理用户；
普通用户（user）只能看到并删除自己的记录。

依赖安装：
    pip install fastapi uvicorn python-multipart sqlalchemy pymysql

运行方式（在 flower_recognition/ 目录下）：
    python 11.serve_api_mysql.py

接口：
    GET  /health                 健康检查（含数据库信息）
    POST /auth/login             登录，返回 Bearer 令牌
    GET  /auth/me                当前登录用户
    POST /predict                上传图片识别（需登录），原图留存并写入 MySQL
    POST /predict/batch          批量识别（一次最多 10 张）
    GET  /records?limit=20       识别记录：管理员看全部，用户看自己
    GET  /records/export         导出记录为 CSV（带 BOM）
    DELETE /records/{id}         删除记录：管理员任意，用户仅自己的
    POST /records/batch-delete   批量删除（body: {"ids":[...]}）
    POST /records/clear          清空记录：管理员清全库并重置自增 ID，用户清自己的
    GET  /stats                  按类别统计：管理员全局，用户仅自己
    POST /auth/password          修改自己的密码
    GET  /flowers                花卉图鉴列表（5 类简述）
    GET  /flowers/{cls}          花卉详情（学名/科属/花期/产地/花语/毒性）
    GET  /encyclopedia           花卉百科检索（季节/分类/关键词，25 种）
    GET  /encyclopedia/{cls}     百科详情（资料 + 养护指导 + 易混淆花种）
    GET  /encyclopedia/compare   相似花种对比（classes=a,b，2~4 种）
    GET  /diseases               花卉病害诊断（症状关键词 → 病因/处理/预防）
    GET  /bloom                  花期预测（品种基准花期 + 地区修正）
    GET  /regions                地区花卉推荐（7 大地区本地常见花卉）
    GET  /admin/users            用户列表（仅管理员）
    POST /admin/users            新增用户（仅管理员）
    POST /admin/users/{id}/password  管理员重置他人密码
    DELETE /admin/users/{id}     删除用户（仅管理员）
    GET  /uploads/...            留存的识别原图
    GET  /docs                   自动生成的接口文档

默认账号（首次启动自动创建）：
    admin / 123456   管理员
    user  / 123456   普通用户

数据库：
    默认连接 mysql+pymysql://root:123456@127.0.0.1:3306/flower_db
    可用环境变量覆盖：MYSQL_HOST / MYSQL_PORT / MYSQL_USER / MYSQL_PASSWORD / MYSQL_DB
    或直接给完整连接串：DB_URL
    启动时自动创建 flower_db 库、users / predictions 表，无需手动建表。
"""
import base64
import csv
import hashlib
import hmac
import io
import json
import os
import sys
import time
from typing import List, Optional

import pymysql
import torch
import torch.nn as nn
import uvicorn
from fastapi import Depends, FastAPI, File, Header, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel
from sqlalchemy import Column, DateTime, Float, Integer, String, create_engine, func, text
from sqlalchemy.orm import Session, declarative_base, sessionmaker
from torchvision import models, transforms

# Windows 控制台/重定向时统一用 UTF-8 输出
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

# ---------- 配置 ----------
IMG_SIZE = 224
FALLBACK_CLASSES = ["gardenia", "peony", "plum", "rose", "tulip"]
CN_NAMES = {
    "gardenia": "栀子花",
    "peony": "牡丹",
    "plum": "梅花",
    "rose": "玫瑰",
    "tulip": "郁金香",
}

# ---------- 花卉资料库（详情查询用，纯静态资料，不入库） ----------
FLOWER_INFO = {
    "gardenia": {
        "class": "gardenia",
        "name_cn": "栀子花",
        "scientific_name": "Gardenia jasminoides J.Ellis",
        "family": "茜草科 Rubiaceae",
        "genus": "栀子属 Gardenia",
        "blooming": "5—7 月",
        "origin": "中国长江以南各省区，日本、越南等地亦有分布",
        "flower_language": "喜悦、永恒的爱、纯洁",
        "toxicity_level": "safe",
        "toxicity": "无毒",
        "toxicity_note": "花、果可入药或提取黄色染料，但脾胃虚寒者不宜多用，不建议自行大量食用。",
        "description": "常绿灌木，叶对生、革质有光泽；花单生枝顶，初开洁白、后转乳黄，香气浓郁，是南方夏季代表性香花。",
        "care": {
            "light": "喜光但忌夏季强光暴晒；宜放南向窗台或半阴处，每天 4~6 小时散射光，光照不足花少。",
            "water": "喜湿润，见干见湿：土表发白再浇透；夏季每天 1 次、冬季控水，常向叶面喷水增湿，忌积水烂根。",
            "soil": "喜酸性土壤（pH 5~6）：腐叶土 + 泥炭 + 河沙按 2:1:1 配制；忌碱性土与长期浇硬水。",
            "temperature": "生长适温 18~25℃，冬季不低于 5℃，忌霜冻；北方冬季需入室保暖。",
            "tips": "北方水质偏碱易黄叶，每月浇 1 次稀释的硫酸亚铁水补酸；花期前追磷钾肥、少施氮肥。",
        },
    },
    "peony": {
        "class": "peony",
        "name_cn": "牡丹",
        "scientific_name": "Paeonia suffruticosa Andrews",
        "family": "芍药科 Paeoniaceae",
        "genus": "芍药属 Paeonia",
        "blooming": "4—5 月",
        "origin": "中国（洛阳、菏泽为著名栽培中心），已有 1500 余年栽培史",
        "flower_language": "富贵、圆满、雍容华贵",
        "toxicity_level": "caution",
        "toxicity": "微毒",
        "toxicity_note": "根皮（丹皮）入药，性寒，孕妇及经期女性慎用；花与叶不可当蔬菜食用。",
        "description": "落叶灌木，花大色艳，有单瓣、重瓣等花型，被誉为「花中之王」，是中国传统名花与国画常见题材。",
        "care": {
            "light": "喜阳光充足，每天 6 小时以上直射光；地栽选向阳高燥处，夏季午后可适当遮阴。",
            "water": "怕涝耐旱，宁干勿湿；盆栽土表发白再浇，雨季注意排水，地栽基本靠雨水。",
            "soil": "喜疏松深厚、排水良好的中性或微碱性沙壤土；盆栽用园土 + 腐叶土 + 粗沙按 2:1:1 配制。",
            "temperature": "耐寒，可耐 -20℃ 低温；但怕夏季高温高湿。需要冬季低温（0~5℃ 约 1 个月）春化才能开花。",
            "tips": "秋季是栽植与分株的最佳季节（「春分栽牡丹，到老不开花」）；花后及时剪残花，入冬培土防寒。",
        },
    },
    "plum": {
        "class": "plum",
        "name_cn": "梅花",
        "scientific_name": "Prunus mume Siebold & Zucc.",
        "family": "蔷薇科 Rosaceae",
        "genus": "李属 Prunus（杏属 Armeniaca）",
        "blooming": "1—3 月（南方早至 12 月）",
        "origin": "中国西南及长江流域，日本、朝鲜半岛有引种",
        "flower_language": "坚强、高洁、坚韧不拔",
        "toxicity_level": "caution",
        "toxicity": "无毒（核仁需注意）",
        "toxicity_note": "果实可制乌梅、花可泡茶；但种子（核仁）含苦杏仁苷，不可生食，需专业炮制。",
        "description": "落叶小乔木，先花后叶，花瓣五枚、清香；耐寒，常在冬末春初开放，与兰、竹、菊并称「四君子」。",
        "care": {
            "light": "喜阳光充足，每天 6 小时以上直射光；光照不足花芽分化差、开花少。",
            "water": "忌积水，见干见湿；6 月花芽分化期适当控水，冬季偏干，雨季注意排水。",
            "soil": "喜疏松肥沃、排水良好的微酸性至中性土；盆栽每 2 年换一次土，加少量腐熟有机肥。",
            "temperature": "耐寒性强，可耐 -10℃ 以下低温；花蕾期保持 0~5℃ 可明显延长花期。",
            "tips": "花后及时修剪：花枝基部保留 2~3 芽短截；6 月控水控肥促花芽分化；注意通风，防蚜虫与炭疽病。",
        },
    },
    "rose": {
        "class": "rose",
        "name_cn": "玫瑰",
        "scientific_name": "Rosa rugosa Thunb.",
        "family": "蔷薇科 Rosaceae",
        "genus": "蔷薇属 Rosa",
        "blooming": "5—6 月（温室栽培可全年）",
        "origin": "中国华北、朝鲜半岛、日本；中国山东平阴为著名产区",
        "flower_language": "爱情、美丽、热恋",
        "toxicity_level": "safe",
        "toxicity": "无毒",
        "toxicity_note": "花瓣可制玫瑰酱、花茶与精油；但花店观赏月季常喷保鲜剂/农药，不建议直接食用。",
        "description": "落叶灌木，茎密生皮刺，叶面皱缩；花紫红至白色，浓香，是提取玫瑰精油与制作花茶的主要种类。",
        "care": {
            "light": "喜光，每天至少 6 小时直射光，光照越足花越香、越勤花。",
            "water": "见干见湿，土表发白再浇透；夏季早晚浇、冬季控水，忌盆内积水。",
            "soil": "喜疏松肥沃、排水良好的微酸性至中性土：园土 + 腐熟有机肥 + 河沙按 2:1:1 配制。",
            "temperature": "适温 15~26℃，可耐 -20℃ 低温；夏季高温进入半休眠，注意遮阴通风。",
            "tips": "萌芽期与花后及时修剪、摘除残花；早春施有机肥、花前追磷钾肥；注意防治白粉病与红蜘蛛。",
        },
    },
    "tulip": {
        "class": "tulip",
        "name_cn": "郁金香",
        "scientific_name": "Tulipa gesneriana L.",
        "family": "百合科 Liliaceae",
        "genus": "郁金香属 Tulipa",
        "blooming": "3—5 月",
        "origin": "中亚与土耳其一带，中国新疆有野生郁金香分布",
        "flower_language": "爱的告白、博爱、体贴",
        "toxicity_level": "toxic",
        "toxicity": "有毒",
        "toxicity_note": "鳞茎含秋水仙碱，误食会引起呕吐、腹泻；汁液接触可致皮肤过敏，避免放入卧室或让儿童、宠物接触。",
        "description": "多年生球根花卉，叶 2—4 枚、灰绿色；花单生茎顶，杯状，色彩丰富，是春季花海与切花的主力。",
        "care": {
            "light": "喜光，生长期需充足光照；开花后适当遮阴可延长花期。",
            "water": "球根怕涝，盆土微润即可，见干见湿；种球期保持微湿促生根，忌积水烂球。",
            "soil": "喜疏松肥沃、排水良好的沙壤土；盆栽用泥炭 + 珍珠岩 + 少量园土配制。",
            "temperature": "种球需 5℃ 以下低温处理（约 45~60 天）才能开花；生长适温 8~20℃。",
            "tips": "鳞茎有毒，栽种处理时戴手套，摆放远离儿童与宠物；花后剪花留叶养球，叶片枯黄后起球干燥贮藏。",
        },
    },
}

# ---------- 花卉百科资料库（图鉴 5 类 + 扩增 20 种，共 25 种） ----------
# 在图鉴资料的基础上，每朵花补充 4 个百科字段：
#   seasons     开放季节（["春","夏","秋","冬"] 之一或多个，按花期月份标注）
#   category    通俗分类（木本花卉 / 草本花卉 / 水生花卉）
#   confusable  易混淆花种（class 列表，用于"相似花种对比"）
#   contrast    与易混淆花种的区分要点（科普文案，对比界面直接展示）
ENCYCLOPEDIA = {key: dict(info) for key, info in FLOWER_INFO.items()}

ENCYCLOPEDIA["gardenia"].update({
    "seasons": ["春", "夏"], "category": "木本花卉",
    "confusable": ["jasmine"],
    "contrast": "栀子花花朵大（6~8 cm）、单生枝顶、直立灌木；茉莉花小（2~3 cm）、多朵成簇、常呈藤状生长。两者同为白色香花，闻香看株形即可区分。",
})
ENCYCLOPEDIA["peony"].update({
    "seasons": ["春"], "category": "木本花卉",
    "confusable": ["herbaceous_peony"],
    "contrast": "牡丹是木本，冬天留木质枝干过冬；芍药是草本，冬天地上部分枯死、来年从根再发。牡丹先开（4 月中下旬）、芍药后开（5 月上中旬），民间有「谷雨三朝看牡丹，立夏三朝看芍药」之说。",
})
ENCYCLOPEDIA["plum"].update({
    "seasons": ["冬", "春"], "category": "木本花卉",
    "confusable": ["peach_blossom", "sakura", "apricot_blossom"],
    "contrast": "梅花开得最早（1—3 月），先花后叶、花几乎无梗贴枝、香气浓郁；桃花花叶同放、花近无梗单生；樱花花梗细长、花瓣先端有缺刻；杏花花萼深红、开后反折。",
})
ENCYCLOPEDIA["rose"].update({
    "seasons": ["春", "夏"], "category": "木本花卉",
    "confusable": ["chinese_rose", "rugosa"],
    "contrast": "玫瑰茎刺细密、叶面皱缩、一年只开一季且香气浓，多用于提炼精油与食用；月季刺大而疏、叶片光滑、月月开花，是花店「玫瑰」的真身；蔷薇花小（2~3 cm）多朵成簇、常攀援成藤。",
})
ENCYCLOPEDIA["tulip"].update({
    "seasons": ["春"], "category": "草本花卉",
    "confusable": ["lily"],
    "contrast": "郁金香春季开花、花杯状单生茎顶、叶片灰绿宽大；百合夏季开花、花被 6 裂常反卷、香味浓。两者都是鳞茎（球根）花卉，但花期与花形差别明显。",
})

ENCYCLOPEDIA["chinese_rose"] = {
    "class": "chinese_rose",
    "name_cn": "月季",
    "scientific_name": "Rosa chinensis Jacq.",
    "family": "蔷薇科 Rosaceae",
    "genus": "蔷薇属 Rosa",
    "blooming": "4—11 月（月月开花）",
    "seasons": ["春", "夏", "秋"],
    "category": "木本花卉",
    "origin": "原产中国，被誉为「花中皇后」，现代月季品种已逾万种",
    "flower_language": "幸福、光荣、美艳常新",
    "toxicity_level": "safe",
    "toxicity": "无毒",
    "toxicity_note": "花可作茶饮或入菜；但花店切花常喷保鲜剂、农药，不建议直接食用。",
    "description": "常绿或半常绿灌木，皮刺大而疏；花单生或数朵聚生，四季不断开放，是现代切花「玫瑰」的主要来源。",
    "care": {
        "light": "喜光，每天 6 小时以上直射光，光照不足枝条细弱、开花少。",
        "water": "见干见湿，土表发白再浇透；夏季早晚浇、冬季控水，忌积水。",
        "soil": "喜疏松肥沃、微酸性至中性的沙壤土；盆栽用园土 + 腐叶土 + 河沙按 2:1:1 配制。",
        "temperature": "适温 15~26℃，多数品种可耐 -15℃；夏季高温开花减少，注意通风。",
        "tips": "花后及时剪去残花（剪到花下 2~3 片叶处）促复花；冬末重剪定型；注意防治白粉病、黑斑病与红蜘蛛。",
    },
    "confusable": ["rose", "rugosa"],
    "contrast": "月季刺大而疏、叶片光滑油亮、四季开花；玫瑰刺细密、叶面皱缩、一年只开一季；蔷薇花小多朵成簇、枝条蔓生。花店里卖的「玫瑰」绝大多数是月季。",
}
ENCYCLOPEDIA["rugosa"] = {
    "class": "rugosa",
    "name_cn": "蔷薇",
    "scientific_name": "Rosa multiflora Thunb.",
    "family": "蔷薇科 Rosaceae",
    "genus": "蔷薇属 Rosa",
    "blooming": "5—7 月",
    "seasons": ["春", "夏"],
    "category": "木本花卉",
    "origin": "中国、朝鲜半岛与日本；中国南方山野常见",
    "flower_language": "爱的思念、浪漫",
    "toxicity_level": "safe",
    "toxicity": "无毒",
    "toxicity_note": "嫩茎（芽）可食，花可观赏；野外采食需确认不是喷药植株。",
    "description": "蔓生或攀援灌木，花小（2~3 cm）多朵成圆锥花序，白或粉色，常见于篱笆、山野，是月季育种的重要亲本。",
    "care": {
        "light": "喜光，耐半阴；光照充足开花繁密，半阴处花量减少。",
        "water": "耐旱怕涝，见干见湿；地栽雨季无需浇水，盆栽土干再浇。",
        "soil": "不择土壤，耐贫瘠；盆栽用园土加腐叶土、粗沙即可，忌黏重积水。",
        "temperature": "耐寒耐热，可耐 -20℃；夏季高温照常生长。",
        "tips": "枝条蔓生需搭架或牵引；花后轻剪残花；冬季剪去老弱枝，保留健壮主蔓。",
    },
    "confusable": ["rose", "chinese_rose"],
    "contrast": "蔷薇花小、多朵成簇、枝条蔓生攀援；玫瑰花大单生、茎刺细密、叶皱；月季花大勤开、直立灌木。三者同属蔷薇科蔷薇属，看花的大小与株形最直观。",
}
ENCYCLOPEDIA["herbaceous_peony"] = {
    "class": "herbaceous_peony",
    "name_cn": "芍药",
    "scientific_name": "Paeonia lactiflora Pall.",
    "family": "芍药科 Paeoniaceae",
    "genus": "芍药属 Paeonia",
    "blooming": "5—6 月",
    "seasons": ["春", "夏"],
    "category": "草本花卉",
    "origin": "中国、蒙古与西伯利亚；与牡丹并称「花中二绝」",
    "flower_language": "情有所钟、依依惜别（古称「将离」）",
    "toxicity_level": "caution",
    "toxicity": "微毒",
    "toxicity_note": "根（白芍、赤芍）入药，性微寒，孕妇及经期女性慎用，勿自行大量服用。",
    "description": "多年生草本，冬天地面部分枯死；花大如牡丹、瓣多而娇，为切花与园林花境的重要花卉。",
    "care": {
        "light": "喜光，每天 5 小时以上直射光；夏季午后可稍遮阴。",
        "water": "怕涝耐旱，见干见湿；雨季注意排水，花前保持土壤湿润。",
        "soil": "喜深厚、排水良好的中性或微碱性沙壤土；盆栽用园土 + 腐叶土 + 粗沙配制。",
        "temperature": "耐寒，可耐 -20℃；需冬季低温休眠，南方暖冬地区花量会减少。",
        "tips": "秋季分株繁殖（「春分栽芍药，到老不开花」，分株也宜在秋）；花后剪残花；入冬清理枯茎。",
    },
    "confusable": ["peony"],
    "contrast": "芍药是草本，冬天地上部分枯死；牡丹是木本，冬天留木质枝干。芍药花期比牡丹晚约半个月，叶片较窄、裂片较深；牡丹叶片宽大、浅裂。",
}
ENCYCLOPEDIA["peach_blossom"] = {
    "class": "peach_blossom",
    "name_cn": "桃花",
    "scientific_name": "Prunus persica (L.) Batsch",
    "family": "蔷薇科 Rosaceae",
    "genus": "李属 Prunus",
    "blooming": "3—4 月",
    "seasons": ["春"],
    "category": "木本花卉",
    "origin": "原产中国，栽培史逾 3000 年",
    "flower_language": "爱情的俘虏、长寿（蟠桃）",
    "toxicity_level": "caution",
    "toxicity": "微毒（核仁需注意）",
    "toxicity_note": "果实可食；但桃仁含苦杏仁苷，不可生食，需专业炮制或遵医嘱。",
    "description": "落叶小乔木，花叶同放，花单生、粉红色；品种分果桃与观花桃（碧桃），是春季最具代表性的花木之一。",
    "care": {
        "light": "喜光，需充足直射光；光照不足花芽分化差。",
        "water": "耐旱怕涝，地栽基本靠雨水；盆栽见干见湿，忌积水。",
        "soil": "喜疏松、排水良好的中性或微酸性土；盆栽用园土 + 腐叶土 + 河沙配制。",
        "temperature": "耐寒，可耐 -20℃ 以下低温；需冬季低温完成休眠。",
        "tips": "花后与夏季修剪整形，疏除过密枝；注意防治蚜虫、流胶病。",
    },
    "confusable": ["plum", "sakura", "apricot_blossom"],
    "contrast": "桃花花叶同放、花近无梗单生、花色粉红；梅花先花后叶、花几乎贴枝且香气浓；樱花花梗细长、花瓣先端有缺刻；杏花花萼深红反折、初开粉白渐变。",
}
ENCYCLOPEDIA["sakura"] = {
    "class": "sakura",
    "name_cn": "樱花",
    "scientific_name": "Prunus serrulata Lindl.（栽培樱花类）",
    "family": "蔷薇科 Rosaceae",
    "genus": "李属 Prunus",
    "blooming": "3—4 月（早樱可至 2 月底）",
    "seasons": ["春"],
    "category": "木本花卉",
    "origin": "中国、日本、朝鲜；日本为栽培与观赏中心，品种众多",
    "flower_language": "生命之美、热烈、纯洁",
    "toxicity_level": "safe",
    "toxicity": "无毒",
    "toxicity_note": "观赏樱花不结果或果实不可口；路边观赏樱花可能喷药，勿采摘食用。",
    "description": "落叶乔木，花 3~5 朵成伞房花序，花梗细长；花瓣先端常有缺刻，是春天最具观赏性的花木之一。",
    "care": {
        "light": "喜光，需充足直射光；光照不足花量减少。",
        "water": "怕涝，地栽雨季注意排水；盆栽见干见湿。",
        "soil": "喜深厚、排水良好的微酸性土；盆栽用园土 + 腐叶土 + 河沙配制。",
        "temperature": "耐寒，可耐 -15℃；需冬季低温完成花芽发育。",
        "tips": "花后修剪整形，疏除病枯枝；注意防治天牛、穿孔病。",
    },
    "confusable": ["plum", "peach_blossom", "apricot_blossom"],
    "contrast": "樱花花梗细长、数朵成伞房花序、花瓣先端有缺刻；梅花无梗贴枝、香气浓、开得最早；桃花近无梗单生、花叶同放；杏花花萼深红反折。",
}
ENCYCLOPEDIA["apricot_blossom"] = {
    "class": "apricot_blossom",
    "name_cn": "杏花",
    "scientific_name": "Prunus armeniaca L.",
    "family": "蔷薇科 Rosaceae",
    "genus": "李属 Prunus",
    "blooming": "3—4 月",
    "seasons": ["春"],
    "category": "木本花卉",
    "origin": "原产中国北方，华北、西北栽培最盛",
    "flower_language": "少女的慕情、幸福",
    "toxicity_level": "caution",
    "toxicity": "微毒（核仁需注意）",
    "toxicity_note": "杏果可食；苦杏仁含苦杏仁苷，生食易中毒，需炮制后入药。",
    "description": "落叶乔木，先花后叶，花单生、白或粉红，花萼深红色且开花后反折，是北方早春代表花木。",
    "care": {
        "light": "喜光，需充足直射光；光照不足结果差、花色淡。",
        "water": "耐旱怕涝，地栽基本靠雨水；盆栽见干见湿。",
        "soil": "耐贫瘠，喜排水良好的沙壤土；忌黏重积水。",
        "temperature": "耐寒，可耐 -25℃ 以下低温；花期怕晚霜。",
        "tips": "花后与冬季修剪，疏除过密枝；注意防治蚜虫、流胶病。",
    },
    "confusable": ["plum", "peach_blossom", "sakura"],
    "contrast": "杏花花萼深红色、开后反折，是识别关键；梅花无梗有浓香、开得最早；桃花花叶同放、粉色；樱花有长梗、花瓣有缺刻。",
}
ENCYCLOPEDIA["lotus"] = {
    "class": "lotus",
    "name_cn": "荷花",
    "scientific_name": "Nelumbo nucifera Gaertn.",
    "family": "莲科 Nelumbonaceae",
    "genus": "莲属 Nelumbo",
    "blooming": "6—9 月",
    "seasons": ["夏"],
    "category": "水生花卉",
    "origin": "中国与印度等地；中国栽培史逾 3000 年",
    "flower_language": "清白、坚贞、「出淤泥而不染」",
    "toxicity_level": "safe",
    "toxicity": "无毒",
    "toxicity_note": "莲藕、莲子皆可食；生藕可能有寄生虫，需熟食。",
    "description": "多年生水生草本，叶盾状圆形、挺出水面；花大而清香，花后结莲蓬，全身皆宝，是夏季最具代表性的水生花卉。",
    "care": {
        "light": "喜全日照，每天 8 小时以上直射光，光照不足不开花。",
        "water": "水生植物，保持水深 10~30 cm；缺水时及时补水，忌断水。",
        "soil": "喜深厚肥沃的塘泥或稻田土；盆栽用塘泥压实，忌用疏松沙土。",
        "temperature": "生长适温 22~32℃；冬季盆内保持微水、放低温处越冬。",
        "tips": "栽后 2~3 周再逐渐加深水位；生长期追施磷钾肥促花；冬季防冻，水位保持在冰层以下。",
    },
    "confusable": ["water_lily"],
    "contrast": "荷花叶、花都挺出水面，叶片圆形完整无裂口，花后结莲蓬；睡莲叶有 V 形缺刻、平贴水面，花浮在水面开放。",
}
ENCYCLOPEDIA["water_lily"] = {
    "class": "water_lily",
    "name_cn": "睡莲",
    "scientific_name": "Nymphaea spp.",
    "family": "睡莲科 Nymphaeaceae",
    "genus": "睡莲属 Nymphaea",
    "blooming": "6—8 月（热带品种可至 10 月）",
    "seasons": ["夏"],
    "category": "水生花卉",
    "origin": "广布世界温带与热带；莫奈名画《睡莲》的灵感来源",
    "flower_language": "洁净、纯真、朝气蓬勃",
    "toxicity_level": "safe",
    "toxicity": "无毒",
    "toxicity_note": "供观赏；部分品种根茎可食，但需确认种类，勿随意采食。",
    "description": "多年生水生草本，叶平浮水面、有 V 形缺刻；花浮水开放、午后闭合，花色丰富，是水景园的主角。",
    "care": {
        "light": "喜全日照，光照不足花少甚至不开。",
        "water": "保持水深 20~50 cm；盆栽沉入水中，定期补水。",
        "soil": "喜肥沃黏质土（塘泥）；盆栽用塘泥加少量缓释肥。",
        "temperature": "温带品种可露地越冬；热带品种冬季需移入温室（15℃ 以上）。",
        "tips": "生长期每月补一次水生缓释肥；及时摘除黄叶、残花，保持水面清洁。",
    },
    "confusable": ["lotus"],
    "contrast": "睡莲叶有 V 形裂口、平贴水面，花浮水开放且午后闭合；荷花叶圆形完整、叶花挺出水面、花后结莲蓬。",
}
ENCYCLOPEDIA["chrysanthemum"] = {
    "class": "chrysanthemum",
    "name_cn": "菊花",
    "scientific_name": "Chrysanthemum × morifolium Ramat.",
    "family": "菊科 Asteraceae",
    "genus": "菊属 Chrysanthemum",
    "blooming": "9—11 月",
    "seasons": ["秋"],
    "category": "草本花卉",
    "origin": "原产中国，栽培史逾 3000 年；与梅、兰、竹并称「四君子」",
    "flower_language": "高洁、长寿、怀念",
    "toxicity_level": "safe",
    "toxicity": "无毒",
    "toxicity_note": "杭白菊、贡菊可泡茶；但部分观赏菊喷过农药，只观赏不入口。",
    "description": "多年生草本，头状花序形态万千，是秋季花展的主角；短日照开花，是研究光周期的经典植物。",
    "care": {
        "light": "喜光，但为短日照花卉；秋季遮光（每日 10 小时以内光照）可催花。",
        "water": "喜湿润，见干见湿；花蕾期保持水分充足，忌积水。",
        "soil": "喜疏松肥沃、排水良好的微酸性至中性土；盆栽用园土 + 腐叶土 + 河沙配制。",
        "temperature": "适温 18~21℃；多数品种可耐轻霜，但花怕冻。",
        "tips": "生长期多次摘心促分枝；花蕾期追磷钾肥；花后剪去残花，留根越冬。",
    },
    "confusable": ["sunflower"],
    "contrast": "菊花秋季开放、植株多分枝、花型千姿百态；向日葵夏季开放、单干高大、头状花序硕大且随日转动。两者同属菊科，但株形与花期差别明显。",
}
ENCYCLOPEDIA["narcissus"] = {
    "class": "narcissus",
    "name_cn": "水仙",
    "scientific_name": "Narcissus tazetta L. var. chinensis M.Roem.",
    "family": "石蒜科 Amaryllidaceae",
    "genus": "水仙属 Narcissus",
    "blooming": "1—3 月",
    "seasons": ["冬", "春"],
    "category": "草本花卉",
    "origin": "原产地中海沿岸；中国福建漳州为传统名品产地",
    "flower_language": "吉祥、思念、团圆",
    "toxicity_level": "toxic",
    "toxicity": "有毒",
    "toxicity_note": "鳞茎含石蒜碱等生物碱，误食会呕吐、腹泻；其汁液可使皮肤过敏。切记水仙不是蒜苗，勿与蔬菜混放、勿误食。",
    "description": "多年生球根花卉，水培或土培皆宜；叶带状、花白色带金黄副冠、清香，是春节传统年花。",
    "care": {
        "light": "喜光，每天 4 小时以上直射光；光照不足叶片徒长、易倒伏。",
        "water": "水培每天换水，保持浅水浸没根部即可（约 1/3 鳞茎）；土培见干见湿。",
        "soil": "土培用疏松肥沃的沙壤土；水培用清水加少量鹅卵石固定。",
        "temperature": "适温 10~20℃；温度过高易徒长，花前适当降温可延长花期。",
        "tips": "鳞茎有毒，处理时戴手套、远离儿童宠物；雕刻水养是传统技艺，新手可直接水养整球。",
    },
    "confusable": [],
    "contrast": "水仙与大蒜、洋葱同为鳞茎植物：水仙鳞茎无蒜味、叶片更宽、有膜质外皮且开花清香；切勿因外形相似误食水仙鳞茎。",
}
ENCYCLOPEDIA["lily"] = {
    "class": "lily",
    "name_cn": "百合",
    "scientific_name": "Lilium spp.（观赏百合类）",
    "family": "百合科 Liliaceae",
    "genus": "百合属 Lilium",
    "blooming": "6—8 月",
    "seasons": ["夏"],
    "category": "草本花卉",
    "origin": "北半球温带广布；中国为主要原产与栽培中心之一",
    "flower_language": "百年好合、纯洁、庄严",
    "toxicity_level": "caution",
    "toxicity": "微毒（对猫剧毒）",
    "toxicity_note": "花、叶、花粉对猫有剧毒，少量舔食即可致肾衰竭；养猫家庭慎养或远离猫咪。人误食鳞茎会肠胃不适。",
    "description": "多年生球根花卉，茎直立，花大而香、花被 6 裂常反卷，是切花与庭院的重要花卉。",
    "care": {
        "light": "喜光，每天 6 小时以上直射光；夏季午后可稍遮阴。",
        "water": "球根怕涝，见干见湿；生长期保持微润，花后逐渐控水。",
        "soil": "喜疏松肥沃、排水良好的微酸性土；盆栽用泥炭 + 珍珠岩 + 少量园土配制。",
        "temperature": "适温 15~25℃；多数品种可耐 -15℃，但怕夏季酷热。",
        "tips": "鳞茎可食用品种与观赏品种勿混淆；花后剪花留茎养球；养猫家庭建议不放百合。",
    },
    "confusable": ["tulip"],
    "contrast": "百合夏季开花、花被 6 裂常反卷、香气浓；郁金香春季开花、花杯状不裂、几乎无香。两者同为球根花卉，看花期与花形即可区分。",
}
ENCYCLOPEDIA["sunflower"] = {
    "class": "sunflower",
    "name_cn": "向日葵",
    "scientific_name": "Helianthus annuus L.",
    "family": "菊科 Asteraceae",
    "genus": "向日葵属 Helianthus",
    "blooming": "7—9 月",
    "seasons": ["夏"],
    "category": "草本花卉",
    "origin": "原产北美洲，明代传入中国",
    "flower_language": "忠诚、光辉、爱慕",
    "toxicity_level": "safe",
    "toxicity": "无毒",
    "toxicity_note": "葵花籽可食、可榨油；食用以油葵品种为宜。",
    "description": "一年生高大草本，头状花序硕大、随日转动（花盘未开前），是夏季田园与花海的代表。",
    "care": {
        "light": "喜全日照，光照越足茎秆越壮、花盘越大。",
        "water": "耐旱，生长期见干见湿；现蕾至开花期需水较多。",
        "soil": "不择土壤，耐贫瘠；疏松排水良好即可。",
        "temperature": "喜温暖，生长适温 20~30℃；怕霜冻。",
        "tips": "春季点播，株距 30~50 cm；生长期培土防倒伏；现蕾期追磷钾肥。",
    },
    "confusable": ["chrysanthemum"],
    "contrast": "向日葵单干高大、夏季开花、花盘硕大且幼时随日转动；菊花多分枝、秋季开放、花型丰富。两者同为菊科头状花序，但株形与季节差别明显。",
}
ENCYCLOPEDIA["hydrangea"] = {
    "class": "hydrangea",
    "name_cn": "绣球花",
    "scientific_name": "Hydrangea macrophylla (Thunb.) Ser.",
    "family": "绣球花科 Hydrangeaceae（原虎耳草科）",
    "genus": "绣球属 Hydrangea",
    "blooming": "6—8 月",
    "seasons": ["夏"],
    "category": "木本花卉",
    "origin": "中国与日本；又名「八仙花」「紫阳花」",
    "flower_language": "希望、团圆",
    "toxicity_level": "toxic",
    "toxicity": "有毒",
    "toxicity_note": "全株含氰苷，误食会引起呕吐、腹泻甚至呼吸困难；修剪后洗手，远离儿童与宠物。",
    "description": "落叶灌木，数十朵小花聚成球状花序；花色随土壤酸碱度变化（酸蓝碱红），是著名的「土壤酸碱指示花」。",
    "care": {
        "light": "喜半阴，忌夏季强光暴晒；散射光充足即可开花。",
        "water": "喜湿润，缺水易萎蔫；夏季每天浇、常喷叶面水，忌积水。",
        "soil": "喜酸性土；调蓝需 pH 5 左右（加硫酸铝），调粉加石灰。",
        "temperature": "适温 15~25℃；可耐 -10℃，花芽怕早春倒春寒。",
        "tips": "老枝开花品种花后（8 月前）修剪，晚了次年无花；想调蓝色在花前埋硫酸铝。",
    },
    "confusable": [],
    "contrast": "绣球花与「琼花」「荚蒾」形似：绣球花序全为不孕花、球形；琼花外圈为不孕花、中间为可孕小花。",
}
ENCYCLOPEDIA["azalea"] = {
    "class": "azalea",
    "name_cn": "杜鹃花",
    "scientific_name": "Rhododendron simsii Planch.",
    "family": "杜鹃花科 Ericaceae",
    "genus": "杜鹃花属 Rhododendron",
    "blooming": "4—6 月",
    "seasons": ["春", "夏"],
    "category": "木本花卉",
    "origin": "中国长江流域及以南山地；又名「映山红」",
    "flower_language": "繁荣、思乡",
    "toxicity_level": "toxic",
    "toxicity": "有毒",
    "toxicity_note": "部分种类全株有毒（黄色花的羊踯躅尤甚），花蜜亦可能带毒；只看不摘，远离儿童宠物。",
    "description": "常绿或落叶灌木，花冠漏斗状、色彩艳丽，春日满山开放；是「中国三大天然名花」之一。",
    "care": {
        "light": "喜半阴，忌强光暴晒；疏林下、散射光环境最佳。",
        "water": "喜湿润，见干见湿；夏季常喷叶面水增湿，忌积水。",
        "soil": "喜酸性土（pH 4.5~6）；腐叶土 + 泥炭 + 河沙配制，忌碱性土与硬水。",
        "temperature": "适温 15~25℃；可耐 -10℃，夏季怕酷热。",
        "tips": "北方水碱，每月浇 1 次稀释硫酸亚铁水防黄叶；花后及时摘残花、剪过密枝。",
    },
    "confusable": [],
    "contrast": "杜鹃与「山茶」「映山红」常被混称：映山红即杜鹃的一种；杜鹃花冠漏斗状 5 裂、雄蕊 5~10 枚，山茶花瓣多轮、雄蕊多数、叶革质厚实。",
}
ENCYCLOPEDIA["camellia"] = {
    "class": "camellia",
    "name_cn": "山茶花",
    "scientific_name": "Camellia japonica L.",
    "family": "山茶科 Theaceae",
    "genus": "山茶属 Camellia",
    "blooming": "12—4 月",
    "seasons": ["冬", "春"],
    "category": "木本花卉",
    "origin": "中国与日本；中国栽培史逾 1400 年",
    "flower_language": "理想的爱、谦逊",
    "toxicity_level": "safe",
    "toxicity": "无毒",
    "toxicity_note": "部分品种花瓣可食、叶可代茶（茶树同属）；观赏品种可能有农药，不建议入口。",
    "description": "常绿灌木或小乔木，叶革质光亮；花大而美、多在冬春开放，与梅花并称冬春双绝。",
    "care": {
        "light": "喜半阴，忌夏季强光暴晒；冬春花期可多晒太阳。",
        "water": "喜湿润，见干见湿；花蕾期保持湿润，忌积水烂根。",
        "soil": "喜酸性土（pH 5~6）；腐叶土 + 泥炭 + 河沙配制，忌碱性土。",
        "temperature": "适温 15~25℃；可耐 -8℃，花期怕霜冻。",
        "tips": "花蕾过多要疏蕾（每枝留 1~2 个）；北方冬季入室，保持通风防介壳虫。",
    },
    "confusable": [],
    "contrast": "山茶与杜鹃同为酸性土花木：山茶叶革质光亮、花冬季开放、花瓣多轮；杜鹃叶纸质、花春末开放、花冠漏斗状。",
}
ENCYCLOPEDIA["osmanthus"] = {
    "class": "osmanthus",
    "name_cn": "桂花",
    "scientific_name": "Osmanthus fragrans Lour.",
    "family": "木犀科 Oleaceae",
    "genus": "木犀属 Osmanthus",
    "blooming": "9—10 月（四季桂可多次开放）",
    "seasons": ["秋"],
    "category": "木本花卉",
    "origin": "原产中国西南；桂林、苏州、咸宁为著名产地",
    "flower_language": "收获、吉祥、蟾宫折桂",
    "toxicity_level": "safe",
    "toxicity": "无毒",
    "toxicity_note": "花可制糖、酿酒、泡茶；路边桂花可能喷药或沾尘，需洗净再食用。",
    "description": "常绿小乔木，花小金黄、簇生叶腋，香飘数里；「桂子月中落」是中秋最具代表性的香花。",
    "care": {
        "light": "喜光，每天 6 小时以上直射光；光照不足花少香淡。",
        "water": "见干见湿，花芽分化期（7—8 月）适当控水促花。",
        "soil": "喜微酸性、疏松肥沃的沙壤土；忌碱性土与积水。",
        "temperature": "适温 15~28℃；可耐 -13℃，北方宜盆栽入室越冬。",
        "tips": "花前追磷钾肥，花后剪残花、修过密枝；北方水碱可浇稀释硫酸亚铁水。",
    },
    "confusable": ["jasmine"],
    "contrast": "桂花秋季开放、花簇生叶腋、金黄色、香浓；茉莉春夏开放、花白色单瓣或重瓣、聚伞花序。桂花是乔木，茉莉是藤状灌木，株形差别大。",
}
ENCYCLOPEDIA["jasmine"] = {
    "class": "jasmine",
    "name_cn": "茉莉花",
    "scientific_name": "Jasminum sambac (L.) Aiton",
    "family": "木犀科 Oleaceae",
    "genus": "素馨属 Jasminum",
    "blooming": "5—8 月",
    "seasons": ["春", "夏"],
    "category": "木本花卉",
    "origin": "原产印度与阿拉伯地区，汉代传入中国；「好一朵美丽的茉莉花」",
    "flower_language": "忠贞、质朴、你属于我",
    "toxicity_level": "safe",
    "toxicity": "无毒",
    "toxicity_note": "花可窨制茉莉花茶、提取香精；观赏植株喷药后勿直接摘花泡茶。",
    "description": "常绿藤状灌木，花小洁白、多朵成聚伞花序，香气清雅，是花茶与香精的重要原料。",
    "care": {
        "light": "喜光，每天 6 小时以上直射光，「晒不死的茉莉」。",
        "water": "喜湿润，夏季每天浇、常喷叶面水；冬季控水，忌积水。",
        "soil": "喜微酸性、疏松肥沃的沙壤土；忌碱性土，北方常浇硫酸亚铁水。",
        "temperature": "喜暖怕冻，适温 20~30℃；冬季不低于 5℃。",
        "tips": "花后及时修剪促新枝（茉莉在新枝开花）；生长期薄肥勤施，夏季遮午后强光。",
    },
    "confusable": ["gardenia", "osmanthus"],
    "contrast": "茉莉花小（2~3 cm）、多朵成簇、藤状灌木；栀子花大（6~8 cm）、单生枝顶、直立灌木；桂花秋季开、花金黄簇生叶腋。三种香花闻香、看花大小与株形即可区分。",
}
ENCYCLOPEDIA["carnation"] = {
    "class": "carnation",
    "name_cn": "康乃馨",
    "scientific_name": "Dianthus caryophyllus L.",
    "family": "石竹科 Caryophyllaceae",
    "genus": "石竹属 Dianthus",
    "blooming": "5—8 月",
    "seasons": ["春", "夏"],
    "category": "草本花卉",
    "origin": "原产地中海沿岸；母亲节的象征花",
    "flower_language": "母爱、温馨、祝福",
    "toxicity_level": "safe",
    "toxicity": "无毒",
    "toxicity_note": "花瓣可食（西餐点缀）；观赏切花喷过保鲜剂，不建议食用。",
    "description": "多年生草本，花瓣边缘具细齿、色彩丰富，是母亲节与切花市场的常青花。",
    "care": {
        "light": "喜光，每天 6 小时以上直射光；光照不足茎弱花少。",
        "water": "见干见湿，忌积水；切花瓶插每 1~2 天换水并剪根。",
        "soil": "喜疏松肥沃、排水良好的微碱性土；盆栽用园土 + 腐叶土 + 河沙配制。",
        "temperature": "喜凉爽，适温 15~20℃；怕夏季酷热与连雨。",
        "tips": "生长期摘心促分枝；花后剪残花；切花在水下斜剪根，加一滴消毒液延长瓶插期。",
    },
    "confusable": [],
    "contrast": "康乃馨与石竹同属石竹属：康乃馨为重瓣栽培种、花大茎粗；石竹花小、单瓣为主、植株矮。",
}
ENCYCLOPEDIA["morning_glory"] = {
    "class": "morning_glory",
    "name_cn": "牵牛花",
    "scientific_name": "Ipomoea nil (L.) Roth",
    "family": "旋花科 Convolvulaceae",
    "genus": "牵牛属 Ipomoea",
    "blooming": "6—10 月",
    "seasons": ["夏", "秋"],
    "category": "草本花卉",
    "origin": "原产美洲热带；中国各地广泛栽培",
    "flower_language": "名誉、爱情永固",
    "toxicity_level": "toxic",
    "toxicity": "有毒",
    "toxicity_note": "种子（牵牛子）含牵牛子苷，入药但生食会中毒；儿童采种子玩需提醒。",
    "description": "一年生缠绕草本，花喇叭状、清晨开放午后凋谢，是夏秋篱笆与墙角的常见野趣花。",
    "care": {
        "light": "喜光，每天 6 小时以上直射光；光照足花色艳。",
        "water": "见干见湿；夏季干旱时每天浇，忌积水。",
        "soil": "不择土壤，耐贫瘠；疏松排水良好即可。",
        "temperature": "喜温暖，适温 18~28℃；怕霜冻，秋末自然枯萎。",
        "tips": "春季点播，出苗后搭架牵引；花前追磷钾肥；种子有毒，采收时标记存放、远离儿童。",
    },
    "confusable": [],
    "contrast": "牵牛与「打碗花」「田旋花」同科相似：牵牛花冠大（5~8 cm）、叶心形三裂、缠绕藤本；打碗花花小（2~3 cm）、叶戟形。",
}
ENCYCLOPEDIA["lavender"] = {
    "class": "lavender",
    "name_cn": "薰衣草",
    "scientific_name": "Lavandula angustifolia Mill.",
    "family": "唇形科 Lamiaceae",
    "genus": "薰衣草属 Lavandula",
    "blooming": "6—8 月",
    "seasons": ["夏"],
    "category": "草本花卉",
    "origin": "原产地中海沿岸；法国普罗旺斯为著名产区",
    "flower_language": "等待爱情、宁静、浪漫",
    "toxicity_level": "safe",
    "toxicity": "无毒",
    "toxicity_note": "精油外用可安神助眠；孕妇、低血压人群慎用精油，勿口服未稀释精油。",
    "description": "多年生亚灌木状草本，穗状花序紫蓝色、全株具清雅香气，是香草园与花海的主角。",
    "care": {
        "light": "喜全日照，光照越足香气越浓；缺光植株徒长。",
        "water": "耐旱怕涝，宁干勿湿；土表发白再浇，雨季注意排水。",
        "soil": "喜排水良好的微碱性沙质土；忌黏重积水，盆栽加珍珠岩。",
        "temperature": "喜凉爽，适温 15~25℃；可耐 -15℃，怕夏季高温高湿。",
        "tips": "花后修剪（剪去 1/3 高度）保持株形；南方梅雨季注意避雨通风，防根腐。",
    },
    "confusable": [],
    "contrast": "薰衣草与「鼠尾草」「马鞭草」花穗相似：薰衣草叶细长灰绿、全株浓香；鼠尾草叶宽、花序直立无浓香；马鞭草叶裂、花小簇生茎顶。",
}

MYSQL_HOST = os.environ.get("MYSQL_HOST", "127.0.0.1")
MYSQL_PORT = int(os.environ.get("MYSQL_PORT", "3306"))
MYSQL_USER = os.environ.get("MYSQL_USER", "root")
MYSQL_PASSWORD = os.environ.get("MYSQL_PASSWORD", "123456")
MYSQL_DB = os.environ.get("MYSQL_DB", "flower_db")
DB_URL = os.environ.get(
    "DB_URL",
    f"mysql+pymysql://{MYSQL_USER}:{MYSQL_PASSWORD}@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DB}?charset=utf8mb4",
)


def resolve_model_path():
    """优先用环境变量指定；否则自动挑目录里效果最好的模型。"""
    env_path = os.environ.get("FLOWER_MODEL")
    if env_path:
        return env_path
    for candidate in ("resnet50_finetune_model.pth", "flower_classification_model.pth"):
        if os.path.exists(candidate):
            return candidate
    return "flower_classification_model.pth"


MODEL_PATH = resolve_model_path()
# 前端打包产物（npm run build 后生成 frontend/dist），存在时由本服务直接托管
FRONTEND_DIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frontend", "dist")

# 图片留存目录：源码运行时放项目目录，exe 运行时放 exe 同级的 uploads/
APP_DIR = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(APP_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)
ALLOWED_IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


# ---------- 数据库 ----------
def ensure_database():
    """连接时先建库（表由 SQLAlchemy 的 create_all 负责）。"""
    conn = pymysql.connect(
        host=MYSQL_HOST, port=MYSQL_PORT, user=MYSQL_USER,
        password=MYSQL_PASSWORD, charset="utf8mb4",
    )
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                f"CREATE DATABASE IF NOT EXISTS `{MYSQL_DB}` "
                "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
            )
        conn.commit()
    finally:
        conn.close()


ensure_database()
engine = create_engine(DB_URL, pool_pre_ping=True, pool_recycle=3600)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# 令牌签名密钥与有效期（生产环境请用环境变量覆盖）
SECRET_KEY = os.environ.get("SECRET_KEY", "flower-recognition-secret-2026")
TOKEN_TTL = 24 * 3600


class User(Base):
    """用户表：role 为 admin（管理端）或 user（用户端）。"""

    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    username = Column(String(50), unique=True, index=True, nullable=False)
    password_hash = Column(String(255), nullable=False)
    role = Column(String(20), nullable=False, default="user")
    created_at = Column(DateTime, server_default=func.now(), nullable=False)


class PredictionRecord(Base):
    """识别记录表：一次 /predict 调用对应一行。"""

    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    created_at = Column(DateTime, server_default=func.now(), nullable=False)
    filename = Column(String(255), nullable=False)
    pred_class = Column(String(50), nullable=False)
    name_cn = Column(String(50), nullable=False)
    confidence = Column(Float, nullable=False)
    elapsed_ms = Column(Float, nullable=False)
    # 归属用户：老数据为 NULL，只有管理员能看到
    user_id = Column(Integer, nullable=True)
    username = Column(String(50), nullable=True)
    # 原图留存地址（/uploads/日期/文件名），老数据为空
    image_url = Column(String(255), nullable=True)


Base.metadata.create_all(bind=engine)


def ensure_schema():
    """给已存在的 predictions 表补列（create_all 不会改老表结构）。"""
    with engine.begin() as conn:
        cols = {row[0] for row in conn.execute(text("SHOW COLUMNS FROM predictions"))}
        if "user_id" not in cols:
            conn.execute(text("ALTER TABLE predictions ADD COLUMN user_id INT NULL"))
        if "username" not in cols:
            conn.execute(text("ALTER TABLE predictions ADD COLUMN username VARCHAR(50) NULL"))
        if "image_url" not in cols:
            conn.execute(text("ALTER TABLE predictions ADD COLUMN image_url VARCHAR(255) NULL"))


def save_upload(data: bytes, filename: str) -> str:
    """把上传的原图存到 uploads/日期/，返回可访问的相对地址。"""
    ext = os.path.splitext(filename or "")[1].lower()
    if ext not in ALLOWED_IMAGE_EXT:
        ext = ".jpg"
    day = time.strftime("%Y%m%d")
    folder = os.path.join(UPLOAD_DIR, day)
    os.makedirs(folder, exist_ok=True)
    name = f"{int(time.time() * 1000)}_{os.urandom(4).hex()}{ext}"
    with open(os.path.join(folder, name), "wb") as f:
        f.write(data)
    return f"/uploads/{day}/{name}"


# ---------- 密码与令牌 ----------
def hash_password(password: str) -> str:
    salt = os.urandom(16).hex()
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120000).hex()
    return f"pbkdf2$120000${salt}${digest}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, rounds, salt, digest = stored.split("$")
        if algo != "pbkdf2":
            return False
        calc = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), int(rounds)).hex()
        return hmac.compare_digest(calc, digest)
    except Exception:
        return False


def make_token(username: str, role: str) -> str:
    payload = json.dumps(
        {"u": username, "r": role, "exp": int(time.time()) + TOKEN_TTL}, separators=(",", ":")
    ).encode("utf-8")
    body = base64.urlsafe_b64encode(payload).decode().rstrip("=")
    sign = hmac.new(SECRET_KEY.encode("utf-8"), body.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{body}.{sign}"


def decode_token(token: str) -> Optional[dict]:
    try:
        body, sign = token.rsplit(".", 1)
        expect = hmac.new(SECRET_KEY.encode("utf-8"), body.encode("utf-8"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sign, expect):
            return None
        data = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
        if int(data.get("exp", 0)) < int(time.time()):
            return None
        return data
    except Exception:
        return None


def seed_users():
    """首次启动创建默认账号：admin/123456、user/123456。"""
    db = SessionLocal()
    try:
        if db.query(func.count(User.id)).scalar() == 0:
            db.add_all([
                User(username="admin", password_hash=hash_password("123456"), role="admin"),
                User(username="user", password_hash=hash_password("123456"), role="user"),
            ])
            db.commit()
            print("已创建默认账号：admin / 123456（管理员），user / 123456（普通用户）")
    finally:
        db.close()


ensure_schema()
seed_users()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_current_user(
    authorization: Optional[str] = Header(default=None),
    db: Session = Depends(get_db),
) -> User:
    """从 Authorization: Bearer <token> 解析当前用户。"""
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="请先登录", headers={"WWW-Authenticate": "Bearer"})
    payload = decode_token(authorization.split(" ", 1)[1].strip())
    if payload is None:
        raise HTTPException(status_code=401, detail="登录已过期，请重新登录")
    user = db.query(User).filter(User.username == payload.get("u")).first()
    if user is None:
        raise HTTPException(status_code=401, detail="用户不存在，请重新登录")
    return user


def require_admin(user: User = Depends(get_current_user)) -> User:
    if user.role != "admin":
        raise HTTPException(status_code=403, detail="需要管理员权限")
    return user


# ---------- 模型 ----------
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
    arch = checkpoint.get("arch", "resnet18")
    if arch == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        model = FlowerResNet(num_classes=num_classes)
    return model, arch


def load_model():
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

# ---------- FastAPI ----------
app = FastAPI(title="花卉识别服务（MySQL 版）", version="2.0.0")

# 允许本地前端（vite 默认 5173）直接调接口；用 vite 代理时其实用不到，但双保险
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def record_to_dict(record):
    return {
        "id": record.id,
        "created_at": record.created_at.strftime("%Y-%m-%d %H:%M:%S"),
        "filename": record.filename,
        "class": record.pred_class,
        "name_cn": record.name_cn,
        "confidence": round(record.confidence, 4),
        "elapsed_ms": round(record.elapsed_ms, 1),
        "user_id": record.user_id,
        "username": record.username or "（历史数据）",
        "image_url": record.image_url or "",
    }


def user_to_dict(user: User) -> dict:
    return {
        "id": user.id,
        "username": user.username,
        "role": user.role,
        "role_label": "管理员" if user.role == "admin" else "普通用户",
        "created_at": user.created_at.strftime("%Y-%m-%d %H:%M:%S") if user.created_at else "",
    }


class LoginIn(BaseModel):
    username: str
    password: str


class UserIn(BaseModel):
    username: str
    password: str
    role: str = "user"


@app.get("/flowers")
def list_flowers():
    """花卉图鉴列表：返回 5 类的简述，供前端做选择卡片。"""
    return {
        "total": len(FLOWER_INFO),
        "items": [
            {
                "class": key,
                "name_cn": info["name_cn"],
                "scientific_name": info["scientific_name"],
                "family": info["family"],
                "blooming": info["blooming"],
                "toxicity_level": info["toxicity_level"],
                "toxicity": info["toxicity"],
            }
            for key, info in FLOWER_INFO.items()
        ],
    }


@app.get("/flowers/{cls}")
def flower_detail(cls: str):
    """按类别查花卉详情：学名、科属、花期、产地、花语、毒性提示等。"""
    info = FLOWER_INFO.get(cls.lower())
    if info is None:
        raise HTTPException(status_code=404, detail=f"没有找到类别 {cls} 的资料")
    return info


# ---------- 花卉百科（科普浏览：检索 / 详情 / 相似花种对比） ----------
ENCY_CATEGORIES = ["木本花卉", "草本花卉", "水生花卉"]
ENCY_SEASONS = ["春", "夏", "秋", "冬"]


def _ency_brief(info):
    """百科列表用简述字段。"""
    return {
        "class": info["class"],
        "name_cn": info["name_cn"],
        "scientific_name": info["scientific_name"],
        "family": info["family"],
        "category": info["category"],
        "blooming": info["blooming"],
        "seasons": info["seasons"],
        "flower_language": info["flower_language"],
        "toxicity_level": info["toxicity_level"],
        "toxicity": info["toxicity"],
    }


@app.get("/encyclopedia")
def list_encyclopedia(
    season: Optional[str] = None,
    category: Optional[str] = None,
    q: Optional[str] = None,
):
    """花卉百科检索：season=春/夏/秋/冬，category=木本花卉/草本花卉/水生花卉，q=关键词（花名/学名/科/花语）。"""
    items = []
    for key, info in ENCYCLOPEDIA.items():
        if season and season not in info["seasons"]:
            continue
        if category and info["category"] != category:
            continue
        if q:
            hay = " ".join(
                [
                    info["name_cn"],
                    info["scientific_name"],
                    info["family"],
                    info["genus"],
                    info["flower_language"],
                ]
            ).lower()
            if q.lower() not in hay:
                continue
        items.append(_ency_brief(info))
    return {
        "total": len(items),
        "items": items,
        "categories": ENCY_CATEGORIES,
        "seasons": ENCY_SEASONS,
    }


@app.get("/encyclopedia/compare")
def compare_encyclopedia(classes: str):
    """相似花种对比：classes=rose,chinese_rose 逗号分隔，一次 2~4 种。"""
    keys = [c.strip().lower() for c in classes.split(",") if c.strip()]
    if not 2 <= len(keys) <= 4:
        raise HTTPException(status_code=400, detail="classes 参数需为 2~4 个类别（逗号分隔）")
    items = []
    for key in keys:
        info = ENCYCLOPEDIA.get(key)
        if info is None:
            raise HTTPException(status_code=404, detail=f"百科中没有类别 {key}")
        items.append(
            {
                "class": info["class"],
                "name_cn": info["name_cn"],
                "scientific_name": info["scientific_name"],
                "family": info["family"],
                "genus": info["genus"],
                "category": info["category"],
                "blooming": info["blooming"],
                "seasons": info["seasons"],
                "origin": info["origin"],
                "flower_language": info["flower_language"],
                "toxicity": info["toxicity"],
                "description": info["description"],
                "contrast": info["contrast"],
                "confusable": [
                    {"class": c, "name_cn": ENCYCLOPEDIA[c]["name_cn"]}
                    for c in info["confusable"]
                    if c in ENCYCLOPEDIA
                ],
            }
        )
    return {"items": items}


@app.get("/encyclopedia/{cls}")
def encyclopedia_detail(cls: str):
    """单个花种百科详情：资料 + 养护指导 + 易混淆花种与区分要点。"""
    info = ENCYCLOPEDIA.get(cls.lower())
    if info is None:
        raise HTTPException(status_code=404, detail=f"百科中没有类别 {cls} 的资料")
    data = dict(info)
    data["confusable"] = [
        {"class": c, "name_cn": ENCYCLOPEDIA[c]["name_cn"]}
        for c in info["confusable"]
        if c in ENCYCLOPEDIA
    ]
    return data


# ---------- 花园助手：病害诊断 / 花期预测 / 地区推荐 ----------
# 病害库：按"看花叶状态 → 判断病虫害 → 给处理办法"组织，静态知识，不入库
DISEASE_INFO = [
    {
        "key": "powdery_mildew",
        "name": "白粉病",
        "tags": ["白粉", "霉层", "卷叶"],
        "symptoms": "叶片、嫩梢像撒了一层面粉，后期叶片卷曲、发黄、早落",
        "cause": "真菌病害；通风差、湿度大、昼夜温差大时高发",
        "treatment": "摘除重病叶；加强通风、控制浇水；喷三唑酮/嘧菌酯等杀菌剂，7~10 天一次、连喷 2~3 次",
        "prevent": "避免傍晚浇水；合理密植；早春萌芽前喷一次石硫合剂",
    },
    {
        "key": "black_spot",
        "name": "黑斑病",
        "tags": ["黑斑", "黄化", "落叶"],
        "symptoms": "叶片出现黑色圆形斑点，周围一圈黄化，严重时整叶枯黄脱落（月季最易得）",
        "cause": "真菌病害；雨水多、叶片长期潮湿时传播快",
        "treatment": "摘除病叶集中销毁；雨后喷代森锰锌/苯醚甲环唑，7~10 天一次",
        "prevent": "浇水别浇到叶片；植株底部疏枝通风；地面病叶及时清理",
    },
    {
        "key": "gray_mold",
        "name": "灰霉病",
        "tags": ["灰霉", "腐烂", "花瓣斑"],
        "symptoms": "花、叶出现水渍状斑，随后长出灰色霉层，花瓣腐烂粘连",
        "cause": "真菌病害；低温高湿、连续阴雨时高发，残花上先发病",
        "treatment": "及时摘除病花病叶；喷腐霉利/异菌脲；保持通风降湿",
        "prevent": "阴雨天避免喷水；花后及时剪残花；盆距拉开保证通风",
    },
    {
        "key": "rust",
        "name": "锈病",
        "tags": ["锈斑", "叶背", "橙黄粉"],
        "symptoms": "叶背出现橙黄色锈粉状小疱，叶正面有黄斑，重时落叶",
        "cause": "真菌病害；潮湿多雨季节高发，锈孢子随风雨传播",
        "treatment": "摘除病叶；喷三唑酮/戊唑醇，叶背也要喷到",
        "prevent": "雨季前喷保护性杀菌剂；病叶销毁勿堆肥",
    },
    {
        "key": "leaf_spot",
        "name": "叶斑病（褐斑）",
        "tags": ["褐斑", "穿孔", "叶缘枯"],
        "symptoms": "叶片出现褐色小斑，逐渐扩大、中心发灰，重时斑块穿孔",
        "cause": "真菌或细菌；伤口、日灼、缺肥的弱株易感",
        "treatment": "剪除病叶；喷多菌灵/百菌清；细菌性斑用农用链霉素类",
        "prevent": "避免叶面长期积水；增施磷钾肥壮株；工具用后消毒",
    },
    {
        "key": "aphid",
        "name": "蚜虫",
        "tags": ["小虫", "新芽", "卷叶", "蜜露"],
        "symptoms": "嫩芽、嫩叶上密集成堆的绿色/黑色小虫，叶片卷曲，摸起来发黏（蜜露）",
        "cause": "虫害；春季嫩梢期高发，蚂蚁常「放牧」蚜虫",
        "treatment": "少量用湿布擦除或水冲；喷吡虫啉/啶虫脒；放瓢虫等天敌",
        "prevent": "早春检查新芽；挂黄板诱杀有翅蚜；合理施氮肥防徒长",
    },
    {
        "key": "red_spider",
        "name": "红蜘蛛（叶螨）",
        "tags": ["蛛网", "黄白点", "叶背", "细小红点"],
        "symptoms": "叶面出现细密黄白小点，叶背有细小红色虫体与蛛网，重时整叶灰白",
        "cause": "虫害；高温干燥环境（夏秋室内）爆发，随风传播",
        "treatment": "喷水增湿抑制；喷阿维菌素/联苯肼酯，重点喷叶背，5~7 天一次连喷 2~3 次",
        "prevent": "常向叶面喷水保持湿度；避免高温暴晒；新买植株隔离检查",
    },
    {
        "key": "scale",
        "name": "介壳虫",
        "tags": ["壳状", "凸起", "黏手"],
        "symptoms": "茎干、叶背附着褐色小壳状凸起，擦拭有黏液，常伴煤污病（叶发黑）",
        "cause": "虫害；通风不良、植株密集时多发，壳外有蜡质抗药",
        "treatment": "数量少用棉签蘸酒精擦除；喷噻嗪酮/螺虫乙酯，若虫期（初孵）用药最有效",
        "prevent": "保持通风；新购植物检查茎叶；严重枝条直接剪除",
    },
    {
        "key": "iron_yellow",
        "name": "缺铁黄叶",
        "tags": ["黄叶", "叶脉绿", "新叶"],
        "symptoms": "新叶发黄而叶脉仍绿，老叶正常；长期发展新叶变白、生长停滞（栀子、杜鹃、绣球常见）",
        "cause": "生理病害；土壤偏碱或长期浇硬水，铁元素被固定无法吸收",
        "treatment": "浇稀释的硫酸亚铁水（0.2%），每月 1~2 次；换酸性土、用雨水或晾过的水",
        "prevent": "酸性土花卉（栀子/杜鹃/山茶/绣球）别用碱性土，北方水碱勤补酸",
    },
    {
        "key": "root_rot",
        "name": "烂根",
        "tags": ["萎蔫", "积水", "发黑"],
        "symptoms": "整株萎蔫、浇水也不恢复；土长期潮湿，拔起见根发黑发软、有臭味",
        "cause": "浇水过多、盆土黏重积水，根部缺氧后病菌入侵",
        "treatment": "停水、脱盆剪掉烂根，高锰酸钾稀释液泡根消毒，换新土重栽；严重时抢救困难",
        "prevent": "见干见湿；选带排水孔的盆、疏松配土；托盘积水及时倒掉",
    },
    {
        "key": "sunburn",
        "name": "日灼（晒伤）",
        "tags": ["晒伤", "叶缘枯", "褐斑"],
        "symptoms": "朝向强光一侧的叶片出现干枯褐斑，多在叶缘，斑块边界清晰、不扩大",
        "cause": "生理伤害；夏季强光直射，或阴处植物突然移到暴晒处",
        "treatment": "移到散射光处；剪掉严重灼伤的叶片；正常浇水帮助恢复",
        "prevent": "夏季午后遮阴；移动位置循序渐进；喜半阴的花（杜鹃/绣球/栀子）别暴晒",
    },
    {
        "key": "nutrient_short",
        "name": "缺肥",
        "tags": ["老叶黄", "生长慢", "叶小色淡"],
        "symptoms": "整体长势弱：老叶先黄、新叶小且色淡、开花少或不开",
        "cause": "长期未施肥或盆土板结，养分耗尽",
        "treatment": "生长期薄肥勤施（复合肥 1000 倍液，10~15 天一次）；花前追磷钾肥促花",
        "prevent": "春秋换盆换土；休眠期停肥；高温天与刚换盆不施肥",
    },
]
COMMON_SYMPTOM_TAGS = ["黄叶", "白粉", "黑斑", "霉层", "锈斑", "褐斑", "小虫", "蛛网", "萎蔫", "腐烂"]

# 花期预测：地区对基准花期的修正（基准 = 华东/华中一带的花期描述）
BLOOM_REGIONS = {
    "华南": "气候温暖，花期普遍提前约 15~20 天",
    "华东": "接近基准花期，沿海地区略早 3~5 天",
    "华中": "接近基准花期",
    "华北": "春季回暖较晚，花期推迟约 10~15 天",
    "东北": "冬季漫长，花期推迟约 20~30 天",
    "西北": "春季回暖较晚，花期推迟约 15~20 天",
    "西南": "视海拔而定：低海拔提前 10~15 天，高海拔推迟 15~30 天",
}

# 地区花卉推荐：本地常见观赏/野生花卉（class 需在 ENCYCLOPEDIA 中存在）
REGION_FLOWERS = {
    "华东": {
        "intro": "亚热带季风气候，四季分明、雨水充沛，庭院与阳台花卉种类最丰富",
        "items": [
            {"class": "gardenia", "type": "观赏", "reason": "夏季香花代表，庭院阳台皆宜"},
            {"class": "chinese_rose", "type": "观赏", "reason": "月月开花，城市绿化主力"},
            {"class": "osmanthus", "type": "观赏", "reason": "中秋满城桂花香"},
            {"class": "azalea", "type": "野生与观赏", "reason": "春季山野映山红成片"},
            {"class": "lotus", "type": "观赏", "reason": "江南水乡夏季主角"},
            {"class": "camellia", "type": "观赏", "reason": "冬春开花，庭院常见"},
            {"class": "jasmine", "type": "观赏", "reason": "夏季香花，可制花茶"},
            {"class": "hydrangea", "type": "观赏", "reason": "梅雨季绣球盛开"},
        ],
    },
    "华南": {
        "intro": "南亚热带气候，高温多雨、无霜期长，一年四季花不断",
        "items": [
            {"class": "gardenia", "type": "观赏", "reason": "南方庭院常见香花"},
            {"class": "jasmine", "type": "观赏", "reason": "两广茉莉花茶主产区"},
            {"class": "camellia", "type": "野生与观赏", "reason": "山茶花冬季盛开"},
            {"class": "chinese_rose", "type": "观赏", "reason": "全年开花"},
            {"class": "lotus", "type": "观赏", "reason": "夏季水乡荷花"},
            {"class": "water_lily", "type": "野生与观赏", "reason": "公园水体常见"},
            {"class": "osmanthus", "type": "观赏", "reason": "四季桂品种常年有花"},
            {"class": "hydrangea", "type": "观赏", "reason": "初夏花海常见"},
        ],
    },
    "华中": {
        "intro": "亚热带季风气候，冬冷夏热、四季分明，是多种名花原产地",
        "items": [
            {"class": "plum", "type": "观赏", "reason": "武汉梅园、南京梅花山"},
            {"class": "peach_blossom", "type": "野生与观赏", "reason": "春季桃花成林"},
            {"class": "sakura", "type": "观赏", "reason": "武大樱花闻名"},
            {"class": "peony", "type": "观赏", "reason": "洛阳牡丹甲天下"},
            {"class": "lotus", "type": "观赏", "reason": "千湖之省夏季荷花"},
            {"class": "osmanthus", "type": "观赏", "reason": "咸宁桂花之乡"},
            {"class": "chinese_rose", "type": "观赏", "reason": "月季四季常开"},
            {"class": "azalea", "type": "野生与观赏", "reason": "春季山间杜鹃"},
        ],
    },
    "华北": {
        "intro": "温带季风气候，冬季寒冷干燥、夏季炎热，花期集中在春夏",
        "items": [
            {"class": "peony", "type": "观赏", "reason": "菏泽牡丹著名产地"},
            {"class": "chinese_rose", "type": "观赏", "reason": "北京月季耐寒好养"},
            {"class": "peach_blossom", "type": "野生与观赏", "reason": "春季山桃山杏遍野"},
            {"class": "apricot_blossom", "type": "野生与观赏", "reason": "杏花是北方早春代表"},
            {"class": "chrysanthemum", "type": "观赏", "reason": "秋季菊展主角"},
            {"class": "lotus", "type": "观赏", "reason": "白洋淀荷花"},
            {"class": "tulip", "type": "观赏", "reason": "春季公园花海常见"},
            {"class": "carnation", "type": "观赏", "reason": "温室与庭院常见"},
        ],
    },
    "东北": {
        "intro": "寒温带气候，冬季严寒漫长，耐寒花卉为主，花期偏晚",
        "items": [
            {"class": "chrysanthemum", "type": "观赏", "reason": "耐寒，秋季主打"},
            {"class": "carnation", "type": "观赏", "reason": "耐寒好养"},
            {"class": "lily", "type": "野生与观赏", "reason": "山野卷丹百合常见"},
            {"class": "sunflower", "type": "观赏", "reason": "夏季向日葵花海"},
            {"class": "chinese_rose", "type": "观赏", "reason": "耐寒品种可越冬"},
            {"class": "peony", "type": "观赏", "reason": "耐寒，五月开花"},
            {"class": "herbaceous_peony", "type": "观赏", "reason": "庭院常见宿根花卉"},
        ],
    },
    "西北": {
        "intro": "干旱少雨、日照充足、昼夜温差大，香草与耐旱花卉的天堂",
        "items": [
            {"class": "lavender", "type": "观赏", "reason": "伊犁薰衣草花海"},
            {"class": "sunflower", "type": "观赏", "reason": "夏季大面积种植"},
            {"class": "chrysanthemum", "type": "观赏", "reason": "秋季主打花卉"},
            {"class": "chinese_rose", "type": "观赏", "reason": "抗旱耐晒"},
            {"class": "apricot_blossom", "type": "野生与观赏", "reason": "杏花沟春季胜景"},
            {"class": "peony", "type": "观赏", "reason": "庭院传统名花"},
            {"class": "tulip", "type": "观赏", "reason": "春季公园花展"},
        ],
    },
    "西南": {
        "intro": "立体气候明显、海拔落差大，是中国花卉多样性最丰富的地区",
        "items": [
            {"class": "azalea", "type": "野生与观赏", "reason": "高山杜鹃种类繁多"},
            {"class": "camellia", "type": "野生与观赏", "reason": "云南山茶名满天下"},
            {"class": "lily", "type": "野生与观赏", "reason": "山区野生百合多样"},
            {"class": "hydrangea", "type": "观赏", "reason": "庭院与花园常见"},
            {"class": "peach_blossom", "type": "观赏", "reason": "林芝桃花闻名"},
            {"class": "sakura", "type": "观赏", "reason": "昆明樱花早开"},
            {"class": "lavender", "type": "观赏", "reason": "高原香草园"},
            {"class": "osmanthus", "type": "观赏", "reason": "四季桂常年开花"},
        ],
    },
}


@app.get("/diseases")
def list_diseases(q: Optional[str] = None):
    """花卉病害诊断：按症状关键词（黄叶/白粉/黑斑/小虫…）搜索，不带参数返回全部病害卡。"""
    items = []
    for d in DISEASE_INFO:
        if q:
            hay = " ".join([d["name"], d["symptoms"], d["cause"], " ".join(d["tags"])]).lower()
            if q.lower() not in hay:
                continue
        items.append(d)
    return {"total": len(items), "items": items, "tags": COMMON_SYMPTOM_TAGS}


@app.get("/bloom")
def predict_bloom(cls: str, region: str = "华东"):
    """花期预测：品种基准花期 + 地区修正，给出预估开花时段。region 见返回的 regions 列表。"""
    info = ENCYCLOPEDIA.get(cls.lower())
    if info is None:
        raise HTTPException(status_code=404, detail=f"百科中没有类别 {cls} 的资料")
    adjust = BLOOM_REGIONS.get(region)
    if adjust is None:
        raise HTTPException(status_code=400, detail=f"不支持的地区 {region}，可选：{'、'.join(BLOOM_REGIONS)}")
    return {
        "class": info["class"],
        "name_cn": info["name_cn"],
        "blooming": info["blooming"],
        "seasons": info["seasons"],
        "region": region,
        "adjust": adjust,
        "estimate": f"基准花期 {info['blooming']}；{region}：{adjust}",
        "regions": list(BLOOM_REGIONS.keys()),
    }


@app.get("/regions")
def list_regions():
    """地区花卉推荐：返回 7 大地区的本地常见花卉（class 可直接查百科详情）。"""
    regions = []
    for name, data in REGION_FLOWERS.items():
        items = []
        for it in data["items"]:
            info = ENCYCLOPEDIA.get(it["class"])
            if info is None:
                continue
            items.append(
                {
                    "class": it["class"],
                    "name_cn": info["name_cn"],
                    "type": it["type"],
                    "reason": it["reason"],
                    "blooming": info["blooming"],
                }
            )
        regions.append({"name": name, "intro": data["intro"], "items": items})
    return {"regions": regions}


@app.post("/auth/login")
def login(payload: LoginIn, db: Session = Depends(get_db)):
    """账号密码登录，成功后返回 Bearer 令牌（24 小时有效）。"""
    user = db.query(User).filter(User.username == payload.username.strip()).first()
    if user is None or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=401, detail="用户名或密码错误")
    return {
        "token": make_token(user.username, user.role),
        "user": user_to_dict(user),
    }


@app.get("/auth/me")
def me(user: User = Depends(get_current_user)):
    """返回当前登录用户信息，前端刷新页面时用它恢复登录态。"""
    return user_to_dict(user)


class PasswordIn(BaseModel):
    old_password: str
    new_password: str


@app.post("/auth/password")
def change_password(payload: PasswordIn, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """修改自己的密码：需提供原密码，新密码至少 6 位。"""
    if not verify_password(payload.old_password, user.password_hash):
        raise HTTPException(status_code=400, detail="原密码不正确")
    if len(payload.new_password) < 6:
        raise HTTPException(status_code=400, detail="新密码至少 6 位")
    user.password_hash = hash_password(payload.new_password)
    db.add(user)
    db.commit()
    return {"message": "密码已修改，请用新密码重新登录"}


@app.get("/")
def read_root():
    """根路径：有前端产物就返回页面，否则返回一段说明 JSON。"""
    index_file = os.path.join(FRONTEND_DIST, "index.html")
    if os.path.isfile(index_file):
        return FileResponse(index_file)
    return {"message": "花卉识别服务（MySQL 版）已启动", "docs": "/docs", "classes": class_names}


@app.get("/health")
def health(db: Session = Depends(get_db)):
    """健康检查：返回服务、模型与数据库连接状态。"""
    db_ok = True
    try:
        db.execute(text("SELECT 1"))
    except Exception as e:
        db_ok = f"数据库异常：{e}"
    return {
        "status": "ok",
        "model": MODEL_PATH,
        "arch": arch,
        "device": str(device),
        "classes": class_names,
        "database": DB_URL.split("://", 1)[1].split("@")[-1],
        "database_ok": db_ok,
    }


def run_inference(data: bytes):
    """单张图片推理，返回 (类别, 中文名, 置信度, 耗时ms)；图片无法解析时抛 400。"""
    if not data:
        raise HTTPException(status_code=400, detail="上传文件为空")
    try:
        image = Image.open(io.BytesIO(data))
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="无法解析该图片，请上传 jpg/png 文件")
    start = time.perf_counter()
    img_tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        prob = torch.softmax(model(img_tensor), dim=1)[0]
        confidence, index = torch.max(prob, 0)
    elapsed_ms = (time.perf_counter() - start) * 1000
    pred_name = class_names[index.item()]
    return pred_name, CN_NAMES.get(pred_name, pred_name), float(confidence.item()), elapsed_ms


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """上传一张图片识别（需登录），原图留存并写入 MySQL 后返回。"""
    data = await file.read()
    pred_name, name_cn, confidence, elapsed_ms = run_inference(data)
    image_url = save_upload(data, file.filename or "")

    record = PredictionRecord(
        filename=file.filename or "unknown",
        pred_class=pred_name,
        name_cn=name_cn,
        confidence=confidence,
        elapsed_ms=elapsed_ms,
        user_id=user.id,
        username=user.username,
        image_url=image_url,
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    return {
        "class": pred_name,
        "name_cn": name_cn,
        "confidence": round(confidence, 4),
        "elapsed_ms": round(elapsed_ms, 1),
        "record_id": record.id,
        "image_url": image_url,
    }


@app.post("/predict/batch")
async def predict_batch(
    files: List[UploadFile] = File(...),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """批量识别：一次最多 10 张，逐张推理并各自写库，单张失败不影响其它图片。"""
    if len(files) > 10:
        raise HTTPException(status_code=400, detail="一次最多上传 10 张图片")
    items = []
    for f in files:
        data = await f.read()
        try:
            pred_name, name_cn, confidence, elapsed_ms = run_inference(data)
        except HTTPException as e:
            items.append({"filename": f.filename, "error": e.detail})
            continue
        record = PredictionRecord(
            filename=f.filename or "unknown",
            pred_class=pred_name,
            name_cn=name_cn,
            confidence=confidence,
            elapsed_ms=elapsed_ms,
            user_id=user.id,
            username=user.username,
            image_url=save_upload(data, f.filename or ""),
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        items.append({
            "filename": f.filename,
            "class": pred_name,
            "name_cn": name_cn,
            "confidence": round(confidence, 4),
            "elapsed_ms": round(elapsed_ms, 1),
            "record_id": record.id,
            "image_url": record.image_url,
        })
    return {"total": len(items), "items": items}


@app.get("/records")
def list_records(
    limit: int = 20,
    offset: int = 0,
    cls: Optional[str] = None,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """识别记录：管理员看全部，普通用户只看自己的；支持按类别筛选与分页。"""
    limit = max(1, min(limit, 200))
    offset = max(0, offset)
    query = db.query(PredictionRecord)
    if user.role != "admin":
        query = query.filter(PredictionRecord.user_id == user.id)
    if cls:
        query = query.filter(PredictionRecord.pred_class == cls)
    total = query.count()
    records = query.order_by(PredictionRecord.id.desc()).offset(offset).limit(limit).all()
    return {"total": total, "items": [record_to_dict(r) for r in records]}


@app.get("/records/export")
def export_records(
    cls: Optional[str] = None,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """导出识别记录为 CSV（带 BOM，Excel 打开不乱码）；普通用户只导出自己的。"""
    query = db.query(PredictionRecord)
    if user.role != "admin":
        query = query.filter(PredictionRecord.user_id == user.id)
    if cls:
        query = query.filter(PredictionRecord.pred_class == cls)
    rows = query.order_by(PredictionRecord.id.desc()).all()

    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["ID", "时间", "用户", "文件名", "类别", "中文名", "置信度", "耗时(ms)", "图片地址"])
    for r in rows:
        writer.writerow([
            r.id,
            r.created_at.strftime("%Y-%m-%d %H:%M:%S"),
            r.username or "（历史数据）",
            r.filename,
            r.pred_class,
            r.name_cn,
            f"{r.confidence:.4f}",
            f"{r.elapsed_ms:.1f}",
            r.image_url or "",
        ])
    filename = f"flower_records_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    return Response(
        content=("\ufeff" + buffer.getvalue()).encode("utf-8"),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.delete("/records/{record_id}")
def delete_record(
    record_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """删除记录：管理员可删任意记录，普通用户只能删自己的。"""
    record = db.get(PredictionRecord, record_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"记录 {record_id} 不存在")
    if user.role != "admin" and record.user_id != user.id:
        raise HTTPException(status_code=403, detail="只能删除自己的记录")
    db.delete(record)
    db.commit()
    return {"deleted": record_id}


class BatchDeleteIn(BaseModel):
    ids: List[int]


@app.post("/records/batch-delete")
def batch_delete_records(
    payload: BatchDeleteIn,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """批量删除：管理员可删任意记录，普通用户只能删自己的（不属于自己的会被跳过）。"""
    ids = payload.ids
    if not ids:
        raise HTTPException(status_code=400, detail="请选择要删除的记录")
    query = db.query(PredictionRecord).filter(PredictionRecord.id.in_(ids))
    if user.role != "admin":
        query = query.filter(PredictionRecord.user_id == user.id)
    targets = query.all()
    for record in targets:
        db.delete(record)
    db.commit()
    return {"deleted": len(targets), "requested": len(ids)}


@app.post("/records/clear")
def clear_records(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """清空记录：管理员清空全部并重置自增 ID（下一条从 1 开始）；普通用户只清自己的。"""
    if user.role == "admin":
        db.execute(text("TRUNCATE TABLE predictions"))
        db.commit()
        return {"cleared_all": True}
    count = (
        db.query(PredictionRecord)
        .filter(PredictionRecord.user_id == user.id)
        .delete(synchronize_session=False)
    )
    db.commit()
    return {"deleted": count}


@app.get("/stats")
def stats(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """按类别统计：管理员统计全局，普通用户只统计自己的记录。"""
    query = db.query(
        PredictionRecord.pred_class,
        func.count(PredictionRecord.id),
        func.avg(PredictionRecord.confidence),
    )
    total_query = db.query(func.count(PredictionRecord.id))
    if user.role != "admin":
        query = query.filter(PredictionRecord.user_id == user.id)
        total_query = total_query.filter(PredictionRecord.user_id == user.id)
    rows = query.group_by(PredictionRecord.pred_class).order_by(func.count(PredictionRecord.id).desc()).all()
    total = total_query.scalar()
    return {
        "total_records": total,
        "classes": [
            {
                "class": pred,
                "name_cn": CN_NAMES.get(pred, pred),
                "count": count,
                "avg_confidence": round(float(avg), 4),
            }
            for pred, count, avg in rows
        ],
    }


@app.get("/admin/users")
def list_users(admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    """用户列表（仅管理员），附带每人识别次数。"""
    counts = dict(
        db.query(PredictionRecord.user_id, func.count(PredictionRecord.id))
        .group_by(PredictionRecord.user_id)
        .all()
    )
    users = db.query(User).order_by(User.id).all()
    return {
        "total": len(users),
        "items": [{**user_to_dict(u), "record_count": counts.get(u.id, 0)} for u in users],
    }


@app.post("/admin/users")
def create_user(payload: UserIn, admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    """新增用户（仅管理员），role 只允许 admin / user。"""
    username = payload.username.strip()
    if len(username) < 3:
        raise HTTPException(status_code=400, detail="用户名至少 3 个字符")
    if len(payload.password) < 6:
        raise HTTPException(status_code=400, detail="密码至少 6 位")
    if payload.role not in ("admin", "user"):
        raise HTTPException(status_code=400, detail="角色只能是 admin 或 user")
    if db.query(User).filter(User.username == username).first():
        raise HTTPException(status_code=400, detail=f"用户名 {username} 已存在")
    user = User(username=username, password_hash=hash_password(payload.password), role=payload.role)
    db.add(user)
    db.commit()
    db.refresh(user)
    return user_to_dict(user)


@app.delete("/admin/users/{user_id}")
def delete_user(user_id: int, admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    """删除用户（仅管理员），不能删除自己。"""
    if user_id == admin.id:
        raise HTTPException(status_code=400, detail="不能删除当前登录的账号")
    user = db.get(User, user_id)
    if user is None:
        raise HTTPException(status_code=404, detail=f"用户 {user_id} 不存在")
    db.delete(user)
    db.commit()
    return {"deleted": user_id}


class ResetPasswordIn(BaseModel):
    password: str


@app.post("/admin/users/{user_id}/password")
def reset_user_password(
    user_id: int,
    payload: ResetPasswordIn,
    admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    """管理员重置某个用户的密码（忘记密码时用）。"""
    if len(payload.password) < 6:
        raise HTTPException(status_code=400, detail="密码至少 6 位")
    target = db.get(User, user_id)
    if target is None:
        raise HTTPException(status_code=404, detail=f"用户 {user_id} 不存在")
    target.password_hash = hash_password(payload.password)
    db.add(target)
    db.commit()
    return {"message": f"已重置 {target.username} 的密码"}


# 前端静态资源（js/css）。挂在最后，不影响上面的 /predict 等接口
ASSETS_DIR = os.path.join(FRONTEND_DIST, "assets")
if os.path.isdir(ASSETS_DIR):
    app.mount("/assets", StaticFiles(directory=ASSETS_DIR), name="assets")

# 留存的识别原图，前端表格缩略图直接引用
app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
