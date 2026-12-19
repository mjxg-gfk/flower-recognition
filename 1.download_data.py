# -*- coding: utf-8 -*-
"""
① 图片采集脚本：驱动本机 Edge 浏览器，抓取 Bing 图片搜索（edge 图片搜索）中的花品种图片。

依赖安装：
    pip install selenium requests

运行方式（在 flower_recognition/ 目录下）：
    python 1.download_data.py

输出目录：
    ./flower_images/<类别文件夹>/001.jpg ...（与 2.split_data.py 的输入约定一致）

说明：
    - 使用 Selenium 驱动本机 Edge（Selenium 4.6+ 会自动下载匹配的 WebDriver）。
    - 搜索源为 Edge 默认的 Bing 图片搜索（cn.bing.com/images）。
    - 重复运行会覆盖重写同编号图片；抓取已限速，请勿调得过快以免被反爬。
"""
import json
import os
import time
from urllib.parse import quote

try:
    from selenium import webdriver
    from selenium.webdriver.common.by import By
    from selenium.webdriver.edge.options import Options as EdgeOptions
    import requests
except ImportError:
    webdriver = None
    requests = None

# ---------- 配置 ----------
SAVE_ROOT = "flower_images"         # 图片保存根目录（相对脚本所在目录）
HEADLESS = False                    # True=后台无界面运行；False=显示浏览器窗口便于观察
MAX_SCROLLS = 10                    # 最多向下滚动次数（加载更多图片）
MAX_IMAGES = 150                    # 每个类别最多下载张数
SCROLL_INTERVAL = 1.5               # 两次滚动之间的等待秒数
IMAGE_INTERVAL = 0.3                # 每张图片下载间隔秒数（限速，防封）
NO_GROWTH_LIMIT = 3                 # 连续 N 次滚动没有新图片则提前结束

# 花品种：英文文件夹名 -> 中文搜索关键词
CATEGORIES = {
    "gardenia": "栀子花",
    "peony": "牡丹",
    "plum": "梅花",
    "rose": "玫瑰",
    "tulip": "郁金香",
}

SEARCH_URL = "https://cn.bing.com/images/search?q={word}"
RESULT_SELECTOR = "a.iusc"          # Bing 图片结果链接，m 属性存原图地址
THUMB_SELECTOR = "img.mimg"         # 备用：结果缩略图
DOWNLOAD_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/116.0.0.0 Safari/537.36",
    "Referer": "https://cn.bing.com/",
}


class EdgeImageSpider:
    """驱动 Edge 浏览器，从 Bing 图片搜索抓取指定花品种的图片。"""

    def __init__(self, word, directory, headless=HEADLESS):
        if webdriver is None:
            raise RuntimeError("未安装 selenium，请先执行：pip install selenium requests")
        self.word = word
        self.directory = directory
        self.i = 0
        os.makedirs(self.directory, exist_ok=True)
        options = EdgeOptions()
        if headless:
            options.add_argument("--headless=new")
            options.add_argument("--disable-gpu")
        options.add_argument("--window-size=1366,2400")
        self.driver = webdriver.Edge(options=options)

    @staticmethod
    def fix_image_url(url):
        """清洗图片地址：去掉占位图、补全协议、统一 https。"""
        if not url or url.startswith("data:"):
            return None
        if url.startswith("//"):
            return "https:" + url
        if url.startswith("http://"):
            return "https://" + url[len("http://"):]
        return url

    def _page_image_urls(self):
        """提取当前页面图片原图地址（Bing: a.iusc 的 m 属性 JSON 里取 murl）。"""
        urls = []
        for a in self.driver.find_elements(By.CSS_SELECTOR, RESULT_SELECTOR):
            m = a.get_attribute("m")
            if m:
                try:
                    info = json.loads(m)
                except (ValueError, TypeError):
                    info = {}
                url = self.fix_image_url(info.get("murl") or info.get("turl"))
                if url:
                    urls.append(url)
            else:
                href = self.fix_image_url(a.get_attribute("href"))
                if href and href.startswith("https://"):
                    urls.append(href)
        # 兜底：直接取缩略图 src
        if not urls:
            for img in self.driver.find_elements(By.CSS_SELECTOR, THUMB_SELECTOR):
                url = self.fix_image_url(img.get_attribute("src") or img.get_attribute("data-src"))
                if url:
                    urls.append(url)
        return urls

    def _scroll_page(self):
        self.driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(SCROLL_INTERVAL)

    def download_image(self, img_url):
        """流式下载一张图片，成功则按 001.jpg 起编号写入。"""
        try:
            resp = requests.get(img_url, headers=DOWNLOAD_HEADERS, timeout=15, stream=True)
            if resp.status_code != 200:
                return
            content_type = resp.headers.get("Content-Type", "")
            if "image" not in content_type:
                return
            self.i += 1
            path = os.path.join(self.directory, f"{self.i:03d}.jpg")
            with open(path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024):
                    f.write(chunk)
            time.sleep(IMAGE_INTERVAL)
        except Exception:
            pass  # 单张失败不影响整体

    def run(self, max_scrolls=MAX_SCROLLS, max_images=MAX_IMAGES):
        print(f"正在打开 Bing 图片搜索：「{self.word}」...")
        self.driver.get(SEARCH_URL.format(word=quote(self.word)))
        time.sleep(2)
        seen = set()
        no_growth = 0
        for _ in range(max_scrolls):
            if self.i >= max_images:
                break
            for url in self._page_image_urls():
                if url in seen or self.i >= max_images:
                    continue
                seen.add(url)
                self.download_image(url)
            before = self.i
            self._scroll_page()
            if self.i == before:
                no_growth += 1
                if no_growth >= NO_GROWTH_LIMIT:
                    break
            else:
                no_growth = 0
        print(f"「{self.word}」爬取完成，共下载 {self.i} 张图片 -> {self.directory}")

    def close(self):
        try:
            self.driver.quit()
        except Exception:
            pass


def main():
    if webdriver is None:
        print("缺少依赖，请先执行：pip install selenium requests")
        return
    script_dir = os.path.dirname(os.path.abspath(__file__))
    save_root = os.path.join(script_dir, SAVE_ROOT)
    for folder, word in CATEGORIES.items():
        try:
            spider = EdgeImageSpider(word, os.path.join(save_root, folder))
        except Exception as e:
            print(f"启动浏览器失败（{word}）：{e}")
            print("提示：请确认已安装 Microsoft Edge，且已执行 pip install selenium requests")
            return
        try:
            spider.run()
        finally:
            spider.close()
    print(f"所有图片爬取完成！图片保存在 ./{SAVE_ROOT}/ 目录下")


if __name__ == "__main__":
    main()
