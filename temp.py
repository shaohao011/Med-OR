#!/usr/bin/env python3
# download_breast_images.py

import os
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin

# --- 配置区 ---
BASE_URL   = "https://librepathology.org"
PAGE_PATH  = "/wiki/Breast_pathology"
SAVE_DIR   = "breast_pathology_images"
HEADERS    = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64)"
}

# 创建保存目录
os.makedirs(SAVE_DIR, exist_ok=True)

def fetch_soup(url: str) -> BeautifulSoup:
    """获取并解析 HTML，返回 BeautifulSoup 对象"""
    resp = requests.get(url, headers=HEADERS, timeout=100)
    resp.raise_for_status()
    return BeautifulSoup(resp.text, "html.parser")

def main():
    # 1. 抓取主页面
    page_url = urljoin(BASE_URL, PAGE_PATH)
    print(f"Fetching main page: {page_url}")
    soup = fetch_soup(page_url)

    # 2. 找到所有缩略图对应的文件描述页链接
    thumb_anchors = soup.select('#mw-content-text .thumb a.image')
    file_pages = [ urljoin(BASE_URL, a['href']) for a in thumb_anchors ]
    print(f"Found {len(file_pages)} file pages.")

    # 3. 逐个访问文件描述页，下载原图
    for fp in file_pages:
        try:
            print(f" Visiting file page: {fp}")
            fsoup = fetch_soup(fp)
            full_link = fsoup.select_one('.fullImageLink a')
            if not full_link or 'href' not in full_link.attrs:
                print("  ⚠️ 原图链接未找到，跳过")
                continue

            img_url = urljoin(BASE_URL, full_link['href'])
            filename = os.path.basename(img_url)
            filepath = os.path.join(SAVE_DIR, filename)

            # 跳过已下载
            if os.path.isfile(filepath):
                print(f"  已存在，跳过: {filename}")
                continue

            # 下载图片
            print(f"  Downloading: {img_url}")
            with requests.get(img_url, headers=HEADERS, stream=True, timeout=10) as img_resp:
                img_resp.raise_for_status()
                with open(filepath, 'wb') as f:
                    for chunk in img_resp.iter_content(chunk_size=8192):
                        f.write(chunk)

            print(f"  ✅ 保存至: {filepath}")

        except Exception as e:
            print(f"  ❌ 下载失败: {e}")

    print("全部下载完成!")

if __name__ == "__main__":
    main()
