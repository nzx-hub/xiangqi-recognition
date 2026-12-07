# -*- coding: utf-8 -*-
"""字形素材：把 14 个棋种渲染成掩膜，供合成数据使用。

为什么用字体渲染而不是找字帖：
    - 一副棋只有 32 枚、14 类，实拍覆盖不全；
    - 字体渲染可以一次覆盖简繁两套写法（帅/帥、将/將、车/車、马/馬、炮/砲）；
    - 字形是「类内变化」的主要来源，用字体覆盖它，比让模型硬背一副棋更可靠。
"""
import os
from functools import lru_cache
from typing import List

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# 索引与 interfaces.CLASSES 一一对应（0-6 红，7-13 黑，14 背景）
GLYPHS = {
    "K": ["帅", "帥"],
    "A": ["仕", "士"],
    "B": ["相"],
    "N": ["马", "馬"],
    "R": ["车", "車"],
    "C": ["炮", "砲"],
    "P": ["兵"],
    "k": ["将", "將"],
    "a": ["士", "仕"],
    "b": ["象"],
    "n": ["马", "馬"],
    "r": ["车", "車"],
    "c": ["炮", "砲"],
    "p": ["卒"],
}

# 优先使用字形差异明显的几种字体；找不到就退化为系统默认
FONT_NAMES = ["simhei.ttf", "simsun.ttc", "simkai.ttf", "simfang.ttf",
              "STKAITI.TTF", "msyh.ttc", "FZSTK.TTF", "SIMLI.TTF"]
FONT_NAMES.extend(["NotoSansCJK-Regular.ttc", "NotoSerifCJK-Regular.ttc",
                   "wqy-zenhei.ttc", "PingFang.ttc", "STHeiti Medium.ttc"])
FONT_DIRS = [os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"),
             "/usr/share/fonts", "/System/Library/Fonts", "/Library/Fonts",
             os.path.join(os.path.expanduser("~"), ".fonts")]


def available_fonts() -> List[str]:
    """返回本机可用的字体路径列表（去重、按 FONT_NAMES 优先级排序）。"""
    font_paths = {}
    for directory in FONT_DIRS:
        if not os.path.isdir(directory):
            continue
        for root, _, filenames in os.walk(directory):
            for filename in filenames:
                if filename.lower().endswith((".ttf", ".ttc")):
                    font_paths.setdefault(filename.lower(), os.path.join(root, filename))

    found = [font_paths[name.lower()] for name in FONT_NAMES
             if name.lower() in font_paths]
    if not found:                      # 兜底：扫目录里的任意 ttf/ttc
        found = [path for _, path in sorted(font_paths.items())[:4]]
    return found


@lru_cache(maxsize=64)
def _font(path: str, px: int):
    return ImageFont.truetype(path, px, index=0)


def glyph_mask(char: str, font_path: str, px: int = 96) -> np.ndarray:
    """把单个汉字渲染成 float32 掩膜，取值 0~1，形状 (px, px)，字形居中。"""
    canvas = Image.new("L", (px, px), 0)
    draw = ImageDraw.Draw(canvas)
    font = _font(font_path, int(px * 0.82))
    bbox = draw.textbbox((0, 0), char, font=font)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((px - w) / 2 - bbox[0], (px - h) / 2 - bbox[1]), char, font=font, fill=255)
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    return arr


if __name__ == "__main__":
    fonts = available_fonts()
    print("fonts:", len(fonts))
    for f in fonts:
        print("  ", f)
    for letter, chars in GLYPHS.items():
        m = glyph_mask(chars[0], fonts[0], 64)
        print(letter, chars, "ink=%.3f" % float(m.mean()))
