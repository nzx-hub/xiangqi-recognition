# -*- coding: utf-8 -*-
"""合成数据引擎：不需要拍一张照片，就能生成成千上万个“像真棋子”的样本。

设计要点（与 4.4 节的退化参数表一一对应）：
    1) 先造“棋子本体”（木/骨质圆盘 + 立体明暗），再贴字形；
    2) 再施加「真实拍摄会遇到的退化」：透视、旋转、亮度、色温、模糊、噪声、JPEG、遮挡；
    3) 随机数全部来自传入的 Generator，保证同 seed 可复现。
"""
from typing import List, Tuple

import cv2
import numpy as np

from classify.glyphs import GLYPHS, available_fonts, glyph_mask

SIZE = 64

# 红方字形：朱红偏暗；黑方字形：墨黑偏冷
RED_INK = (38, 42, 178)      # BGR
BLACK_INK = (44, 44, 40)


def _plate(rng: np.random.Generator, size: int) -> np.ndarray:
    """造一枚棋子本体：暖色圆盘 + 径向明暗 + 边缘压暗 + 细噪点。"""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    c = (size - 1) / 2
    r = np.sqrt((xx - c) ** 2 + (yy - c) ** 2) / (size * 0.5)

    base = np.array([rng.uniform(176, 196),      # B
                     rng.uniform(196, 212),      # G
                     rng.uniform(206, 224)],     # R
                    dtype=np.float32)
    shade = 1.06 - 0.30 * r ** 2                 # 中心亮、边缘暗
    shade -= 0.18 * np.clip((r - 0.82) / 0.18, 0, 1) ** 2   # 外圈压暗，形成厚度感

    img = base[None, None, :] * shade[:, :, None]
    img += rng.normal(0, 2.0, img.shape)         # 木纹颗粒
    img = np.clip(img, 0, 255).astype(np.uint8)

    # 圆盘之外当作背景：用周围颜色填充（真实 crop 的外扩区域就是棋盘）
    mask = (r <= 0.99).astype(np.uint8)
    bg = np.array([rng.uniform(120, 150), rng.uniform(140, 165), rng.uniform(155, 180)], np.float32)
    img = np.where(mask[:, :, None] == 1, img, bg[None, None, :]).astype(np.uint8)
    return img


def _paste_glyph(img: np.ndarray, mask: np.ndarray, color, rng: np.random.Generator) -> np.ndarray:
    """把字形掩膜按 alpha 合成到棋子上；color 带轻微色温扰动。"""
    h, w = mask.shape
    size = img.shape[0]
    # 字形占棋子直径的 60%~66%
    target = int(size * rng.uniform(0.60, 0.66))
    m = cv2.resize(mask, (target, target), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((size, size), np.float32)
    y0 = (size - target) // 2 + int(rng.integers(-1, 2))
    x0 = (size - target) // 2 + int(rng.integers(-1, 2))
    y0 = max(0, min(size - target, y0))
    x0 = max(0, min(size - target, x0))
    canvas[y0:y0 + target, x0:x0 + target] = m

    ink = np.clip(np.array(color, np.float32) + rng.uniform(-16, 16, 3), 0, 255)
    a = np.clip(canvas, 0, 1)[:, :, None]
    out = img.astype(np.float32) * (1 - a) + ink[None, None, :] * a
    return np.clip(out, 0, 255).astype(np.uint8)


def _degrade(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """真实拍摄退化：透视、旋转、亮度/对比度、色温、模糊、噪声、JPEG、遮挡。"""
    size = img.shape[0]
    # 透视：模拟斜拍造成的轻微椭圆化
    src = np.float32([[0, 0], [size, 0], [size, size], [0, size]])
    off = rng.uniform(-2.2, 2.2, (4, 2)).astype(np.float32)
    M = cv2.getPerspectiveTransform(src, src + off)
    img = cv2.warpPerspective(img, M, (size, size), borderMode=cv2.BORDER_REFLECT)

    # 旋转
    ang = float(rng.uniform(-8, 8))
    R = cv2.getRotationMatrix2D((size / 2, size / 2), ang, 1.0)
    img = cv2.warpAffine(img, R, (size, size), borderMode=cv2.BORDER_REFLECT)

    # 亮度 / 对比度
    img = np.clip(img.astype(np.float32) * rng.uniform(0.78, 1.22) + rng.uniform(-12, 12), 0, 255)

    # 色温（H 通道微调，但不能把红黑判反）
    hsv = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.int16)
    hsv[:, :, 0] = (hsv[:, :, 0] + int(rng.integers(-4, 5))) % 180
    img = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)

    img = img.astype(np.uint8)
    if rng.random() < 0.7:                       # 模糊
        img = cv2.GaussianBlur(img, (3, 3), float(rng.uniform(0, 0.8)))
    img = np.clip(img.astype(np.float32) + rng.normal(0, rng.uniform(0, 5), img.shape), 0, 255).astype(np.uint8)

    if rng.random() < 0.35:                      # 柔和高光/阴影：用高斯斑，避免方块状伪影
        h, w = img.shape[:2]
        alpha = np.zeros((h, w), np.float32)
        cx, cy = int(rng.integers(0, w)), int(rng.integers(0, h))
        rad = max(4, int(rng.uniform(0.10, 0.20) * w))
        cv2.circle(alpha, (cx, cy), rad, 1.0, -1)
        alpha = cv2.GaussianBlur(alpha, (0, 0), max(2.0, rad / 1.6))
        img = np.clip(img.astype(np.float32) + alpha[:, :, None] * rng.uniform(-45, 50),
                      0, 255).astype(np.uint8)

    if rng.random() < 0.6:                       # JPEG 二次压缩
        q = int(rng.integers(60, 96))
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img


def make_piece(letter: str, rng: np.random.Generator, fonts: List[str], size: int = SIZE) -> np.ndarray:
    """生成一枚棋子样本（BGR, uint8, size×size）。"""
    char = GLYPHS[letter][int(rng.integers(0, len(GLYPHS[letter])))]
    font = fonts[int(rng.integers(0, len(fonts)))]
    mask = glyph_mask(char, font, px=int(size * 1.6))
    color = RED_INK if letter.isupper() else BLACK_INK

    img = _plate(rng, size)
    img = _paste_glyph(img, mask, color, rng)
    return _degrade(img, rng)


def make_background(rng: np.random.Generator, size: int = SIZE) -> np.ndarray:
    """第 15 类：棋盘上的空白/格线/污点，用来训练模型“拒识”。"""
    base = np.array([rng.uniform(150, 200), rng.uniform(175, 215), rng.uniform(185, 225)], np.float32)
    img = np.ones((size, size, 3), np.float32) * base
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    img *= (1.0 - 0.10 * (xx / size))[:, :, None]          # 光照不均
    if rng.random() < 0.5:                                 # 一条格线
        if rng.random() < 0.5:
            x = int(rng.integers(4, size - 4))
            img[:, max(0, x - 1):x + 1] *= 0.55
        else:
            y = int(rng.integers(4, size - 4))
            img[max(0, y - 1):y + 1, :] *= 0.55
    if rng.random() < 0.4:                                 # 污点
        cx, cy = int(rng.integers(0, size)), int(rng.integers(0, size))
        rr = int(rng.integers(2, 7))
        cv2.circle(img, (cx, cy), rr, (int(rng.uniform(90, 150)),) * 3, -1)
    img += rng.normal(0, 5, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    return _degrade_light(img, rng)


def _degrade_light(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    img = np.clip(img.astype(np.float32) * rng.uniform(0.85, 1.15), 0, 255).astype(np.uint8)
    img = np.clip(img.astype(np.float32) + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(img, (3, 3), 0.3)


def make_sample(label: str, rng: np.random.Generator, fonts: List[str], size: int = SIZE) -> np.ndarray:
    """label 为 FEN 字母；"background" 表示拒识类。"""
    if label == "background":
        return make_background(rng, size)
    return make_piece(label, rng, fonts, size)


def dump_dataset(out_dir: str, per_class: int, seed: int = 0, fonts: List[str] = None):
    """把合成样本落盘，便于人工抽查“像不像真棋子”。"""
    import csv
    fonts = fonts or available_fonts()
    if not fonts:
        raise RuntimeError("找不到可用字体，无法渲染字形")
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for letter in list(GLYPHS) + ["background"]:
        d = os.path.join(out_dir, letter if letter != "background" else "_background")
        os.makedirs(d, exist_ok=True)
        for i in range(per_class):
            rng = np.random.default_rng(abs(hash((seed, letter, i))) % (2 ** 32))
            img = make_sample(letter, rng, fonts)
            fn = os.path.join(d, f"{i:04d}.png")
            cv2.imwrite(fn, img)
            rows.append([fn, letter])
    with open(os.path.join(out_dir, "labels.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "label"])
        w.writerows(rows)
    return len(rows)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="生成合成棋子数据集")
    ap.add_argument("--out", default="data/synth")
    ap.add_argument("--per-class", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    n = dump_dataset(a.out, a.per_class, a.seed)
    print(f"生成 {n} 张 -> {a.out}")