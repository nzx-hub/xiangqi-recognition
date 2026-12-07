# -*- coding: utf-8 -*-
"""给合成数据加「棋盘上下文」：把棋子贴到木色棋盘上再裁剪。

动机（一次真实的域偏移）：
    第一版训练样本是「棋子铺满整张 64×64」，而推理时的 crop 来自 B 的外扩裁剪，
    四周有一圈棋盘木纹。模型把这圈木纹当成了“背景”，在棋盘上取到的 crop 里看到木纹就犹豫，
    靠近画面边缘、被压暗的棋子尤其明显（黑方马/车被判成红方）。
    解决办法不是调阈值，而是让训练分布对齐推理分布：一半样本带棋盘上下文、并叠加明暗渐变。
"""
from typing import List

import cv2
import numpy as np

from classify.glyphs import GLYPHS, glyph_mask
from classify.synthesize import (BLACK_INK, RED_INK, _degrade, _paste_glyph, _plate)

WOOD = (58, 104, 150)     # 与 tools/render_board.py 保持一致（BGR）


def _wood_bg(rng: np.random.Generator, size: int) -> np.ndarray:
    base = np.array(WOOD, np.float32) * rng.uniform(0.86, 1.12)
    img = np.ones((size, size, 3), np.float32) * base
    grain = rng.normal(0, 5, (size, size)).astype(np.float32)
    grain = cv2.GaussianBlur(grain, (1, 7), 0)[:, :, None]
    img = img + grain
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    shade = 1.0 + rng.uniform(-0.18, 0.08) * (yy / size) + rng.uniform(-0.10, 0.10) * (xx / size)
    img *= shade[:, :, None]
    return np.clip(img, 0, 255).astype(np.uint8)


def make_piece_in_context(letter: str, rng: np.random.Generator, fonts: List[str],
                          size: int = 64, inset: float = 0.86) -> np.ndarray:
    """棋子 + 一圈棋盘木纹，模拟 B 的外扩裁剪。"""
    s = max(24, int(size * inset))
    char = GLYPHS[letter][int(rng.integers(0, len(GLYPHS[letter])))]
    font = fonts[int(rng.integers(0, len(fonts)))]
    mask = glyph_mask(char, font, px=int(s * 1.6))
    color = RED_INK if letter.isupper() else BLACK_INK

    piece = _plate(rng, s)
    piece = _paste_glyph(piece, mask, color, rng)

    canvas = _wood_bg(rng, size)
    y0 = (size - s) // 2 + int(rng.integers(-2, 3))
    x0 = (size - s) // 2 + int(rng.integers(-2, 3))
    y0 = max(0, min(size - s, y0))
    x0 = max(0, min(size - s, x0))

    yy, xx = np.mgrid[0:s, 0:s]
    disc = ((xx - s / 2) ** 2 + (yy - s / 2) ** 2) <= (s / 2 * 0.99) ** 2
    roi = canvas[y0:y0 + s, x0:x0 + s]
    roi[disc] = piece[disc]

    # 棋盘整体明暗 + 拍摄退化
    canvas = np.clip(canvas.astype(np.float32) * rng.uniform(0.82, 1.15), 0, 255).astype(np.uint8)
    return _degrade(canvas, rng)