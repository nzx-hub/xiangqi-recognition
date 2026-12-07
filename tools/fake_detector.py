# -*- coding: utf-8 -*-
"""开发工具：用 ground truth 冒充 B，产出合规的 List[Piece]。

为什么需要它：
    集成时最怕“三方都不对，但不知道是谁不对”。用 GT 裁剪出 crop，
    就把 A（矫正）与 B（定位）的误差归零，剩下的错只可能来自 C（分类/组装）。
    ——这正是设计意图：让 C 的错误可以单独被证明。

真实 B 的差异只有两处：中心点会抖、偶尔漏一枚。这里用 jitter / drop_rate 模拟。
"""
from typing import Dict, List

import cv2
import numpy as np

from assembly.board import expected_pixel, step
from interfaces import CROP_SIZE


def crop_piece(img: np.ndarray, cx: int, cy: int, side: int) -> np.ndarray:
    """按 4.3 节的规则裁剪：长边外扩 10% -> 正方形 -> reflect 补齐 -> 64×64。"""
    s = int(round(side * 1.10))
    x0, y0 = cx - s // 2, cy - s // 2
    x1, y1 = x0 + s, y0 + s
    pad_l, pad_t = max(0, -x0), max(0, -y0)
    pad_r, pad_b = max(0, x1 - img.shape[1]), max(0, y1 - img.shape[0])
    patch = img[max(0, y0):min(img.shape[0], y1), max(0, x0):min(img.shape[1], x1)]
    if pad_l or pad_t or pad_r or pad_b:
        patch = cv2.copyMakeBorder(patch, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REFLECT)
    if patch.shape[0] != s or patch.shape[1] != s:          # 极端情况下再兜一次
        patch = cv2.copyMakeBorder(patch, 0, max(0, s - patch.shape[0]),
                                   0, max(0, s - patch.shape[1]), cv2.BORDER_REFLECT)
        patch = patch[:s, :s]
    interp = cv2.INTER_AREA if patch.shape[0] >= CROP_SIZE else cv2.INTER_CUBIC
    return cv2.resize(patch, (CROP_SIZE, CROP_SIZE), interpolation=interp)


def detect_from_gt(img: np.ndarray, gt: List[Dict], jitter: float = 1.5,
                   drop_rate: float = 0.0, seed: int = 0) -> List[Dict]:
    """返回 List[Piece]（无 label 字段，交给分类器判断）。"""
    rng = np.random.default_rng(seed)
    sx, sy = step()
    side = int(round(sx * 0.94))
    pieces: List[Dict] = []
    for g in gt:
        if drop_rate and rng.random() < drop_rate:
            continue                                    # 模拟漏检
        cx, cy = g["center_x"], g["center_y"]
        if jitter:
            cx += int(round(rng.normal(0, jitter)))
            cy += int(round(rng.normal(0, jitter)))
        crop = crop_piece(img, cx, cy, side)
        pieces.append({
            "center_x": int(cx), "center_y": int(cy),
            "bbox": (cx - side // 2, cy - side // 2, side, side),
            "crop": crop, "col": int(g["col"]), "row": int(g["row"]),
        })
    return pieces


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from mocks import INITIAL_FEN
    from tools.render_board import render_board
    from interfaces import assert_pieces

    img, gt = render_board(INITIAL_FEN)
    ps = detect_from_gt(img, gt)
    assert_pieces(ps)
    print("pieces:", len(ps), "crop:", ps[0]["crop"].shape, ps[0]["crop"].dtype)