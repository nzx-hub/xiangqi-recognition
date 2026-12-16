# -*- coding: utf-8 -*-
"""locator.py —— 成员 B 的目标检测实现。

职责（对应《接口契约 v1.2》6.2 节）：
    输入一张已矫正的标准正视图 ``(1000, 900, 3)`` BGR uint8，
    在 9×10 个交叉点上判断哪些位置有棋子，输出合规的 ``List[Piece]``。

实现思路（网格引导 + 传统 CV 基线）：
    棋盘几何在预处理阶段已经被矫正成固定网格（交点坐标由契约公式给定），
    所以这里不需要“在整张图上搜棋子在哪”，而是：
        1. 遍历 9×10 个理论交点；
        2. 在每个交点取一个内圆 + 外围背景环，比较“内圆是否明显比背景亮/成块”；
        3. 命中后用亮像素的灰度质心把中心轻微拉回真实棋子中心；
        4. 映射回最近的逻辑坐标 (col, row)，裁剪 64×64 的彩色小图；
        5. 同一交点只保留一枚（去重）。

说明：
    - ``conf`` 是**检测置信度**（前景与背景的对比强度，0~1），不是分类置信度；
      分类置信度由成员 C 的分类器回填。
    - 阈值集中在下方“可调参数”，真实照片误检/漏检时优先调这里。
    - 本模块不修改契约文件，不返回 None；没检测到棋子返回 []，流程异常抛 DetectError。
"""
from typing import List, Tuple

import cv2
import numpy as np

from interfaces import (
    BOARD_H,
    BOARD_W,
    COLS,
    ROWS,
    CROP_SIZE,
    DetectError,
    assert_board_img,
)
from assembly.board import expected_pixel, step, to_logical

# ==================== 可调参数 ====================
# 棋子直径 / 格距（与 tools/render_board.py 的 PIECE_SIDE 保持一致）
PIECE_RATIO = 0.94
# 判定内圆半径 / 格距：覆盖棋子中心区域
R_IN_RATIO = 0.40
# 背景环外半径 / 格距：作为“本地背景”参考，避开相邻交点
R_BG_RATIO = 0.55
# 内圆比背景环至少亮多少（灰度差），参与置信度打分
BRIGHT_MIN_GAP = 14.0
# 内圆中“明显亮于背景”的像素占比下限：低于它视为纯背景/噪点，直接否决
BRIGHT_RATIO_MIN = 0.30
# 综合检测置信度阈值：达到才认为交点有棋子（0~1）
CONF_MIN = 0.42
# 参与质心计算的最少亮像素，不足则回退到理论交点
MIN_BRIGHT_PIXELS = 20
# 质心相对理论中心允许偏移的上限（格数），超出则截断，防止跑飞
CENTER_SHIFT_LIMIT = 0.35


# ==================== 输入校验 ====================
def _check_input(img: np.ndarray) -> None:
    """按契约自检输入；不合规转成 DetectError，绝不把空图放下去。"""
    try:
        assert_board_img(img)
    except AssertionError as exc:
        raise DetectError(f"检测输入不是合规正视图: {exc}") from exc


# ==================== 单交点分析 ====================
def _analyze_cell(gray: np.ndarray, ex: float, ey: float
                  ) -> Tuple[bool, float, Tuple[float, float]]:
    """判断交点 (ex, ey) 处是否有棋子。

    返回 ``(has_piece, conf, (center_x, center_y))``。
    center 为灰度质心微调后的位置；不可信时回退理论交点。
    """
    h, w = gray.shape
    sx, _ = step()
    r_in = R_IN_RATIO * sx
    r_bg = R_BG_RATIO * sx

    # 只在交点周围的局部窗口内计算，避免整图逐像素建掩膜
    x0 = max(0, int(ex - r_bg - 2))
    x1 = min(w, int(ex + r_bg + 3))
    y0 = max(0, int(ey - r_bg - 2))
    y1 = min(h, int(ey + r_bg + 3))
    patch = gray[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dist = np.sqrt((xx - ex) ** 2 + (yy - ey) ** 2)

    inner = dist <= r_in
    ring = (dist > r_in) & (dist <= r_bg)
    if inner.sum() < 10 or ring.sum() < 10:
        return False, 0.0, (ex, ey)

    g_in = patch[inner]
    g_bg = patch[ring]
    m_in = float(g_in.mean())
    m_bg = float(g_bg.mean())
    gap = m_in - m_bg

    bright_flat = g_in > (m_bg + 18)
    bright_mask = np.zeros(inner.shape, dtype=bool)
    bright_mask[inner] = bright_flat
    bright_ratio = float(bright_flat.mean())

    # 检测置信度：亮度成块占比 60% + 亮度差强度 40%
    conf = 0.6 * bright_ratio + 0.4 * min(gap / 60.0, 1.0)
    conf = float(np.clip(conf, 0.0, 1.0))
    # 成块占比过低（纯背景/噪点）直接否决；否则按综合置信度阈值判定
    has_piece = bright_ratio >= BRIGHT_RATIO_MIN and conf >= CONF_MIN

    # 亮像素灰度质心，轻微修正棋子中心
    center_x, center_y = ex, ey
    if bright_mask.sum() >= MIN_BRIGHT_PIXELS:
        bx = xx[inner & bright_mask].astype(np.float32)
        by = yy[inner & bright_mask].astype(np.float32)
        wgt = patch[inner & bright_mask].astype(np.float32)
        wsum = float(wgt.sum())
        if wsum > 0:
            cx = float((bx * wgt).sum() / wsum)
            cy = float((by * wgt).sum() / wsum)
            sx_g, sy_g = step()
            dx = (cx - ex) / sx_g
            dy = (cy - ey) / sy_g
            if abs(dx) > CENTER_SHIFT_LIMIT:
                cx = ex + CENTER_SHIFT_LIMIT * sx_g * np.sign(dx)
            if abs(dy) > CENTER_SHIFT_LIMIT:
                cy = ey + CENTER_SHIFT_LIMIT * sy_g * np.sign(dy)
            center_x, center_y = cx, cy

    return has_piece, conf, (center_x, center_y)


# ==================== 裁剪（与契约 4.3 节规则一致） ====================
def _crop_piece(img: np.ndarray, cx: int, cy: int, side: int) -> np.ndarray:
    """外扩 10% -> 正方形 -> reflect 补边 -> 64×64 BGR uint8。

    边界棋子用反射补边，不留黑边；裁剪结果取自彩色原图。
    """
    s = int(round(side * 1.10))
    x0, y0 = cx - s // 2, cy - s // 2
    x1, y1 = x0 + s, y0 + s
    pad_l, pad_t = max(0, -x0), max(0, -y0)
    pad_r, pad_b = max(0, x1 - img.shape[1]), max(0, y1 - img.shape[0])
    patch = img[max(0, y0):min(img.shape[0], y1),
               max(0, x0):min(img.shape[1], x1)]
    if pad_l or pad_t or pad_r or pad_b:
        patch = cv2.copyMakeBorder(patch, pad_t, pad_b, pad_l, pad_r,
                                   cv2.BORDER_REFLECT)
    if patch.shape[0] != s or patch.shape[1] != s:
        patch = cv2.copyMakeBorder(
            patch, 0, max(0, s - patch.shape[0]),
            0, max(0, s - patch.shape[1]), cv2.BORDER_REFLECT)
        patch = patch[:s, :s]
    interp = cv2.INTER_AREA if patch.shape[0] >= CROP_SIZE else cv2.INTER_CUBIC
    return cv2.resize(patch, (CROP_SIZE, CROP_SIZE), interpolation=interp)


def _make_bbox(cx: int, cy: int, side: int) -> Tuple[int, int, int, int]:
    """生成不越界的 bbox ``(x, y, w, h)``，四值均为正整数。"""
    x0 = max(0, cx - side // 2)
    y0 = max(0, cy - side // 2)
    x1 = min(BOARD_W, x0 + side)
    y1 = min(BOARD_H, y0 + side)
    return x0, y0, x1 - x0, y1 - y0


# ==================== 主接口 ====================
def detect(board_img: np.ndarray) -> List[dict]:
    """在标准正视图上定位全部棋子，返回 ``List[Piece]``。

    失败语义（契约 3.3 节）：
        - 没有棋子 -> 返回 []，不是 None；
        - 图像非法 / 检测流程异常 -> 抛 DetectError，不用 [] 冒充“没检测到”。
    """
    _check_input(board_img)
    try:
        gray = cv2.cvtColor(board_img, cv2.COLOR_BGR2GRAY)
    except cv2.error as exc:
        raise DetectError(f"灰度转换失败: {exc}") from exc

    try:
        sx, _ = step()
        side = int(round(sx * PIECE_RATIO))
        pieces: List[dict] = []
        seen = set()

        for row in range(ROWS):
            for col in range(COLS):
                ex, ey = expected_pixel(col, row)
                has, conf, (cx, cy) = _analyze_cell(gray, ex, ey)
                if not has:
                    continue

                # 像素中心 -> 最近逻辑坐标；不可信时回退理论交点
                mapped = to_logical(cx, cy)
                if mapped is not None:
                    c, r, _ = mapped
                else:
                    c, r = col, row

                if (c, r) in seen:          # 同一交点去重
                    continue
                seen.add((c, r))

                cx = int(round(min(max(cx, 0), BOARD_W - 1)))
                cy = int(round(min(max(cy, 0), BOARD_H - 1)))
                bbox = _make_bbox(cx, cy, side)
                if bbox[2] <= 0 or bbox[3] <= 0:
                    continue

                crop = _crop_piece(board_img, cx, cy, side)
                pieces.append({
                    "center_x": cx,
                    "center_y": cy,
                    "bbox": bbox,
                    "crop": crop,
                    "col": int(c),
                    "row": int(r),
                    "conf": round(conf, 3),
                })

        return pieces
    except DetectError:
        raise
    except Exception as exc:  # 把未预期异常转成契约异常
        raise DetectError(f"检测流程异常: {exc!r}") from exc
