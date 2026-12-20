# -*- coding: utf-8 -*-
"""B 模块（目标检测）单元测试。

设计原则：
    1. 不依赖 C 的字形渲染 / 分类模型，也不依赖 torch —— B 的测试只测 B；
    2. 测试自带合成棋盘（纯 cv2 绘制），因此在任何装了 opencv 的环境都能跑；
    3. CI 只装了 numpy + pytest 时，整个文件优雅 skip，不会把流水线搞红。

运行：
    python -m pytest tests/test_detect.py -q
"""
import os
import sys

import numpy as np
import pytest

# CI 的依赖清单里可能没有 opencv，缺了就跳过，而不是 ImportError 让 collection 失败
cv2 = pytest.importorskip("cv2", reason="B 模块依赖 opencv-python")
pytest.importorskip("numpy")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import interfaces as I                                    # noqa: E402
from assembly.board import (                              # noqa: E402
    check_coord_consistency,
    expected_pixel,
    step,
)
from detect.locator import detect                         # noqa: E402

WOOD = (58, 104, 150)        # BGR，与项目合成棋盘同一套配色
LINE = (46, 78, 112)
PIECE_BGR = (200, 212, 222)  # 棋子：浅色圆盘（比木板亮，正是检测的判据）


def _make_board(positions, seed: int = 0) -> np.ndarray:
    """画一张合规的正视图：木板 + 网格 + 指定交点上的浅色棋子圆盘。

    positions: [(col, row), ...]
    只用 cv2 + numpy，不碰 classify/ 里的字形渲染。
    """
    rng = np.random.default_rng(seed)
    img = np.ones((I.BOARD_H, I.BOARD_W, 3), np.float32) * np.array(WOOD, np.float32)
    img += rng.normal(0, 4, (I.BOARD_H, I.BOARD_W))[:, :, None]      # 木纹颗粒
    img = np.clip(img, 0, 255).astype(np.uint8)

    x0, y0 = I.BOARD_MARGIN, I.BOARD_MARGIN
    x1, y1 = I.BOARD_W - I.BOARD_MARGIN, I.BOARD_H - I.BOARD_MARGIN
    sx, sy = step()
    for c in range(I.COLS):
        x = int(round(x0 + c * sx))
        cv2.line(img, (x, y0), (x, y1), LINE, 2, cv2.LINE_AA)
    for r in range(I.ROWS):
        y = int(round(y0 + r * sy))
        cv2.line(img, (x0, y), (x1, y), LINE, 2, cv2.LINE_AA)

    radius = int(round(sx * 0.94 / 2))
    for col, row in positions:
        cx, cy = expected_pixel(col, row)
        cv2.circle(img, (int(round(cx)), int(round(cy))), radius, PIECE_BGR, -1, cv2.LINE_AA)
        # 一点点字形的暗色斑，避免棋子是纯色（真实棋子也不会是纯色）
        cv2.circle(img, (int(round(cx)), int(round(cy))), max(2, radius // 4),
                   (60, 60, 60), -1, cv2.LINE_AA)
    return img


INITIAL = [(c, 0) for c in range(9)] + [(1, 2), (7, 2)] \
    + [(c, 3) for c in (0, 2, 4, 6, 8)] \
    + [(c, 6) for c in (0, 2, 4, 6, 8)] \
    + [(1, 7), (7, 7)] + [(c, 9) for c in range(9)]


# ---------- 召回：初始局面 32 枚 ----------
def test_detect_initial_board_recall():
    img = _make_board(INITIAL)
    pieces = detect(img)
    got = {(p["col"], p["row"]) for p in pieces}
    assert got == set(INITIAL), f"漏检 {sorted(set(INITIAL) - got)}，误检 {sorted(got - set(INITIAL))}"


# ---------- 契约字段：全部合规 ----------
def test_detect_pieces_pass_contract():
    img = _make_board(INITIAL)
    pieces = detect(img)
    I.assert_pieces(pieces)                       # 字段 / 类型 / 越界 / crop 形状
    for p in pieces:
        assert check_coord_consistency(p), f"坐标不一致: {p['col']},{p['row']}"
        assert p["crop"].shape == (I.CROP_SIZE, I.CROP_SIZE, 3)
        assert p["crop"].dtype == np.uint8
        x, y, w, h = p["bbox"]
        assert x >= 0 and y >= 0 and x + w <= I.BOARD_W and y + h <= I.BOARD_H


# ---------- 空棋盘：返回 []，不是 None ----------
def test_empty_board_returns_empty_list():
    img = _make_board([])
    pieces = detect(img)
    assert pieces is not None, "空棋盘不得返回 None"
    assert pieces == [], f"空棋盘应返回 []，实际 {len(pieces)} 枚"


# ---------- 边界棋子：bbox 不越界、crop 不留黑边 ----------
def test_edge_pieces_stay_in_frame():
    corners = [(0, 0), (8, 0), (0, 9), (8, 9)]
    img = _make_board(corners)
    pieces = detect(img)
    assert {(p["col"], p["row"]) for p in pieces} == set(corners)
    for p in pieces:
        x, y, w, h = p["bbox"]
        assert x >= 0 and y >= 0 and x + w <= I.BOARD_W and y + h <= I.BOARD_H
        # 反射补边的效果：crop 不应该是大片纯黑
        assert float(p["crop"].mean()) > 30, "边界棋子 crop 疑似补了黑边"


# ---------- 同一交点不得重复 ----------
def test_no_duplicate_positions():
    pieces = detect(_make_board(INITIAL))
    positions = [(p["col"], p["row"]) for p in pieces]
    assert len(positions) == len(set(positions)), "同一交点被重复检测"


# ---------- conf 语义：0~1 的 float ----------
def test_conf_is_valid_probability():
    pieces = detect(_make_board(INITIAL))
    for p in pieces:
        assert isinstance(p["conf"], float)
        assert 0.0 <= p["conf"] <= 1.0


# ---------- 异常语义：非法输入抛 DetectError，不用 [] 冒充 ----------
def test_bad_input_raises_detect_error():
    bad_cases = [
        np.zeros((I.BOARD_H, I.BOARD_W, 3), np.uint8),        # 纯色
        np.zeros((I.BOARD_W, I.BOARD_H, 3), np.uint8),        # 宽高写反
        np.zeros((I.BOARD_H, I.BOARD_W), np.uint8),           # 灰度图
        None,                                                  # 非数组
    ]
    for bad in bad_cases:
        with pytest.raises(I.DetectError):
            detect(bad)
