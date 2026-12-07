# -*- coding: utf-8 -*-
"""9x10 逻辑棋盘容器与坐标换算。

约定（与 interfaces.py 一致，任何人不得改动）：
    board[row][col]
    row = 0  -> 照片上方，黑方底线
    row = 9  -> 照片下方，红方底线
    col = 0  -> 最左列，col = 8 -> 最右列

几何（v1.2 契约，BOARD_MARGIN=56）：
    网格区四周留 BOARD_MARGIN 像素，保证最外圈棋子完整可见：
        x = MARGIN + col * (W - 2*MARGIN) / (COLS-1)
        y = MARGIN + row * (H - 2*MARGIN) / (ROWS-1)
    MARGIN 固定 56，不要再改成 0（交点贴边会把上下边棋子裁掉一半）。
"""
from typing import List, Optional, Tuple

from interfaces import BOARD_MARGIN, BOARD_H, BOARD_W, COLS, ROWS


class DuplicatePosError(Exception):
    """同一交叉点出现两枚棋子：多由检测去重失败或坐标取整错误导致。"""


def build_matrix(labeled: List[dict]) -> List[List[Optional[str]]]:
    """把带逻辑坐标的棋子列表装配成 10 行 x 9 列的字符矩阵，空位为 None。"""
    board: List[List[Optional[str]]] = [[None] * COLS for _ in range(ROWS)]
    for it in labeled:
        r, c = int(it["row"]), int(it["col"])
        if not (0 <= r < ROWS and 0 <= c < COLS):
            raise ValueError(f"逻辑坐标越界: row={r}, col={c}")
        if board[r][c] is not None:
            raise DuplicatePosError(
                f"({c},{r}) 同时出现 {board[r][c]} 与 {it['piece']}")
        board[r][c] = it["piece"]
    return board


def step() -> Tuple[float, float]:
    """一格在横向/纵向各占多少像素。"""
    return ((BOARD_W - 2 * BOARD_MARGIN) / (COLS - 1),
            (BOARD_H - 2 * BOARD_MARGIN) / (ROWS - 1))


def expected_pixel(col: int, row: int) -> Tuple[float, float]:
    """由逻辑坐标反推理论像素中心（未裁剪），用于 B 交付时的正向断言。"""
    sx, sy = step()
    return (BOARD_MARGIN + col * sx, BOARD_MARGIN + row * sy)


def check_coord_consistency(piece: dict, tolerance: float = 0.5) -> bool:
    """实际像素坐标与期望坐标的偏差是否在 tolerance 个格距内。

    这一条能抓住“整体偏移半格”“上下颠倒”这两类不报错却全盘错位的错误。
    """
    sx, sy = step()
    ex, ey = expected_pixel(piece["col"], piece["row"])
    return abs(piece["center_x"] - ex) / sx <= tolerance and \
           abs(piece["center_y"] - ey) / sy <= tolerance


def to_logical(center_x: float, center_y: float, tolerance: float = 0.4):
    """像素中心 -> (col, row, 偏差格数)。偏差 > tolerance 时返回 None，表示不可信。"""
    sx, sy = step()
    fx = (center_x - BOARD_MARGIN) / sx
    fy = (center_y - BOARD_MARGIN) / sy
    col, row = int(round(fx)), int(round(fy))
    if not (0 <= col < COLS and 0 <= row < ROWS):
        return None
    dev = max(abs(fx - col), abs(fy - row))
    if dev > tolerance:
        return None
    return col, row, dev