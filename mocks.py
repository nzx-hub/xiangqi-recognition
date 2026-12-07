# -*- coding: utf-8 -*-
"""mocks.py —— 开发期假数据（不参与生产链路）

用途：接口冻结后，B 不必等 A，C 不必等 B，各自用这里的假数据把自己的模块跑通。
纪律：本文件里的数值只服务于「结构正确」，不代表真实识别结果。

fake_pieces() 直接返回**完整初始局面**（32 枚），这样空跑出来的 FEN 应该等于
标准初始 FEN —— 这是全项目最硬的一条黄金断言，任何坐标方向/行列颠倒都会当场暴露。
"""
from typing import List, Tuple
import numpy as np

from interfaces import (BOARD_H, BOARD_W, BOARD_MARGIN, CROP_SIZE, CLASSES, COLS, ROWS)

LABEL_TO_INDEX = {c: i for i, c in enumerate(CLASSES)}

INITIAL_FEN = ("rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR"
               " w - - 0 1")

# 标准初始局面：row -> [(col, 字母), ...]
_INITIAL_LAYOUT = {
    0: [(c, p) for c, p in enumerate("rnbakabnr")],
    2: [(1, "c"), (7, "c")],
    3: [(c, "p") for c in (0, 2, 4, 6, 8)],
    6: [(c, "P") for c in (0, 2, 4, 6, 8)],
    7: [(1, "C"), (7, "C")],
    9: [(c, p) for c, p in enumerate("RNBAKABNR")],
}


def fake_board(value: int = 0) -> np.ndarray:
    """一张标准尺寸的全黑图，用来测 B 的检测逻辑与形状断言。

    全黑图会故意让 interfaces.assert_board_img 的「纯色检查」失败——
    这正是它存在的意义：暴露「把空图/灰度图当正视图传下去」的错误。
    需要通过检查的图请用 fake_board_textured()。
    """
    return np.full((BOARD_H, BOARD_W, 3), value, dtype=np.uint8)


def fake_board_textured(seed: int = 0) -> np.ndarray:
    """带轻微纹理的标准正视图：形状、dtype 均合规，可用于端到端空跑。"""
    rng = np.random.default_rng(seed)
    return rng.integers(180, 230, (BOARD_H, BOARD_W, 3), dtype=np.uint8)


def _pixel(col: int, row: int) -> Tuple[int, int]:
    """逻辑坐标 -> 像素中心（含边界留白，与 assembly.board.expected_pixel 一致）。"""
    sx = (BOARD_W - 2 * BOARD_MARGIN) / (COLS - 1)
    sy = (BOARD_H - 2 * BOARD_MARGIN) / (ROWS - 1)
    x = min(max(BOARD_MARGIN + col * sx, CROP_SIZE / 2), BOARD_W - CROP_SIZE / 2)
    y = min(max(BOARD_MARGIN + row * sy, CROP_SIZE / 2), BOARD_H - CROP_SIZE / 2)
    return int(round(x)), int(round(y))


def fake_pieces() -> List[dict]:
    """完整初始局面 32 枚棋子，坐标与像素位置自洽，crop 为 64x64 BGR。"""
    crop = np.full((CROP_SIZE, CROP_SIZE, 3), 200, dtype=np.uint8)
    pieces = []
    for row, items in _INITIAL_LAYOUT.items():
        for col, label in items:
            cx, cy = _pixel(col, row)
            pieces.append({
                "center_x": cx, "center_y": cy,
                "bbox": (cx - CROP_SIZE // 2, cy - CROP_SIZE // 2, CROP_SIZE, CROP_SIZE),
                "crop": crop, "col": col, "row": row, "label": label,
            })
    return pieces


def mock_classifier(pieces: List[dict]) -> List[Tuple[int, float]]:
    """替身分类器：直接读 piece["label"]，模拟 infer.classify_batch 的返回。

    返回 [(类别索引, 置信度), ...]，签名与真实分类器一致，
    因此 to_json(..., classifier=mock_classifier) 能完整跑通组装与校验逻辑。
    """
    out = []
    for p in pieces:
        label = p.get("label")
        idx = LABEL_TO_INDEX.get(label, CLASSES.index("background"))
        out.append((idx, 0.99 if label else 0.30))
    return out