# -*- coding: utf-8 -*-
"""开发工具：按 FEN 渲染一张「正视图」，用于在 A/B 尚未交付时验证 C。

它不是生产代码，只做三件事：
    1) 画一张带留白的棋盘（网格区坐标与 assembly.board 一致）；
    2) 按 FEN 把合成棋子贴到交点上；
    3) 加一点点拍摄退化，让它看起来不像纯 CG。

关键：它同时返回 ground truth（每枚棋子的 col/row/center/bbox/letter），
      fake_detector 直接用它裁剪，从而把 C 的错误与 A/B 的错误隔离开。
"""
from typing import Dict, List, Tuple

import cv2
import numpy as np

from assembly.board import expected_pixel, step
from classify.glyphs import available_fonts
from classify.synthesize import make_piece
from interfaces import BOARD_H, BOARD_MARGIN, BOARD_W, COLS, ROWS

WOOD = (58, 104, 150)          # BGR，暖木色
LINE = (46, 78, 112)
PIECE_SIDE = 0.94              # 棋子直径 / 格距


def parse_fen(fen: str) -> List[List[str]]:
    """只解析前 10 段棋盘部分，返回 board[row][col]，空位为 None。"""
    board: List[List] = []
    for seg in fen.split()[0].split("/"):
        row: List = []
        for ch in seg:
            if ch.isdigit():
                row.extend([None] * int(ch))
            else:
                row.append(ch)
        if len(row) != COLS:
            raise ValueError(f"FEN 行长度错误: {seg} -> {len(row)}")
        board.append(row)
    if len(board) != ROWS:
        raise ValueError(f"FEN 行数错误: {len(board)}")
    return board


def _background(rng: np.random.Generator) -> np.ndarray:
    img = np.ones((BOARD_H, BOARD_W, 3), np.float32) * np.array(WOOD, np.float32)
    # 竖向木纹
    grain = rng.normal(0, 6, (BOARD_H, BOARD_W)).astype(np.float32)
    grain = cv2.GaussianBlur(grain, (1, 9), 0)[:, :, None]
    img += grain
    # 光照不均：左上亮、右下暗
    yy, xx = np.mgrid[0:BOARD_H, 0:BOARD_W].astype(np.float32)
    shade = 1.08 - 0.30 * ((xx / BOARD_W) * 0.5 + (yy / BOARD_H) * 0.5)
    img *= shade[:, :, None]
    return np.clip(img, 0, 255).astype(np.uint8)


def _draw_grid(img: np.ndarray) -> None:
    x0, y0 = BOARD_MARGIN, BOARD_MARGIN
    x1, y1 = BOARD_W - BOARD_MARGIN, BOARD_H - BOARD_MARGIN
    sx, sy = step()
    for c in range(COLS):
        x = int(round(x0 + c * sx))
        cv2.line(img, (x, y0), (x, y1), LINE, 2, cv2.LINE_AA)
    for r in range(ROWS):
        y = int(round(y0 + r * sy))
        cv2.line(img, (x0, y), (x1, y), LINE, 2, cv2.LINE_AA)
    # 九宫斜线
    for r0, r1 in ((0, 2), (7, 9)):
        pa = (int(x0 + 3 * sx), int(y0 + r0 * sy))
        pb = (int(x0 + 5 * sx), int(y0 + r1 * sy))
        pc = (int(x0 + 5 * sx), int(y0 + r0 * sy))
        pd = (int(x0 + 3 * sx), int(y0 + r1 * sy))
        cv2.line(img, pa, pb, LINE, 2, cv2.LINE_AA)
        cv2.line(img, pc, pd, LINE, 2, cv2.LINE_AA)
    cv2.rectangle(img, (x0, y0), (x1, y1), (LINE[0] - 10, LINE[1] - 10, LINE[2] - 10), 3)


def _paste_piece(img: np.ndarray, piece: np.ndarray, cx: int, cy: int) -> None:
    h, w = piece.shape[:2]
    x0, y0 = cx - w // 2, cy - h // 2
    x1, y1 = x0 + w, y0 + h
    if x0 < 0 or y0 < 0 or x1 > img.shape[1] or y1 > img.shape[0]:
        return
    yy, xx = np.mgrid[0:h, 0:w]
    mask = ((xx - w / 2) ** 2 + (yy - h / 2) ** 2) <= (min(h, w) / 2 - 1) ** 2
    roi = img[y0:y1, x0:x1]
    roi[mask] = piece[mask]


def render_board(fen: str, seed: int = 0, photo: bool = True) -> Tuple[np.ndarray, List[Dict]]:
    """返回 (BGR 正视图, ground truth 列表)。"""
    rng = np.random.default_rng(seed)
    fonts = available_fonts()
    board = parse_fen(fen)
    sx, sy = step()
    side = int(round(sx * PIECE_SIDE))

    img = _background(rng)
    _draw_grid(img)

    gt: List[Dict] = []
    for r in range(ROWS):
        for c in range(COLS):
            letter = board[r][c]
            if not letter:
                continue
            cx, cy = expected_pixel(c, r)
            cx, cy = int(round(cx)), int(round(cy))
            piece = make_piece(letter, rng, fonts, size=side)
            _paste_piece(img, piece, cx, cy)
            gt.append({
                "col": c, "row": r, "letter": letter,
                "center_x": cx, "center_y": cy,
                "bbox": (cx - side // 2, cy - side // 2, side, side),
            })

    if photo:
        img = _photo_effect(img, rng)
    return img, gt


def _photo_effect(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = img.astype(np.float32)
    out *= rng.uniform(0.92, 1.06)
    out = np.clip(out + rng.normal(0, 2.5, out.shape), 0, 255).astype(np.uint8)
    out = cv2.GaussianBlur(out, (3, 3), 0.5)
    ok, buf = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else out


if __name__ == "__main__":
    from mocks import INITIAL_FEN
    im, gt = render_board(INITIAL_FEN)
    cv2.imwrite("board_demo.png", im)
    print("saved board_demo.png", im.shape, "pieces:", len(gt))