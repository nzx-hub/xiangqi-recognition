# -*- coding: utf-8 -*-
"""preprocess 的四根钉子 —— 只锁「输入图 → 输出图」的对外行为。

为什么需要它：``rectify.py`` 有 450 行几何代码，此前 0 个测试；CI 全绿也只
证明了别的模块没问题（``tests/test_classify.py`` 里那个名字很像的
``test_preprocess_matches_contract`` 测的其实是分类器的归一化）。

下面四条都是 v1.2 契约的原文，且都与实现无关：

1. 契约正视图原样喂进去，必须原样出来（交付版曾把它缩到 0.9256 倍、
   平移 (36, 39) 后照常返回）；
2. 三种常见构图（棋盘铺满 / 摆桌面 / 带木框）的照片，矫正后必须等于理想图；
3. 三种该失败的情况必须抛 ``PreprocessError``，而不是返回一张能跑通的烂图；
4. 输出必须本身就是一张合规输入——再喂一次几乎不动（否则说明每调用一次就缩一点）。

度量刻意选「模糊后逐像素差」：它只关心几何是否重合，不惩罚重采样造成的
锐度差异，也不 import 被测模块的任何内部函数，因此实现随便重写都不会误伤。

阈值余量：修复版实测 0.46 / 0.69 / 0.68 / 0.84 / 0.13，交付版实测
19.66 / 46.85 / 57.48 / 48.95 / 5.09。
"""
import os
import sys

import cv2
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from interfaces import BOARD_H, BOARD_W, PreprocessError          # noqa: E402
from mocks import INITIAL_FEN                                     # noqa: E402
from preprocess.rectify import preprocess                         # noqa: E402
from tools.render_board import render_board                       # noqa: E402

MAX_DIFF = 4.0          # 隔着 JPEG 与重采样，修复版实测 <= 0.84，留约 5 倍余量
MAX_IDEMPOTENT = 1.5    # 修复版实测 0.13


def blurred_diff(a: np.ndarray, b: np.ndarray) -> float:
    """两图都糊到只剩几何之后，再比平均像素差；尺寸不同直接判失败。"""
    if a.shape != b.shape:
        return float("inf")
    a = cv2.GaussianBlur(a.astype(np.float32), (0, 0), 2.0)
    b = cv2.GaussianBlur(b.astype(np.float32), (0, 0), 2.0)
    return float(np.abs(a - b).mean())


def write_photo(board, path, pad, background, rng):
    """把正视图放进画布、加一点透视、存成 JPEG —— 一张「假照片」。"""
    if pad:
        canvas = np.full(
            (board.shape[0] + 2 * pad, board.shape[1] + 2 * pad, 3),
            background, np.uint8,
        )
        canvas[pad:pad + board.shape[0], pad:pad + board.shape[1]] = board
    else:
        canvas = board.copy()

    h, w = canvas.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([
        [rng.integers(20, 40), rng.integers(20, 40)],
        [w - rng.integers(20, 40), rng.integers(20, 40)],
        [w - rng.integers(20, 40), h - rng.integers(20, 40)],
        [rng.integers(20, 40), h - rng.integers(20, 40)],
    ])
    matrix = cv2.getPerspectiveTransform(src, dst)
    photo = cv2.warpPerspective(canvas, matrix, (w, h))
    cv2.imwrite(str(path), photo, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return path


@pytest.fixture(scope="module")
def ideal():
    """契约正视图：网格严格落在 (56,56)-(844,944)，红方在下。"""
    image, _ = render_board(INITIAL_FEN, seed=0)
    return image


def test_contract_view_passes_through(tmp_path, ideal):
    """钉子 1：合规输入不能被「再矫正一次」——输出必须与输入重合。"""
    source = tmp_path / "ideal.png"
    cv2.imwrite(str(source), ideal)

    out = preprocess(str(source))

    assert out.shape == (BOARD_H, BOARD_W, 3) and out.dtype == np.uint8
    assert blurred_diff(out, ideal) <= MAX_DIFF, (
        "输出与输入不重合：多半是整体缩放/平移，网格四角没打到契约位置"
    )


@pytest.mark.parametrize(
    "mode,pad,background",
    [
        ("bare", 0, (70, 62, 55)),          # 棋盘铺满，四周无余量
        ("table", 90, (70, 62, 55)),        # 摆在深色桌面上
        ("framed", 44, (58, 104, 150)),     # 带木框
    ],
)
def test_photo_framings_are_rectified(tmp_path, ideal, mode, pad, background):
    """钉子 2：照片矫正后必须等于理想图，不能「选中最外层的框」。"""
    path = write_photo(ideal, tmp_path / f"{mode}.jpg", pad, background,
                       np.random.default_rng(3))

    out = preprocess(str(path))

    assert blurred_diff(out, ideal) <= MAX_DIFF, f"{mode} 构图未被矫正到契约位置"


def test_invalid_inputs_raise_preprocess_error(tmp_path, ideal):
    """钉子 3：三件该失败的事必须显式失败，且失败类型是契约规定的那个。"""
    upside = tmp_path / "upside.jpg"                  # 红方跑到上方
    cv2.imwrite(str(upside), cv2.flip(ideal, 0),
                [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    blank = tmp_path / "blank.jpg"                    # 画面里没有棋盘
    cv2.imwrite(str(blank), np.full((1200, 1000, 3), 118, np.uint8))

    for case in (upside, tmp_path / "no_such.jpg", blank):
        with pytest.raises(PreprocessError):
            preprocess(str(case))


def test_output_is_itself_a_valid_input(tmp_path, ideal):
    """钉子 4：幂等——输出再进一次，结果几乎不动（不允许每次缩一点）。"""
    path = write_photo(ideal, tmp_path / "photo.jpg", 90, (70, 62, 55),
                       np.random.default_rng(3))
    first = preprocess(str(path))

    again = tmp_path / "first_out.png"
    cv2.imwrite(str(again), first)
    second = preprocess(str(again))

    assert blurred_diff(second, first) <= MAX_IDEMPOTENT, (
        "输出不是一张合规输入：再矫正一次又变了，说明第一次就没落到位"
    )
