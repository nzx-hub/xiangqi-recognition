# -*- coding: utf-8 -*-
"""成员 B（目标检测）自测脚本。

用途：在合成棋盘上验证 ``detect`` 的召回、误检、坐标一致性与字段合规，
不依赖 torch，也不需要实拍照片。

运行：
    python -m tools.detect_selftest                # 控制台报告
    python -m tools.detect_selftest --save out     # 同时保存标注图到 out/

三类局面（对应契约 6.2 节交付样例）：
    1. 初始局面 32 枚；
    2. 空棋盘 0 枚；
    3. 四角 / 上下边边界棋子。
"""
import argparse
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from assembly.board import check_coord_consistency          # noqa: E402
from interfaces import BOARD_H, BOARD_W, assert_pieces     # noqa: E402
from mocks import INITIAL_FEN                              # noqa: E402
from tools.render_board import render_board               # noqa: E402
from detect.locator import detect                         # noqa: E402

EMPTY_FEN = "9/9/9/9/9/9/9/9/9/9"
# 四角 + 两边中，专门压边界 bbox / 裁剪补边
EDGE_FEN = "r7r/9/9/9/9/9/9/9/9/R7R"


def _evaluate(name: str, fen: str, seed: int = 0):
    img, gt = render_board(fen, seed=seed)
    pieces = detect(img)

    # 契约自检：字段 / 形状 / 越界
    assert_pieces(pieces)
    for p in pieces:
        assert check_coord_consistency(p), f"{name} 坐标不一致: {p['col']},{p['row']}"
        assert p["crop"].shape == (64, 64, 3) and p["crop"].dtype == np.uint8
        x, y, w, h = p["bbox"]
        assert x >= 0 and y >= 0 and x + w <= BOARD_W and y + h <= BOARD_H

    gt_pos = {(g["col"], g["row"]) for g in gt}
    det_pos = {(p["col"], p["row"]) for p in pieces}
    hit = gt_pos & det_pos
    extra = det_pos - gt_pos
    miss = gt_pos - det_pos
    recall = len(hit) / len(gt_pos) if gt_pos else float("nan")
    print(f"[{name}] gt={len(gt_pos)} det={len(det_pos)} hit={len(hit)} "
          f"extra={len(extra)} miss={len(miss)} recall={recall:.2f}")
    if extra:
        print("    误检位置:", sorted(extra))
    if miss:
        print("    漏检位置:", sorted(miss))
    return img, pieces, gt_pos, det_pos


def _draw(img: np.ndarray, pieces) -> np.ndarray:
    out = img.copy()
    for p in pieces:
        x, y, w, h = p["bbox"]
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(out, f"{p['col']},{p['row']}", (x, max(12, y - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="B 模块检测自测")
    ap.add_argument("--save", default=None, help="保存标注图的目录")
    ap.add_argument("--seeds", type=int, default=5, help="初始局面随机种子数")
    args = ap.parse_args(argv)

    if args.save:
        os.makedirs(args.save, exist_ok=True)

    failed = 0
    for seed in range(args.seeds):
        _, pieces, gt_pos, det_pos = _evaluate(f"初始局面 seed={seed}", INITIAL_FEN, seed)
        if gt_pos != det_pos:
            failed += 1
        if args.save:
            img, _, _, _ = _evaluate(f"初始局面 seed={seed}", INITIAL_FEN, seed)
            cv2.imwrite(os.path.join(args.save, f"initial_{seed}.png"), _draw(img, pieces))

    _, empty_pieces, _, _ = _evaluate("空棋盘", EMPTY_FEN, seed=1)
    if len(empty_pieces) != 0:
        failed += 1
        print("    空棋盘应返回 []")

    edge_img, edge_pieces, _, _ = _evaluate("边界棋子", EDGE_FEN, seed=0)
    if args.save:
        cv2.imwrite(os.path.join(args.save, "edge.png"), _draw(edge_img, edge_pieces))

    print("\n结果:", "全部通过" if failed == 0 else f"{failed} 组存在偏差")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
