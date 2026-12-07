# -*- coding: utf-8 -*-
"""局面合法性校验。

边界（务必守住）：
    只判断「这个局面是否可能存在」，不判断「这步棋走得对不对」。
    命中即返回错误码，不抛异常、不静默修正数据——由上层决定重拍还是人工介入。
"""
from typing import List, Tuple

from interfaces import ROWS, COLS

# 单方各兵种上限：帅1 仕2 相2 马2 车2 炮2 兵5
CAP = {"K": 1, "A": 2, "B": 2, "N": 2, "R": 2, "C": 2, "P": 5}
TOTAL_MAX = 32

# 九宫范围：红方 row 7-9，黑方 row 0-2；col 均为 3-5
PALACE = {"red": (7, 9), "black": (0, 2)}


def _in_palace(side: str, col: int, row: int) -> bool:
    lo, hi = PALACE[side]
    return 3 <= col <= 5 and lo <= row <= hi


def validate(board, labeled: List[dict]) -> Tuple[str, List[dict]]:
    """返回 (status, errors)。status 取 "ok" / "invalid"。"""
    errors: List[dict] = []

    # ① 数量上限（按方统计）
    for side in ("red", "black"):
        cnt: dict = {}
        for it in labeled:
            if it["side"] == side:
                cnt[it["piece"]] = cnt.get(it["piece"], 0) + 1
        for letter, cap in CAP.items():
            key = letter if side == "red" else letter.lower()
            n = cnt.get(key, 0)
            if n > cap:
                errors.append({"code": "ROSTER_OVERFLOW",
                               "detail": f"{side} 的 {key} 有 {n} 枚，上限 {cap}"})
    if len(labeled) > TOTAL_MAX:
        errors.append({"code": "ROSTER_OVERFLOW",
                       "detail": f"棋子总数 {len(labeled)} 超过 {TOTAL_MAX}"})

    # ② 单枚棋子的位置约束
    for it in labeled:
        c, r, p = it["col"], it["row"], it["piece"]
        side = it["side"]
        up = p.upper()
        if up in ("K", "A") and not _in_palace(side, c, r):
            errors.append({"code": "PIECE_OUT_OF_RANGE",
                           "detail": f"{p} 出九宫 ({c},{r})"})
        if up == "B":
            if (side == "red" and r < 5) or (side == "black" and r > 4):
                errors.append({"code": "BISHOP_CROSS_RIVER",
                               "detail": f"{p} 过河 ({c},{r})"})
        if up == "P":
            if (side == "red" and r > 6) or (side == "black" and r < 3):
                errors.append({"code": "PAWN_ILLEGAL",
                               "detail": f"{p} 位置非法 ({c},{r})"})

    # ③ 将帅照面 / 缺失
    pos = {}
    for it in labeled:
        if it["piece"] in ("K", "k"):
            pos[it["piece"]] = (it["col"], it["row"])
    if "K" not in pos or "k" not in pos:
        errors.append({"code": "KING_MISSING",
                       "detail": "某一方未识别到帅/将（多为漏检或遮挡）"})
    else:
        (kc, kr), (bc, br) = pos["K"], pos["k"]
        if kc == bc and all(board[r][kc] is None for r in range(min(kr, br) + 1, max(kr, br))):
            errors.append({"code": "KINGS_FACING",
                           "detail": f"第 {kc} 列将帅照面且中间无子"})

    return ("invalid" if errors else "ok"), errors