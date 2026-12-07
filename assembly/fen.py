# -*- coding: utf-8 -*-
"""组装与输出：List[Piece] -> JSON（含 board / fen / status / warnings）。

分支纪律：
    - 空列表 -> status="empty"，fen 为全空棋盘，不抛异常；
    - 全部被拒识 -> 同样是 empty，但 meta.rejected 会记下数量；
    - 出现合法性错误 -> status="invalid"，fen 照常输出（保留证据）；
    - 任何情况下都返回 dict，绝不返回 None。
"""
from typing import List

from interfaces import COLS, ROWS, SCHEMA_VERSION, CLASSES, assert_turn
from assembly.board import build_matrix
from assembly.rules import validate

LOW_CONF = 0.60
BACKGROUND_IDX = len(CLASSES) - 1


def build_fen(board, turn: str) -> str:
    """逐行扫描 9x10 矩阵，连续空位计数压缩，行间用 / 连接；turn 必填。"""
    rows = []
    for r in range(ROWS):
        seg, empty = [], 0
        for c in range(COLS):
            ch = board[r][c]
            if ch is None:
                empty += 1
            else:
                if empty:
                    seg.append(str(empty))
                    empty = 0
                seg.append(ch)
        if empty:
            seg.append(str(empty))
        rows.append("".join(seg) or "9")
    side = "w" if turn == "red" else "b"
    return "/".join(rows) + f" {side} - - 0 1"


def _red_ratio(crop) -> float:
    """红像素占比，用于「红黑兜底」告警：只提示，不覆盖模型判断。"""
    import cv2
    if crop is None or getattr(crop, "size", 0) == 0:
        return 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    red = (((h < 10) | (h > 170)) & (s > 80) & (v > 40)).mean()
    return float(red)


def _default_classifier():
    from classify.infer import classify_batch
    return classify_batch


def to_json(pieces: List[dict], turn: str, classifier=None) -> dict:
    """pieces + turn -> JSON。turn 必填：单张照片推不出轮到谁走。"""
    assert_turn(turn)
    if pieces is None:
        raise ValueError("pieces 不得为 None，空结果请传 []")
    if not pieces:
        return _empty(turn)

    if classifier is None:
        classifier = _default_classifier()

    preds = classifier(pieces)
    if len(preds) != len(pieces):
        raise ValueError(f"分类器返回 {len(preds)} 条结果，与输入 {len(pieces)} 枚不匹配")

    labeled, warnings = [], []
    for pc, (idx, conf) in zip(pieces, preds):
        if idx == BACKGROUND_IDX:                  # 拒识：不是棋子
            warnings.append(f"rejected@{pc['col']},{pc['row']}: conf={conf:.2f}")
            continue
        letter = CLASSES[idx]
        side = "red" if letter.isupper() else "black"
        conf = round(float(conf), 3)
        labeled.append({
            "col": int(pc["col"]),
            "row": int(pc["row"]),
            "piece": letter,
            "side": side,
            "conf": conf,
        })
        if conf < LOW_CONF:
            warnings.append(f"low_conf@{pc['col']},{pc['row']}: {letter} {conf:.2f}")
        # 红黑兜底：判红但画面几乎无红，或判黑但有大量红像素
        ratio = _red_ratio(pc.get("crop"))
        if (side == "red" and ratio < 0.02) or (side == "black" and ratio > 0.25):
            warnings.append(f"side_mismatch@{pc['col']},{pc['row']}: {letter} red_ratio={ratio:.2f}")

    if not labeled:
        return _empty(turn, rejected=len(pieces), warnings=warnings)

    board = build_matrix(labeled)
    status, errors = validate(board, labeled)
    return {
        "version": SCHEMA_VERSION,
        "status": status,
        "board": labeled,
        "turn": turn,
        "fen": build_fen(board, turn),
        "errors": errors,
        "warnings": warnings,
        "meta": {"num_pieces": len(labeled),
                 "rejected": len(pieces) - len(labeled)},
    }


def _empty(turn: str, rejected: int = 0, warnings=None) -> dict:
    side = "w" if turn == "red" else "b"
    return {
        "version": SCHEMA_VERSION,
        "status": "empty",
        "board": [],
        "turn": turn,
        "fen": "/".join(["9"] * ROWS) + f" {side} - - 0 1",
        "errors": [],
        "warnings": (warnings or []) + ["未识别到有效棋子"],
        "meta": {"num_pieces": 0, "rejected": rejected},
    }