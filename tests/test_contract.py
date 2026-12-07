# -*- coding: utf-8 -*-
"""契约测试 —— 每次 PR 必须全绿。

对应《接口文档 v1.2》第六章「联调验收标准」10 项检查 + 组装层的硬约束：
    python -m pytest tests -q        # 有 pytest 时
    python tests/test_contract.py    # 没有 pytest 时也能跑
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import interfaces as I
from mocks import fake_board, fake_board_textured, fake_pieces, mock_classifier
from assembly.board import build_matrix, DuplicatePosError, check_coord_consistency
from assembly.fen import to_json, build_fen
from main import recognize

EMPTY_FEN = "9/9/9/9/9/9/9/9/9/9 w - - 0 1"
MOCK_FEN = "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1"


# ---------- 检查项 1：interfaces.py 可导入，三个签名存在 ----------
def test_import_contract():
    assert callable(I.preprocess) and callable(I.detect) and callable(I.to_json)
    assert I.SCHEMA_VERSION == 1
    assert (I.BOARD_W, I.BOARD_H, I.COLS, I.ROWS, I.CROP_SIZE) == (900, 1000, 9, 10, 64)


# ---------- 检查项 2：mocks.py 可用 ----------
def test_board_shape():
    img = fake_board()
    assert img.shape == (1000, 900, 3)
    assert img.dtype == np.uint8
    I.assert_board_img(fake_board_textured())


def test_assert_board_img_rejects_bad_input():
    for bad in (np.zeros((900, 1000, 3), np.uint8),          # 宽高写反
                np.zeros((1000, 900), np.uint8),              # 灰度图
                np.zeros((1000, 900, 3), np.float32),         # dtype 错
                np.zeros((1000, 900, 3), np.uint8)):          # 纯色
        try:
            I.assert_board_img(bad)
        except AssertionError:
            continue
        raise AssertionError(f"应当拒绝的输入被放过了: {bad.shape} {bad.dtype}")


# ---------- 接口二：Piece 契约 ----------
def test_pieces_contract():
    pieces = fake_pieces()
    I.assert_pieces(pieces)
    assert len(pieces) == 32
    assert all(p["crop"].shape == (64, 64, 3) for p in pieces)


def test_assert_pieces_rejects_none_and_bad_coord():
    for bad in (None, [dict(fake_pieces()[0], col=9)]):
        try:
            I.assert_pieces(bad)
        except AssertionError:
            continue
        raise AssertionError("应当拒绝的棋子列表被放过了")


def test_coord_consistency():
    assert check_coord_consistency(fake_pieces()[0]) is True
    shifted = dict(fake_pieces()[0], col=4)        # 坐标与像素位置不匹配
    assert check_coord_consistency(shifted) is False


# ---------- 检查项 3/4：空跑链路通、字段齐全、FEN 正确 ----------
def test_mock_chain():
    out = to_json(fake_pieces(), turn="red", classifier=mock_classifier)
    assert set(out) >= {"version", "status", "board", "turn", "fen", "errors",
                        "warnings", "meta"}
    assert out["status"] == "ok", out["errors"]
    assert out["fen"] == MOCK_FEN, out["fen"]
    assert out["fen"].count("/") == 9               # 必须是 10 段
    assert len(out["board"]) == 32
    assert out["board"][0] == {"col": 0, "row": 0, "piece": "r",
                               "side": "black", "conf": 0.99}
    assert out["meta"]["num_pieces"] == 32


def test_empty_board_is_not_error():
    out = to_json([], turn="red", classifier=mock_classifier)
    assert out["status"] == "empty"
    assert out["board"] == [] and out["fen"] == EMPTY_FEN
    assert out["meta"]["num_pieces"] == 0


def test_json_roundtrip():
    s = json.dumps(to_json(fake_pieces(), turn="black", classifier=mock_classifier),
                   ensure_ascii=False)
    back = json.loads(s)
    assert back["turn"] == "black" and back["fen"].endswith("b - - 0 1")


def test_turn_must_be_explicit_value():
    try:
        to_json(fake_pieces(), turn="white", classifier=mock_classifier)
    except AssertionError:
        return
    raise AssertionError('turn="white" 应被拒绝')


def test_to_json_requires_turn():
    """v1.2 起 turn 必填：不传必须报错，不能静默变成 red。"""
    try:
        to_json(fake_pieces(), classifier=mock_classifier)  # type: ignore[call-arg]
    except TypeError:
        return
    raise AssertionError("to_json 缺 turn 必须抛 TypeError，不能有默认值")


def test_recognize_requires_turn():
    """顶层入口也不能有默认 turn。"""
    try:
        recognize("x.jpg", preprocess_fn=lambda _p: fake_board_textured(),
                  detect_fn=lambda _img: [], classifier=mock_classifier)
    except ValueError:
        return
    raise AssertionError("recognize 缺 turn 必须抛 ValueError")


def test_empty_board_fen_uses_turn():
    out = to_json([], turn="black", classifier=mock_classifier)
    assert out["status"] == "empty"
    assert out["fen"] == "9/9/9/9/9/9/9/9/9/9 b - - 0 1"


def test_piece_center_bounds():
    """像素域是半开区间：900/1000 不是合法像素。"""
    base = dict(fake_pieces()[0])
    for bad in (dict(base, center_x=900), dict(base, center_y=1000)):
        try:
            I.assert_pieces([bad])
        except AssertionError:
            continue
        raise AssertionError(f"应当拒绝越界中心: {bad['center_x']},{bad['center_y']}")


def test_piece_bbox_must_be_in_frame():
    base = dict(fake_pieces()[0])
    for bad in (dict(base, bbox=(-1, 24, 64, 64)),
                dict(base, bbox=(812, 944, 64, 64))):
        try:
            I.assert_pieces([bad])
        except AssertionError:
            continue
        raise AssertionError(f"应当拒绝越界 bbox: {bad['bbox']}")


def test_mock_pieces_keep_edge_pieces_whole():
    """margin=56 时，最外圈棋子的 bbox 必须完整落在图内。"""
    for p in fake_pieces():
        assert p["bbox"][0] >= 0 and p["bbox"][1] >= 0
        assert p["bbox"][0] + p["bbox"][2] <= I.BOARD_W
        assert p["bbox"][1] + p["bbox"][3] <= I.BOARD_H


def test_none_pieces_is_rejected():
    try:
        to_json(None, turn="red")                   # type: ignore[arg-type]
    except ValueError:
        return
    raise AssertionError("None 必须被拒绝，而不是静默返回空")


# ---------- 组装层：落点唯一 / 局面校验 ----------
def test_duplicate_position():
    try:
        build_matrix([{"col": 0, "row": 9, "piece": "R"},
                      {"col": 0, "row": 9, "piece": "N"}])
    except DuplicatePosError:
        return
    raise AssertionError("同一交叉点两枚棋子应报 DuplicatePosError")


def test_kings_facing_is_invalid():
    pieces = [
        {"center_x": 450, "center_y": 100, "bbox": (418, 68, 64, 64),
         "crop": np.full((64, 64, 3), 200, np.uint8), "col": 4, "row": 0, "label": "k"},
        {"center_x": 450, "center_y": 950, "bbox": (418, 918, 64, 64),
         "crop": np.full((64, 64, 3), 200, np.uint8), "col": 4, "row": 9, "label": "K"},
    ]
    out = to_json(pieces, turn="red", classifier=mock_classifier)
    assert out["status"] == "invalid"
    assert any(e["code"] == "KINGS_FACING" for e in out["errors"]), out["errors"]


def test_background_is_rejected_not_written():
    pieces = [{"center_x": 50, "center_y": 950, "bbox": (18, 918, 64, 64),
               "crop": np.full((64, 64, 3), 200, np.uint8),
               "col": 0, "row": 9, "label": "background"}]
    out = to_json(pieces, turn="red", classifier=mock_classifier)
    assert out["board"] == [] and out["meta"]["rejected"] == 1
    assert out["status"] == "empty"


# ---------- 检查项 5：异常路径 ----------
def test_preprocess_error_becomes_json():
    def boom(_path):
        raise I.PreprocessError("未检测到棋盘外框，已找到角点 2/4")

    out = recognize("not_exist.jpg", turn="red", preprocess_fn=boom)
    assert out["status"] == "error"
    assert out["error_code"] == "PREPROCESS_FAILED"
    assert "角点 2/4" in out["detail"]
    assert out["board"] == [] and out["fen"] == ""
    json.dumps(out)                                  # 必须可序列化


def test_error_json_echoes_turn():
    def boom(_path):
        raise I.PreprocessError("未检测到棋盘外框")

    out = recognize("x.jpg", turn="black", preprocess_fn=boom)
    assert out["status"] == "error"
    assert out["turn"] == "black", "错误 JSON 也必须回显调用方的 turn"
    assert out["meta"]["stage"] == "failed"


def test_detect_empty_list():
    out = recognize("x.jpg", turn="red", preprocess_fn=lambda _p: fake_board_textured(),
                    detect_fn=lambda _img: [], classifier=mock_classifier)
    assert out["status"] == "empty"


# ---------- 检查项 6：三人一致（同一输入，结构完全相同） ----------
def test_schema_shape_is_stable():
    a = to_json(fake_pieces(), turn="red", classifier=mock_classifier)
    b = to_json(fake_pieces(), turn="red", classifier=mock_classifier)
    assert json.dumps(a, sort_keys=True, ensure_ascii=False) == \
           json.dumps(b, sort_keys=True, ensure_ascii=False)


def _run_all():
    failed = []
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
        except Exception as e:                       # noqa: BLE001
            failed.append((name, e))
            print(f"  FAIL  {name}: {e!r}")
    print(f"\n{len(tests) - len(failed)}/{len(tests)} passed")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(_run_all())