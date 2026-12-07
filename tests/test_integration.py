# -*- coding: utf-8 -*-
"""端到端集成测试（C 的验收）：合成棋盘 -> 合规 crop -> 分类 -> 校验 -> FEN。

这一组测试的关键在于：它不依赖 A 与 B。
    tools/render_board 负责造一张合规的正视图（900×1000，含留白）；
    tools/fake_detector 用 ground truth 裁剪出 64×64 的 crop（完全符合接口二）；
    剩下的一切错误，都只能由 C 负责。
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from assembly.fen import to_json
from interfaces import CLASSES
from mocks import INITIAL_FEN
from tools.fake_detector import detect_from_gt
from tools.render_board import render_board

CKPT = os.path.join(ROOT, "assets", "models", "best.pth")
HAS_MODEL = os.path.exists(CKPT)


def _run(seed=0, jitter=1.5, fen=INITIAL_FEN, drop_rate=0.0):
    img, gt = render_board(fen, seed=seed)
    pieces = detect_from_gt(img, gt, jitter=jitter, drop_rate=drop_rate, seed=seed)
    return to_json(pieces, turn="red"), pieces, gt


def test_initial_board_fen():
    if not HAS_MODEL:
        print("  [skip] 缺少 assets/models/best.pth")
        return
    for seed in range(3):
        out, pieces, _ = _run(seed)
        assert out["status"] == "ok", out["errors"]
        assert out["fen"] == INITIAL_FEN, f"seed={seed}\n{out['fen']}\n{INITIAL_FEN}"
        assert len(pieces) == 32


def test_turn_switches_side_token():
    if not HAS_MODEL:
        return
    img, gt = render_board(INITIAL_FEN, seed=5)
    pieces = detect_from_gt(img, gt, seed=5)
    out = to_json(pieces, turn="black")
    assert out["fen"].endswith("b - - 0 1")


def test_missing_king_is_invalid():
    if not HAS_MODEL:
        return
    img, gt = render_board(INITIAL_FEN, seed=0)
    gt2 = [g for g in gt if g["letter"] != "K"]        # 模拟漏检帅
    pieces = detect_from_gt(img, gt2, seed=0)
    out = to_json(pieces, "red")
    assert out["status"] == "invalid"
    assert any(e["code"] == "KING_MISSING" for e in out["errors"]), out["errors"]


def test_dropout_degrades_gracefully():
    if not HAS_MODEL:
        return
    out, _, _ = _run(seed=2, drop_rate=0.15)
    assert out["status"] in ("ok", "invalid")
    assert out["fen"].count("/") == 9, "无论识别成什么样，FEN 都必须是 10 段"
    assert isinstance(out["warnings"], list)


def test_result_is_json_serializable_and_deterministic():
    if not HAS_MODEL:
        return
    import json
    a, _, _ = _run(seed=4)
    b, _, _ = _run(seed=4)
    sa = json.dumps(a, sort_keys=True, ensure_ascii=False)
    sb = json.dumps(b, sort_keys=True, ensure_ascii=False)
    assert sa == sb


def test_empty_board_is_empty_not_error():
    img, gt = render_board("9/9/9/9/9/9/9/9/9/9 w - - 0 1", seed=0)
    pieces = detect_from_gt(img, gt, seed=0)
    out = to_json(pieces, "red")
    assert out["status"] == "empty"
    assert out["fen"] == "9/9/9/9/9/9/9/9/9/9 w - - 0 1"


def test_classifier_indices_align_with_contract():
    if not HAS_MODEL:
        return
    from classify.infer import load_default
    clf = load_default()
    assert list(clf.classes) == list(CLASSES), "权重类别顺序必须与 interfaces.CLASSES 一致"


def _run_all():
    failed, skipped = [], 0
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