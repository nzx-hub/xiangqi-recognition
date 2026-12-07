# -*- coding: utf-8 -*-
"""main.py —— 端到端入口。永远返回 dict，永远不返回 None，永远不把堆栈抛给用户。

用法：
    python main.py --mock --turn red            # 不依赖 A/B，用假数据跑通整条链路
    python main.py --demo --turn red            # 合成棋盘 + 真分类器
    python main.py photo.jpg --turn black       # 真实链路（需要 A/B 的模块已合入）

turn 必填：单张照片推不出轮到谁走，任何入口都不提供默认值。
"""
import argparse
import json
import logging
import sys

from interfaces import (PreprocessError, DetectError, ClassifyError,
                        SCHEMA_VERSION, assert_turn)
from assembly.fen import to_json

log = logging.getLogger("xiangqi")


def recognize(image_path: str = None, turn: str = None,
              preprocess_fn=None, detect_fn=None, classifier=None,
              mock: bool = False) -> dict:
    """三段串联：预处理 -> 检测 -> 组装。失败一律转成结构化错误 JSON。

    turn 必填；缺省或非法是调用方的编程错误，直接抛异常，不伪装成业务错误。
    """
    if turn is None:
        raise ValueError("turn 必须显式传入：'red' 或 'black'")
    assert_turn(turn)
    try:
        if mock:
            from mocks import fake_pieces, mock_classifier
            pieces = fake_pieces()
            classifier = classifier or mock_classifier
        else:
            if preprocess_fn is None:
                from preprocess.rectify import preprocess as preprocess_fn  # noqa: F811
            if classifier is None:
                try:
                    from classify.infer import classify_batch as classifier
                except ImportError:
                    classifier = None
            img = preprocess_fn(image_path)      # A：失败抛 PreprocessError
            if detect_fn is None:                # 先跑完 A 再导入 B，避免无关的导入错误
                from detect.locator import detect as detect_fn              # noqa: F811
            pieces = detect_fn(img)              # B：无棋子返回 []

        result = to_json(pieces, turn=turn, classifier=classifier)
        result["meta"]["stage"] = "done"
        return result

    except PreprocessError as e:
        log.warning("预处理失败: %s", e)
        return _error("PREPROCESS_FAILED", str(e), "未检测到完整棋盘，请正对棋盘重拍", turn)
    except DetectError as e:
        log.warning("检测失败: %s", e)
        return _error("DETECT_FAILED", str(e), "未识别到棋子，请检查光照或重拍", turn)
    except ClassifyError as e:
        log.warning("分类失败: %s", e)
        return _error("CLASSIFY_FAILED", str(e), "棋子类别无法确定，请更换棋具或重拍", turn)
    except (FileNotFoundError, IsADirectoryError) as e:
        return _error("PREPROCESS_FAILED", f"图片不可读: {e}", "请确认图片路径", turn)
    except ImportError as e:
        return _error("MODULE_NOT_READY", f"缺少模块: {e}",
                      "A/B 模块尚未合入，可先用 python main.py --mock --turn red 空跑", turn)
    except Exception as e:                    # 兜底：不把堆栈抛给用户
        log.exception("未预期错误")
        return _error("INTERNAL_ERROR", repr(e), "系统内部错误，请重试", turn)


def _error(code: str, detail: str, hint: str, turn: str) -> dict:
    return {
        "version": SCHEMA_VERSION,
        "status": "error",
        "error_code": code,
        "detail": detail,
        "hint": hint,
        "board": [],
        "turn": turn,
        "fen": "",
        "errors": [{"code": code, "detail": detail}],
        "warnings": [],
        "meta": {"num_pieces": 0, "rejected": 0, "stage": "failed"},
    }


def demo(fen: str = None, seed: int = 0, turn: str = None, save: str = None) -> dict:
    """不依赖 A/B 的完整演示：造一张合规正视图 -> GT 裁剪 -> 真分类器 -> JSON。

    用途：A/B 还没交付时，证明 C 这一段是通的、可量化的。turn 必填。
    """
    if turn is None:
        raise ValueError("turn 必须显式传入：'red' 或 'black'")
    from mocks import INITIAL_FEN
    from tools.fake_detector import detect_from_gt
    from tools.render_board import render_board

    fen = fen or INITIAL_FEN
    img, gt = render_board(fen, seed=seed)
    pieces = detect_from_gt(img, gt, seed=seed)
    if save:
        import cv2
        cv2.imwrite(save, img)
    return recognize(turn=turn, preprocess_fn=lambda _p: img,
                     detect_fn=lambda _img: pieces)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="象棋识别系统端到端入口")
    ap.add_argument("image", nargs="?", help="棋盘照片路径")
    ap.add_argument("--turn", required=True, choices=["red", "black"],
                    help="当前回合方（单张照片推不出，必须由调用方给出）")
    ap.add_argument("--mock", action="store_true", help="用假数据空跑（假分类器），不依赖任何模块")
    ap.add_argument("--demo", action="store_true",
                    help="合成棋盘 + 真分类器，验证 C 全链路（不依赖 A/B）")
    ap.add_argument("--seed", type=int, default=0, help="--demo 的随机种子")
    ap.add_argument("--fen", default=None, help="--demo 时指定局面，默认初始局面")
    ap.add_argument("--save", default=None, help="--demo 时把合成的正视图存盘")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if not (args.mock or args.demo or args.image):
        ap.error("缺少图片路径；--mock 空跑，--demo 演示 C 全链路")

    if args.demo:
        result = demo(args.fen, args.seed, args.turn, args.save)
    else:
        result = recognize(args.image, turn=args.turn, mock=args.mock)

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] in ("ok", "empty") else 1


if __name__ == "__main__":
    sys.exit(main())