# -*- coding: utf-8 -*-
"""interfaces.py —— 接口契约 v1.2（冻结文件）

本文件是 A/B/C 三模块之间数据交接的**唯一权威定义**。
- 任何字段、常量、异常的变化都必须走变更流程：群内说明 → 三人确认 →
  兼容新增不升版本、破坏性变更升版本 → 同步 docs/INTERFACE_CHANGELOG.md → 全员 git pull。
- 禁止在自己的 feature 分支里修改本文件后直接合并（CI 会拦截）。
- 三个函数的真实实现在各自模块里，这里只保留签名，便于 import、类型检查与 mock 替身。

契约自检：调用 assert_board_img / assert_pieces，任何违约立即失败，不要静默放过。
"""
from typing import TypedDict, List, Tuple, Optional
import numpy as np

# ==================== 常量（不得私改） ====================
BOARD_W, BOARD_H = 900, 1000        # 宽 900，高 1000
COLS, ROWS = 9, 10                  # 9 列交叉点，10 行交叉点
CROP_SIZE = 64                      # 裁剪小图边长
SCHEMA_VERSION = 1                  # 兼容新增不升；删字段/改语义才升，见 docs/INTERFACE.md

# 网格区距图像边缘的留白（像素）。= 半格，保证最外圈棋子完整可见。
# v1.2 冻结：正视图 900×1000，网格区四角位于 (MARGIN,MARGIN) 与
# (W-MARGIN,H-MARGIN)；x = MARGIN + col*(W-2*MARGIN)/8，y 同理。
# 不再使用 margin=0 的“交点贴边”方案（会把上下边棋子裁掉一半）。
BOARD_MARGIN = 56

MEAN = (0.485, 0.456, 0.406)        # 仅约束 C 内部的归一化口径
STD = (0.229, 0.224, 0.225)

# 类别索引 → FEN 字母。索引顺序一经确定不得更改：模型权重的输出维度与之绑定。
CLASSES = ["K", "A", "B", "N", "R", "C", "P",   # 0-6   红
           "k", "a", "b", "n", "r", "c", "p",   # 7-13  黑
           "background"]                        # 14    仅内部拒识，不写入 JSON

CLASS_NAMES = ["red_king", "red_advisor", "red_bishop", "red_knight", "red_rook",
               "red_cannon", "red_pawn", "black_king", "black_advisor", "black_bishop",
               "black_knight", "black_rook", "black_cannon", "black_pawn", "background"]

# ==================== 异常 ====================
class PreprocessError(Exception):
    """预处理失败：找不到棋盘 / 四角不全 / 透视后面积异常。"""


class DetectError(Exception):
    """检测流程异常（区别于“没检测到棋子”——那种情况应返回 []）。"""


class ClassifyError(Exception):
    """模型加载失败 / 类别数与权重不匹配 / 输入通道数不对。"""


# ==================== 接口 1：A -> B ====================
def preprocess(image_path: str) -> np.ndarray:
    """返回 BGR 三通道标准正视图。

    保证：
        img.shape == (1000, 900, 3)     # numpy 是 (高, 宽, 通道)
        img.dtype == np.uint8
        img[BOARD_MARGIN, BOARD_MARGIN] 对应网格区左上交点
    失败：
        抛 PreprocessError，并在异常信息中写明可定位的原因，
        例如「未检测到棋盘外框，已找到角点 2/4」。
    禁止：
        返回 None；返回灰度图或二值图（后续分类依赖颜色）。
    """
    raise NotImplementedError("真实实现见 preprocess/rectify.py:preprocess")


# ==================== 接口 2：B -> C ====================
class Piece(TypedDict, total=False):
    center_x: int                   # 像素 X，0 <= x < 900
    center_y: int                   # 像素 Y，0 <= y < 1000
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)，四值均为 int
    crop: np.ndarray                # BGR, uint8, (64,64,3)，取自彩色原图
    col: int                        # 0~8，自左向右
    row: int                        # 0~9，自上向下；row=9 为红方底线
    conf: float                     # 可选：分类置信度 0~1，B 阶段可缺省


def detect(board_img: np.ndarray) -> List[Piece]:
    """在正视图上定位全部棋子。

    返回：
        List[Piece]；没检测到棋子返回 []，不得返回 None。
    """
    raise NotImplementedError("真实实现见 detect/locator.py:detect")


# ==================== 接口 3：C -> 对外 ====================
def to_json(pieces: List[Piece], turn: str, classifier=None) -> dict:
    """组装并输出结构化局面。

    turn：
        "red" | "black"。**必填**，调用方必须显式传入——单张照片推不出
        轮到谁走，因此本函数不提供默认值，也不做任何“猜”。

    返回：
        {
          "version": 1,
          "status": "ok" | "empty" | "invalid" | "error",
          "board": [{"col": 0, "row": 9, "piece": "R", "side": "red", "conf": 0.99}, ...],
          "turn": "red",
          "fen": "rnbakabnr/9/1c5c1/... w - - 0 1",
          "errors": [], "warnings": [],
          "meta": {"num_pieces": 2, "rejected": 0}
        }
    失败的语义：
        空棋盘返回 status="empty" 而非抛异常；
        局面不可能存在时返回 status="invalid" 并给出 errors 错误码。
    """
    raise NotImplementedError("真实实现见 assembly/fen.py:to_json")


# ==================== 契约自检（任何模块都可调用） ====================
def assert_board_img(img) -> None:
    if not isinstance(img, np.ndarray):
        raise AssertionError(f"输入必须是 ndarray，实际 {type(img).__name__}")
    if img.shape != (BOARD_H, BOARD_W, 3):
        raise AssertionError(f"shape 应为 (1000, 900, 3)，实际 {img.shape}")
    if img.dtype != np.uint8:
        raise AssertionError(f"dtype 应为 uint8，实际 {img.dtype}")
    if float(img.std()) <= 3.0:
        raise AssertionError("图像近似纯色，可能被转成了灰度图或全黑图")


def assert_pieces(pieces) -> None:
    if pieces is None:
        raise AssertionError("不得返回 None，空结果请返回 []")
    if not isinstance(pieces, (list, tuple)):
        raise AssertionError(f"pieces 必须是 list/tuple，实际 {type(pieces).__name__}")
    for i, p in enumerate(pieces):
        for key in ("center_x", "center_y", "col", "row", "bbox", "crop"):
            if key not in p:
                raise AssertionError(f"第 {i} 枚棋子缺少字段 {key}")

        if not (isinstance(p["col"], int) and isinstance(p["row"], int)):
            raise AssertionError(f"第 {i} 枚棋子 col/row 必须是 int")
        if not (isinstance(p["center_x"], int) and isinstance(p["center_y"], int)):
            raise AssertionError(
                f"第 {i} 枚棋子 center_x/center_y 必须是 int，"
                f"实际 {type(p['center_x']).__name__}/{type(p['center_y']).__name__}")
        if not (0 <= p["col"] < COLS and 0 <= p["row"] < ROWS):
            raise AssertionError(f"第 {i} 枚棋子逻辑坐标越界: col={p['col']}, row={p['row']}")
        # 像素域是半开区间：x=900/y=1000 不是合法像素。
        if not (0 <= p["center_x"] < BOARD_W and 0 <= p["center_y"] < BOARD_H):
            raise AssertionError(
                f"第 {i} 枚棋子中心越界: center=({p['center_x']},{p['center_y']})，"
                f"合法域 0<=x<{BOARD_W}, 0<=y<{BOARD_H}")

        bbox = p["bbox"]
        if not (isinstance(bbox, (tuple, list)) and len(bbox) == 4):
            raise AssertionError(f"第 {i} 枚棋子 bbox 必须是 4 元组 (x,y,w,h)，实际 {bbox!r}")
        if not all(isinstance(v, int) for v in bbox):
            raise AssertionError(f"第 {i} 枚棋子 bbox 四值必须是 int，实际 {bbox!r}")
        x, y, w, h = bbox
        if w <= 0 or h <= 0:
            raise AssertionError(f"第 {i} 枚棋子 bbox 的 w/h 必须为正，实际 {bbox!r}")
        if not (0 <= x and 0 <= y and x + w <= BOARD_W and y + h <= BOARD_H):
            raise AssertionError(f"第 {i} 枚棋子 bbox 越界: {bbox!r}")

        c = p["crop"]
        if getattr(c, "shape", None) != (CROP_SIZE, CROP_SIZE, 3) or c.dtype != np.uint8:
            raise AssertionError(f"第 {i} 枚 crop 违约: {getattr(c, 'shape', None)} / {getattr(c, 'dtype', None)}")

        if "conf" in p:
            conf = p["conf"]
            if not isinstance(conf, (int, float)) or isinstance(conf, bool):
                raise AssertionError(f"第 {i} 枚棋子 conf 必须是 0~1 的 float，实际 {conf!r}")
            if not (0.0 <= float(conf) <= 1.0):
                raise AssertionError(f"第 {i} 枚棋子 conf 越界: {conf!r}")


def assert_turn(turn: str) -> None:
    if turn not in ("red", "black"):
        raise AssertionError(f'turn 只能是 "red" / "black"，实际 {turn!r}')