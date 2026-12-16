# -*- coding: utf-8 -*-
"""detect 模块（成员 B）：在标准正视图上定位棋子，输出合规的 List[Piece]。

对外只暴露 :func:`detect`；异常类型复用契约里的 ``DetectError``。
"""
from .locator import detect, DetectError

__all__ = ["detect", "DetectError"]
