# -*- coding: utf-8 -*-
"""classify 包：棋子分类模型（成员 C）。

对外入口（按需导入，避免包初始化时就把 torch 拉起来）：
    from classify.infer import classify_batch, PieceClassifier, load_default
"""
__all__ = ["classify_batch", "PieceClassifier", "load_default"]


def __getattr__(name):
    if name in __all__:
        from classify import infer
        return getattr(infer, name)
    raise AttributeError(name)