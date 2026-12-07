# -*- coding: utf-8 -*-
"""assembly 包：坐标装配 / 合法性校验 / FEN 与 JSON 输出（成员 C）。"""
from assembly.board import build_matrix, DuplicatePosError, check_coord_consistency
from assembly.rules import validate
from assembly.fen import to_json, build_fen

__all__ = ["build_matrix", "DuplicatePosError", "check_coord_consistency",
           "validate", "to_json", "build_fen"]