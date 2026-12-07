# -*- coding: utf-8 -*-
"""将象棋照片矫正为接口 v1.2 约定的标准正视图。"""

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageOps

from interfaces import (
    BOARD_H,
    BOARD_MARGIN,
    BOARD_W,
    PreprocessError,
    assert_board_img,
)


_GRID_ASPECT = 8.0 / 9.0
_MIN_AREA_RATIO = 0.06
_RED_MIN_PIXELS = 180


def preprocess(image_path: str) -> np.ndarray:
    """读取照片、校正棋盘透视，并返回 1000×900 的 BGR 图像。

    透视目标是网格线四角，四周保留 ``BOARD_MARGIN`` 像素。仅支持红方
    位于照片下方的方向。无法可靠定位棋盘或检测到红方位于上方时抛出
    ``PreprocessError``。
    """
    image = _read_oriented_image(image_path)
    corners, found = _find_grid_corners(image)
    if corners is None:
        raise PreprocessError(
            f"未能可靠定位棋盘网格，找到角点候选 {found}/4；"
            "请确保棋盘四角完整入镜、棋盘清晰且无遮挡"
        )

    target = np.array(
        [
            [BOARD_MARGIN, BOARD_MARGIN],
            [BOARD_W - BOARD_MARGIN, BOARD_MARGIN],
            [BOARD_W - BOARD_MARGIN, BOARD_H - BOARD_MARGIN],
            [BOARD_MARGIN, BOARD_H - BOARD_MARGIN],
        ],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(corners.astype(np.float32), target)
    rectified = cv2.warpPerspective(
        image,
        transform,
        (BOARD_W, BOARD_H),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )

    _check_red_side(rectified)
    if rectified.shape != (BOARD_H, BOARD_W, 3) or rectified.dtype != np.uint8:
        raise PreprocessError(
            f"透视变换输出异常：shape={rectified.shape}, dtype={rectified.dtype}"
        )
    try:
        assert_board_img(rectified)
    except AssertionError as exc:
        raise PreprocessError(f"透视变换输出未通过接口自检：{exc}") from exc
    return rectified


def _read_oriented_image(image_path: str) -> np.ndarray:
    if not isinstance(image_path, (str, Path)) or not str(image_path).strip():
        raise PreprocessError("图片路径为空或类型无效")

    try:
        with Image.open(image_path) as source:
            oriented = ImageOps.exif_transpose(source).convert("RGB")
            image = cv2.cvtColor(np.asarray(oriented), cv2.COLOR_RGB2BGR)
    except (OSError, ValueError, cv2.error) as exc:
        raise PreprocessError(f"图片无法读取或 EXIF 方向处理失败：{exc}") from exc

    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 80:
        raise PreprocessError(f"图片尺寸或通道异常：shape={image.shape}")
    return image


def _find_grid_corners(image: np.ndarray) -> tuple[Optional[np.ndarray], int]:
    """从多种边缘图中寻找最符合棋盘网格长宽比的凸四边形。"""
    height, width = image.shape[:2]
    scale = min(1.0, 1400.0 / max(height, width))
    if scale < 1.0:
        working = cv2.resize(
            image, (int(round(width * scale)), int(round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        working = image

    gray = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edge_maps = [cv2.Canny(blurred, 35, 110), cv2.Canny(blurred, 60, 180)]
    adaptive = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 7
    )
    edge_maps.append(cv2.bitwise_not(adaptive))

    best_corners = None
    best_score = -1.0
    best_count = 0
    min_area = working.shape[0] * working.shape[1] * _MIN_AREA_RATIO

    for edge_map in edge_maps:
        closed = cv2.morphologyEx(
            edge_map, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2
        )
        contours, _ = cv2.findContours(
            closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )
        for contour in contours:
            area = abs(cv2.contourArea(contour))
            if area < min_area:
                continue
            perimeter = cv2.arcLength(contour, True)
            for epsilon in (0.012, 0.018, 0.025, 0.035, 0.05):
                polygon = cv2.approxPolyDP(contour, epsilon * perimeter, True)
                vertex_count = len(polygon)
                if 3 <= vertex_count <= 4:
                    best_count = max(best_count, vertex_count)
                if vertex_count != 4 or not cv2.isContourConvex(polygon):
                    continue

                ordered = _order_corners(polygon.reshape(4, 2).astype(np.float32))
                horizontal = (np.linalg.norm(ordered[1] - ordered[0]) +
                              np.linalg.norm(ordered[2] - ordered[3])) / 2.0
                vertical = (np.linalg.norm(ordered[3] - ordered[0]) +
                            np.linalg.norm(ordered[2] - ordered[1])) / 2.0
                if horizontal <= 0 or vertical <= 0:
                    continue
                aspect = horizontal / vertical
                if not 0.62 <= aspect <= 1.20:
                    continue

                aspect_fit = np.exp(-2.8 * abs(np.log(aspect / _GRID_ASPECT)))
                area_fit = min(area / (working.shape[0] * working.shape[1]), 0.85)
                score = area_fit * aspect_fit
                if score > best_score:
                    best_score = score
                    best_corners = ordered

    if best_corners is None:
        return None, best_count

    best_corners /= scale
    return best_corners.astype(np.float32), 4


def _order_corners(points: np.ndarray) -> np.ndarray:
    """按左上、右上、右下、左下顺序排列四角。"""
    ordered = np.zeros((4, 2), dtype=np.float32)
    sums = points.sum(axis=1)
    differences = np.diff(points, axis=1).reshape(-1)
    ordered[0] = points[np.argmin(sums)]
    ordered[2] = points[np.argmax(sums)]
    ordered[1] = points[np.argmin(differences)]
    ordered[3] = points[np.argmax(differences)]
    return ordered


def _check_red_side(image: np.ndarray) -> None:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    red = cv2.bitwise_or(
        cv2.inRange(hsv, np.array([0, 75, 55]), np.array([12, 255, 255])),
        cv2.inRange(hsv, np.array([168, 75, 55]), np.array([180, 255, 255])),
    )
    margin = BOARD_MARGIN // 2
    grid_red = red[margin:BOARD_H - margin, margin:BOARD_W - margin]
    midpoint = grid_red.shape[0] // 2
    upper_count = int(cv2.countNonZero(grid_red[:midpoint]))
    lower_count = int(cv2.countNonZero(grid_red[midpoint:]))

    if upper_count >= _RED_MIN_PIXELS and upper_count > lower_count * 1.35:
        raise PreprocessError(
            "检测到红方位于画面上方；本期只支持红方在下方，请从红方一侧拍摄"
        )
