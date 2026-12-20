# -*- coding: utf-8 -*-
"""将象棋照片矫正为接口 v1.2 约定的标准正视图。

检测策略：**线优先，四边形只提供透视**。

1. 整幅图检测一次直线段（跨通道梯度取最大后再 Canny，避免「亮度接近、色相差别
   大」的棋盘边被漏掉）；轮廓只用来给若干「疑似棋盘」四边形候选，允许退化成
   整张画面；
2. 每个候选展开成矩形后，先量两族线相对坐标轴的残余偏角，用一个仿射把它们矫回
   严格竖直/水平；再把展开图按上下（竖线）/左右（横线）分带各测一次线位，用线序
   线性外推每条线的倾角，按真正的交点求四角——四边形歪 0.5° 不再被放大成十几
   像素的网格误差；
3. 在契约坐标系里给候选打分：19 条线是否落在 56 + k·98.5 / 56 + k·98.67 上，
   线越清晰、越居中，分越高；网格在候选框里明显偏心（说明只是把画面里某段纹理
   当成线）的候选直接否掉；
4. 输出前再跑一次同样的检查，端点偏差超过 6 px 直接抛 ``PreprocessError``，
   把「静默输出错棋谱」变成「显式失败」。

对外契约不变：``preprocess(image_path) -> np.ndarray``，失败一律抛
``PreprocessError``。

已知边界：失焦（≈σ≥1.2）、欠曝（亮度 ≤0.6×）、画面里没有完整棋盘时会显式拒绝；
水平镜像照片（前置摄像头）能过关，但镜像的文字会让下游识别出不可能的局面。
"""

import math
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


_GRID_CELLS_X = 8          # 8 格 → 9 条竖线
_GRID_CELLS_Y = 9          # 9 格 → 10 条横线
_MIN_QUAD_AREA_RATIO = 0.04
_MAX_QUAD_CANDIDATES = 8
_GRID_SPAN_RATIO = 0.55    # 网格跨度至少占候选四边形的 55%
_GRID_MAX_SPAN = 0.97      # 网格必须完整落在候选四边形内部，留一点边框余量
_SQUARE_CELL_TOL = 0.12    # 竖/横格宽比允许偏差
_MAX_INSET = 0.30          # 网格在候选框里允许的留白不对称度上限
_INSET_PENALTY = 2.0       # 排序时对「网格偏心」的惩罚系数
_ALIGN_TOL_PX = 6.0        # 契约允许的网格偏差
_RED_MIN_PIXELS = 180


def preprocess(image_path: str) -> np.ndarray:
    """读取照片、校正棋盘透视，并返回 1000×900 的 BGR 图像。

    透视目标是网格线四角，四周保留 ``BOARD_MARGIN`` 像素。仅支持红方
    位于照片下方的方向。无法可靠定位棋盘或检测到红方位于上方时抛出
    ``PreprocessError``。
    """
    image = _read_oriented_image(image_path)
    corners = _locate_grid_corners(image)
    rectified = _warp_to_contract(image, corners)

    _check_red_side(rectified)
    if rectified.shape != (BOARD_H, BOARD_W, 3) or rectified.dtype != np.uint8:
        raise PreprocessError(
            f"透视变换输出异常：shape={rectified.shape}, dtype={rectified.dtype}"
        )
    try:
        assert_board_img(rectified)
    except AssertionError as exc:
        raise PreprocessError(f"透视变换输出未通过接口自检：{exc}") from exc

    alignment = _contract_alignment(rectified)
    if alignment is None or not alignment["valid"]:
        detail = "无法测出网格结构" if alignment is None else (
            f"最大端点偏差 {alignment['deviation']:.1f} px / "
            f"最大间距差 {alignment['pitch_error']:.2f} px"
        )
        raise PreprocessError(
            f"网格几何自检失败：{detail}，超过契约允许的 "
            f"{_ALIGN_TOL_PX:.0f} px"
        )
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


# --------------------------------------------------------------------- 定位
def _locate_grid_corners(image: np.ndarray) -> np.ndarray:
    """返回原图坐标系下的网格四角（左上、右上、右下、左下）。

    「线优先」：线段整幅图只检测一次，候选四边形只用来提供透视（它歪一点没关系），
    网格本身的朝向与间距由线段自己决定。四边形提供的外框若有 0.5° 的偏差，会在
    展开后由 ``_axis_correction`` 测出来并矫正，不再让那条偏差把投影直方图糊掉。
    """
    working, scale = _downscale(image)
    segments = _detect_segments(working)

    best: Optional[tuple] = None
    hint = None
    for quad in _quad_candidates(working):
        for corners in _grid_corner_candidates(working, quad, segments):
            alignment = _contract_alignment(_warp_to_contract(working, corners))
            if alignment is None:
                continue
            # 棋盘在自身外框里总是「近乎居中」的：外框若是整张画面/照片边框，网格会被
            # 大幅偏向一侧。偏得太多说明这只是把画面里某段纹理当成了网格线，直接否掉，
            # 而不是靠它去和别的候选比分数——比分数时它仍可能胜出（模糊图就是这样）。
            inset = _inset_asymmetry(quad, corners)
            if inset > _MAX_INSET:
                continue
            if hint is None or alignment["deviation"] < hint:
                hint = alignment["deviation"]
            if not alignment["valid"]:
                continue
            alignment = dict(alignment)
            alignment["score"] -= _INSET_PENALTY * inset
            if best is None or alignment["score"] > best[1]["score"]:
                best = (corners, alignment)

    if best is None:
        extra = "" if hint is None else f"（候选网格最小偏差 {hint:.1f} px）"
        raise PreprocessError(
            "未能稳定找到与契约几何一致的 9 条竖线 + 10 条横线；"
            "请确保棋盘四角完整入镜、光线均匀且无遮挡" + extra
        )
    return (best[0] / scale).astype(np.float32)


def _inset_asymmetry(quad: np.ndarray, corners: np.ndarray) -> float:
    """网格四角在候选四边形里的左右/上下留白不对称度（0 表示居中）。

    真实棋盘的网格在棋盘外框内是均匀留白的；若候选外框其实是整张照片，
    网格就会被挤到一侧，不对称度明显变大，正好用来排除这种假候选。
    """
    width = max(1.0, (np.linalg.norm(quad[1] - quad[0]) +
                      np.linalg.norm(quad[2] - quad[3])) / 2.0)
    height = max(1.0, (np.linalg.norm(quad[3] - quad[0]) +
                       np.linalg.norm(quad[2] - quad[1])) / 2.0)
    left = (float(corners[0][0]) - float(quad[0][0])) / width
    right = (float(quad[1][0]) - float(corners[1][0])) / width
    top = (float(corners[0][1]) - float(quad[0][1])) / height
    bottom = (float(quad[3][1]) - float(corners[3][1])) / height
    return float(abs(left - right) + abs(top - bottom))


def _downscale(image: np.ndarray) -> tuple[np.ndarray, float]:
    height, width = image.shape[:2]
    scale = min(1.0, 1400.0 / max(height, width))
    if scale >= 1.0:
        return image, 1.0
    resized = cv2.resize(
        image,
        (int(round(width * scale)), int(round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    return resized, scale


def _warp_to_contract(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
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
    return cv2.warpPerspective(
        image,
        transform,
        (BOARD_W, BOARD_H),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _quad_candidates(image: np.ndarray) -> list[np.ndarray]:
    """收集若干候选四边形（按面积降序），末尾追加整张画面作兜底。"""
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    adaptive = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 41, 8
    )
    edge_maps = [
        cv2.Canny(blurred, 50, 150),
        cv2.Canny(blurred, 80, 200),
        cv2.morphologyEx(adaptive, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)),
    ]

    min_area = height * width * _MIN_QUAD_AREA_RATIO
    found: list[np.ndarray] = []

    for edge_map in edge_maps:
        closed = cv2.morphologyEx(
            edge_map, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2
        )
        contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            if abs(cv2.contourArea(contour)) < min_area:
                continue
            perimeter = cv2.arcLength(contour, True)
            for epsilon in (0.02, 0.04, 0.06):
                polygon = cv2.approxPolyDP(contour, epsilon * perimeter, True)
                if len(polygon) != 4 or not cv2.isContourConvex(polygon):
                    continue
                quad = _order_corners(polygon.reshape(4, 2).astype(np.float32))
                if not _plausible_quad(quad):
                    continue
                if any(np.max(np.abs(quad - other)) < 8.0 for other in found):
                    continue
                found.append(quad)
                break

    found.sort(
        key=lambda q: -abs(cv2.contourArea(q.reshape(-1, 1, 2).astype(np.float32)))
    )
    candidates = found[:_MAX_QUAD_CANDIDATES]
    candidates.append(
        np.array(
            [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
            dtype=np.float32,
        )
    )
    return candidates


def _plausible_quad(quad: np.ndarray) -> bool:
    top = np.linalg.norm(quad[1] - quad[0])
    bottom = np.linalg.norm(quad[2] - quad[3])
    left = np.linalg.norm(quad[3] - quad[0])
    right = np.linalg.norm(quad[2] - quad[1])
    horizontal = (top + bottom) / 2.0
    vertical = (left + right) / 2.0
    if horizontal < 40 or vertical < 40:
        return False
    return 0.40 <= horizontal / vertical <= 2.20


def _grid_corner_candidates(image: np.ndarray, quad: np.ndarray,
                            segments: Optional[list] = None) -> list:
    """一个候选四边形给出两种可能的网格四角：原样展开 / 先矫直两族线。

    矫直只在四边形本身歪了的时候有用（外框被背景色干扰选中时常见）；四边形本来
    就正的时候，矫直反而会被棋子边缘的噪声带偏。两种结果都交回上层，由契约坐标系
    里的 19 条线强度决定用哪个——不在这里替它拍板。
    """
    rect, transform = _warp_quad(image, quad)
    rect_segments = _transform_segments(segments or [], transform)

    attempts = [(rect, transform)]
    correction = _axis_correction(rect, rect_segments)
    if correction is not None and max(abs(float(correction[0, 1])),
                                      abs(float(correction[1, 0]))) > 1e-3:
        corrected, affine = _apply_affine(rect, correction)
        attempts.append((corrected, affine @ transform))

    results = []
    for rectified, mapping in attempts:
        corners = _lattice_corners(rectified, mapping)
        if corners is None:
            continue
        if any(np.max(np.abs(corners - other)) < 0.5 for other in results):
            continue
        results.append(corners)
    return results


def _lattice_corners(rect: np.ndarray, transform: np.ndarray) -> Optional[np.ndarray]:
    """在展开图里找 9 竖 + 10 横的等距梳状结构，反投影回原图坐标。"""
    ink = _ink_mask(rect)
    profile_v = _profile(ink, axis=0)
    profile_h = _profile(ink, axis=1)

    fit_v = _fit_comb(profile_v, _GRID_CELLS_X + 1)
    fit_h = _fit_comb(profile_h, _GRID_CELLS_Y + 1)
    if fit_v is None or fit_h is None:
        return None
    if not 1.0 - _SQUARE_CELL_TOL <= fit_v["spacing"] / fit_h["spacing"] \
            <= 1.0 + _SQUARE_CELL_TOL:
        return None

    lines_v = _refine_lines(profile_v, fit_v, _GRID_CELLS_X + 1)
    lines_h = _refine_lines(profile_h, fit_h, _GRID_CELLS_Y + 1)
    if lines_v is None or lines_h is None:
        return None

    corners_rect = _tilted_corners(ink, fit_v, fit_h, lines_v, lines_h)
    if corners_rect is None:
        corners_rect = _axis_aligned_corners(lines_v, lines_h)
    return cv2.perspectiveTransform(
        corners_rect.reshape(-1, 1, 2), np.linalg.inv(transform)
    ).reshape(-1, 2)


def _axis_aligned_corners(lines_v: np.ndarray, lines_h: np.ndarray) -> np.ndarray:
    return np.array(
        [
            [lines_v[0], lines_h[0]],
            [lines_v[-1], lines_h[0]],
            [lines_v[-1], lines_h[-1]],
            [lines_v[0], lines_h[-1]],
        ],
        dtype=np.float32,
    )


def _measure_lines(profile: np.ndarray, offset: float, spacing: float,
                   count: int) -> tuple[np.ndarray, np.ndarray]:
    """在预测位置 ±spacing/4 内取加权质心，返回 (位置, 强度)。不做等距约束。"""
    base = float(np.median(profile))
    total = int(profile.size)
    radius = max(3, int(spacing) // 4)
    positions = np.zeros(count, dtype=np.float64)
    strengths = np.zeros(count, dtype=np.float64)
    for k in range(count):
        predicted = offset + k * spacing
        low = max(0, int(round(predicted)) - radius)
        high = min(total, int(round(predicted)) + radius + 1)
        window = profile[low:high]
        if window.size == 0:
            positions[k] = predicted
            continue
        weights = np.clip(window - base, 0.0, None)
        strengths[k] = float(window.max())
        if float(weights.sum()) <= 1e-9:
            positions[k] = predicted
            continue
        positions[k] = float(
            (np.arange(low, high, dtype=np.float64) * weights).sum() / weights.sum()
        )
    return positions, strengths


def _line_slopes(ink: np.ndarray, axis: int, fit: dict, count: int) -> np.ndarray:
    """估每条线沿法向的斜率。

    棋盘被轻微倾斜拍摄时，展开图里两族线仍有残余的「扇形」：中间的线基本竖直，
    越靠边的线越斜。只用一个平均位置会把四个角各甩出去半个扇形宽度。这里在两条
    平行带里各测一次线位，差值随线序号线性外推，得到每条线自己的倾角。
    """
    height, width = ink.shape
    low_frac, high_frac = 0.30, 0.70
    if axis == 0:                                   # 竖线：比较上带与下带
        near = ink[:int(height * low_frac), :]
        far = ink[int(height * high_frac):, :]
        near_profile = _profile(near, 0)
        far_profile = _profile(far, 0)
        low_centre = 0.5 * height * low_frac
        high_centre = 0.5 * (height * high_frac + height)
    else:                                           # 横线：比较左带与右带
        near = ink[:, :int(width * low_frac)]
        far = ink[:, int(width * high_frac):]
        near_profile = _profile(near, 1)
        far_profile = _profile(far, 1)
        low_centre = 0.5 * width * low_frac
        high_centre = 0.5 * (width * high_frac + width)

    span = high_centre - low_centre
    if span <= 1e-6:
        return np.zeros(count, dtype=np.float64)

    offset, spacing = float(fit["offset"]), float(fit["spacing"])
    near_pos, near_str = _measure_lines(near_profile, offset, spacing, count)
    far_pos, far_str = _measure_lines(far_profile, offset, spacing, count)

    good = (near_str > 0.30) & (far_str > 0.30)
    indices = np.arange(count, dtype=np.float64)
    delta = far_pos - near_pos
    minimum = max(3, count // 3)
    if int(good.sum()) < minimum:
        return np.zeros(count, dtype=np.float64)

    keep = good.copy()
    weights = np.sqrt(np.clip(near_str[keep] * far_str[keep], 1e-6, None))
    try:
        coef = np.polyfit(indices[keep], delta[keep], 1, w=weights)
    except (np.linalg.LinAlgError, ValueError):
        return np.zeros(count, dtype=np.float64)

    for _ in range(3):
        residual = np.abs(delta - np.polyval(coef, indices))
        residual[~keep] = -1.0
        worst = int(np.argmax(residual))
        if residual[worst] <= 2.5 or int(keep.sum()) <= minimum:
            break
        keep[worst] = False
        weights = np.sqrt(np.clip(near_str[keep] * far_str[keep], 1e-6, None))
        try:
            coef = np.polyfit(indices[keep], delta[keep], 1, w=weights)
        except (np.linalg.LinAlgError, ValueError):
            return np.zeros(count, dtype=np.float64)

    slopes = np.polyval(coef, indices) / span
    if not np.all(np.isfinite(slopes)) or float(np.max(np.abs(slopes))) > 0.2:
        return np.zeros(count, dtype=np.float64)
    return slopes


def _tilted_corners(ink: np.ndarray, fit_v: dict, fit_h: dict,
                    lines_v: np.ndarray, lines_h: np.ndarray) -> Optional[np.ndarray]:
    """用每条线各自的倾角求四个交点；得不到斜率时返回 None。"""
    count_v = _GRID_CELLS_X + 1
    count_h = _GRID_CELLS_Y + 1
    slopes_v = _line_slopes(ink, 0, fit_v, count_v)
    slopes_h = _line_slopes(ink, 1, fit_h, count_h)
    if not np.any(slopes_v) and not np.any(slopes_h):
        return None

    height, width = ink.shape
    points = {}
    for column in (0, count_v - 1):
        for row in (0, count_h - 1):
            x_at_center = float(lines_v[column])
            y_at_center = float(lines_h[row])
            m = float(slopes_v[column])
            n = float(slopes_h[row])
            denominator = 1.0 - m * n
            if abs(denominator) < 1e-6:
                return None
            x = (x_at_center + m * (y_at_center - n * width / 2.0 - height / 2.0)) \
                / denominator
            y = y_at_center + n * (x - width / 2.0)
            points[(column, row)] = (x, y)

    corners = np.array(
        [
            points[(0, 0)],
            points[(count_v - 1, 0)],
            points[(count_v - 1, count_h - 1)],
            points[(0, count_h - 1)],
        ],
        dtype=np.float32,
    )
    if not np.all(np.isfinite(corners)):
        return None
    return corners


def _warp_quad(image: np.ndarray, quad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """把候选四边形展开成宽高比保持的长方形，返回 (展开图, 图像→展开图 的单应)。"""
    top = np.linalg.norm(quad[1] - quad[0])
    bottom = np.linalg.norm(quad[2] - quad[3])
    left = np.linalg.norm(quad[3] - quad[0])
    right = np.linalg.norm(quad[2] - quad[1])
    rect_w = max((top + bottom) / 2.0, 1.0)
    rect_h = max((left + right) / 2.0, 1.0)

    height = 1000
    width = max(240, min(1800, int(round(height * rect_w / rect_h))))
    dst = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32)
    homography = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    rectified = cv2.warpPerspective(
        image, homography, (width, height), flags=cv2.INTER_LINEAR
    )
    return rectified, homography


# ---------------------------------------------------------------- 线优先的几何
def _edge_image(image: np.ndarray) -> np.ndarray:
    """跨通道梯度取最大之后再 Canny。

    只在灰度上求梯度的做法会漏掉「亮度接近、色相差别大」的边界（红棋盘压红桌布
    就是这种）；Lab 的 a/b 通道对颜色差敏感，取三通道梯度幅值的最大值即可保住。
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    magnitude = None
    for channel in range(3):
        gx = cv2.Sobel(lab[:, :, channel], cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(lab[:, :, channel], cv2.CV_32F, 0, 1, ksize=3)
        current = cv2.magnitude(gx, gy)
        magnitude = current if magnitude is None else np.maximum(magnitude, current)
    if magnitude is None:
        return np.zeros(image.shape[:2], np.uint8)

    high = float(np.percentile(magnitude, 99.5))
    scale = high if high > 1e-6 else 1.0
    normalised = np.clip(magnitude / scale * 255.0, 0, 255).astype(np.uint8)
    return cv2.Canny(normalised, 60, 160)


def _detect_segments(image: np.ndarray) -> list:
    """整幅图检测一次直线段，返回 [(x1, y1, x2, y2), ...]。"""
    edges = _edge_image(image)
    height, width = edges.shape[:2]
    short = max(1, min(height, width))

    found: list = []
    seen: set = set()
    for threshold, min_fraction in ((50, 0.09),):
        lines = cv2.HoughLinesP(
            edges,
            1,
            np.pi / 720.0,
            threshold=max(24, int(short * 0.06)),
            minLineLength=max(12, int(short * min_fraction)),
            maxLineGap=max(4, int(short * 0.025)),
        )
        if lines is None:
            continue
        for x1, y1, x2, y2 in lines[:, 0]:
            key = (int(x1) // 6, int(y1) // 6, int(x2) // 6, int(y2) // 6)
            if key in seen:
                continue
            seen.add(key)
            found.append((float(x1), float(y1), float(x2), float(y2)))
    return found


def _transform_segments(segments: list, matrix: np.ndarray) -> list:
    """把线段端点透射到另一个坐标系；落在相机背后的点整段丢弃。"""
    if not segments:
        return []
    matrix = np.asarray(matrix, dtype=np.float64)
    count = len(segments)
    points = np.array(
        [[s[0], s[1], 1.0] for s in segments] + [[s[2], s[3], 1.0] for s in segments],
        dtype=np.float64,
    )
    projected = points @ matrix.T
    w = projected[:, 2]
    if np.any(np.abs(w) < 1e-9):
        return []
    projected = projected[:, :2] / w[:, None]

    out = []
    for i in range(count):
        if w[i] <= 1e-6 or w[i + count] <= 1e-6:
            continue
        out.append((float(projected[i, 0]), float(projected[i, 1]),
                    float(projected[i + count, 0]), float(projected[i + count, 1])))
    return out


def _family_direction(segments: list, target: tuple,
                      tolerance_deg: float = 14.0) -> Optional[tuple]:
    """按角度把线段归到一族，返回该族长度加权平均单位方向。

    端点顺序由 Hough 决定，同一条线可能是 ``(x1,y1)->(x2,y2)`` 也可能是反向；
    因此用「与目标方向的夹角」判断归属，并把每个方向翻到与目标同侧再平均，
    避免 0° 与 179° 在向量平均里互相抵消。
    """
    target_x, target_y = target
    target_norm = math.hypot(target_x, target_y)
    if target_norm < 1e-9:
        return None
    target_x, target_y = target_x / target_norm, target_y / target_norm

    sum_x = 0.0
    sum_y = 0.0
    total_weight = 0.0
    used = 0
    limit = math.cos(math.radians(tolerance_deg))
    for x1, y1, x2, y2 in segments:
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if length < 4.0:
            continue
        ux, uy = dx / length, dy / length
        if ux * target_x + uy * target_y < 0.0:
            ux, uy = -ux, -uy
        if ux * target_x + uy * target_y < limit:
            continue
        sum_x += ux * length
        sum_y += uy * length
        total_weight += length
        used += 1

    if used < 3 or total_weight <= 1e-9:
        return None
    norm = math.hypot(sum_x, sum_y)
    if norm < 1e-9:
        return None
    return sum_x / norm, sum_y / norm


def _axis_correction(rect: np.ndarray, segments: list) -> Optional[np.ndarray]:
    """量两族线相对坐标轴的偏角，返回把它们矫回严格水平/竖直的仿射矩阵。

    仿射保「共线」与「等距」，所以先把方向矫直、再找等距梳状结构，两者不冲突。
    偏角超过约 8° 时拒绝，避免把完全跑偏的候选强行拉正。
    """
    if len(segments) < 6:
        return None
    height, width = rect.shape[:2]
    inside = []
    for x1, y1, x2, y2 in segments:
        mid_x, mid_y = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        if -0.2 * width <= mid_x <= 1.2 * width and -0.2 * height <= mid_y <= 1.2 * height:
            inside.append((x1, y1, x2, y2))
    if len(inside) < 6:
        return None

    vertical = _family_direction(inside, (0.0, 1.0))
    horizontal = _family_direction(inside, (1.0, 0.0))
    if vertical is None or horizontal is None:
        return None

    vx, vy = vertical
    hx, hy = horizontal
    if abs(vy) < 0.25 or abs(hx) < 0.25:
        return None

    shear = np.array(
        [[1.0, -vx / vy, 0.0], [-hy / hx, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    if abs(float(shear[0, 1])) > 0.14 or abs(float(shear[1, 0])) > 0.14:
        return None
    return shear


def _apply_affine(image: np.ndarray, matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """应用仿射并把整幅内容平移进新画布，返回 (结果图, 含平移的 3×3 矩阵)。"""
    height, width = image.shape[:2]
    corners = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32)
    mapped = cv2.transform(corners.reshape(1, -1, 2), matrix[:2]).reshape(-1, 2)
    minimum = mapped.min(axis=0)
    maximum = mapped.max(axis=0)
    size = (int(math.ceil(float(maximum[0] - minimum[0]))),
            int(math.ceil(float(maximum[1] - minimum[1]))))
    size = (max(8, size[0]), max(8, size[1]))

    full = np.array(
        [[matrix[0, 0], matrix[0, 1], -minimum[0]],
         [matrix[1, 0], matrix[1, 1], -minimum[1]],
         [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    rectified = cv2.warpAffine(
        image, full[:2], size, flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rectified, full


def _ink_mask(image: np.ndarray) -> np.ndarray:
    """深色细线掩膜：网格线在各行/列上的占比远高于棋子。"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 10
    )


def _profile(ink: np.ndarray, axis: int) -> np.ndarray:
    """沿 axis 求深色像素占比，得到 1 维投影直方图。

    边缘两像素强制清零：透视展开时边缘常出现 ``BORDER_REPLICATE`` 造成的
    暗带，那不是网格线，留着会让整组线偏移一格也拿高分。
    """
    line = (ink > 0).astype(np.float32).mean(axis=axis)
    kernel = np.ones(3, dtype=np.float32) / 3.0
    line = np.convolve(line, kernel, mode="same")
    line[:2] = 0.0
    line[-2:] = 0.0
    return line


def _fit_comb(profile: np.ndarray, count: int) -> Optional[dict]:
    """在投影直方图里搜索等距梳状结构：count 条线 + 固定间距。"""
    total = int(profile.size)
    gaps = count - 1
    if total < gaps * 8:
        return None

    low = max(2, int(np.floor(total * _GRID_SPAN_RATIO / gaps)))
    high = max(low, int(np.floor(total * _GRID_MAX_SPAN / gaps)))
    positions = np.arange(count)

    best = None
    for spacing in range(low, high + 1):
        span = gaps * spacing
        if span > total:
            break
        offsets = np.arange(0, total - span + 1)
        index_on = offsets[:, None] + positions[None, :] * spacing
        index_mid = index_on + spacing // 2
        inside = (index_mid < total).all(axis=1)
        if not inside.any():
            continue
        index_on = index_on[inside]
        index_mid = index_mid[inside]
        offsets = offsets[inside]
        on = profile[index_on].mean(axis=1)
        mid = profile[index_mid].mean(axis=1)
        scores = on - 0.6 * mid
        best_index = int(np.argmax(scores))
        if best is None or scores[best_index] > best["score"]:
            best = {
                "score": float(scores[best_index]),
                "offset": int(offsets[best_index]),
                "spacing": int(spacing),
            }
    return best


def _refine_lines(profile: np.ndarray, fit: dict, count: int) -> Optional[np.ndarray]:
    """在预测位置附近做加权质心，再用鲁棒直线拟合排出等距线位。

    最外两条线常被棋子压住（初始局面后排满子），其质心会被拉偏；因此先测
    原始位置，再剔除明显离群的线，用剩下的线拟合「起点 + 步长」后外推端点。
    """
    spacing = fit["spacing"]
    offset = fit["offset"]
    total = int(profile.size)
    if offset + spacing * (count - 1) >= total:
        return None

    base = float(np.median(profile))
    measured = np.zeros(count, dtype=np.float64)
    strength = np.zeros(count, dtype=np.float64)
    for k in range(count):
        predicted = offset + k * spacing
        radius = max(2, spacing // 4)
        low = max(0, int(round(predicted)) - radius)
        high = min(total, int(round(predicted)) + radius + 1)
        window = profile[low:high]
        weights = np.clip(window - base, 0.0, None)
        strength[k] = float(window.max()) if window.size else 0.0
        if float(weights.sum()) <= 1e-9:
            measured[k] = predicted
            continue
        measured[k] = float(
            (np.arange(low, high, dtype=np.float32) * weights).sum() / weights.sum()
        )
    return _robust_comb_fit(measured, strength, count, spacing)


def _robust_comb_fit(positions: np.ndarray, strength: np.ndarray,
                     count: int, spacing: float) -> Optional[np.ndarray]:
    """拿「等距」做约束，剔除离群线后拟合出整组线的规整位置。"""
    indices = np.arange(count, dtype=np.float64)
    keep = np.ones(count, dtype=bool)
    tolerance = max(2.5, 0.04 * spacing)
    coef = None
    minimum = max(5, count // 2)
    for _ in range(4):
        if int(keep.sum()) < minimum:
            break
        weights = np.sqrt(np.clip(strength[keep], 1e-3, None))
        coef = np.polyfit(indices[keep], positions[keep], 1, w=weights)
        residual = np.abs(positions - np.polyval(coef, indices))
        residual[~keep] = -1.0
        worst = int(np.argmax(residual))
        if residual[worst] <= tolerance or int(keep.sum()) <= minimum:
            break
        keep[worst] = False

    if coef is None:
        return None
    if not 0.85 <= coef[0] / spacing <= 1.15:
        return None
    return np.polyval(coef, np.arange(count, dtype=np.float64)).astype(np.float32)


# ------------------------------------------------------------------- 契约打分
def _contract_alignment(rectified: np.ndarray) -> Optional[dict]:
    """在契约坐标系里检查 19 条网格线，返回是否对齐以及打分。

    ``valid``：端点偏差 <= 6 px 且间距与契约一致；
    ``score``：线越清晰、线间空白越干净，分越高，用于在候选之间排序。
    """
    ink = _ink_mask(rectified)
    checks = (
        (_profile(ink, axis=0), 9, (BOARD_W - 2 * BOARD_MARGIN) / 8.0,
         BOARD_W - BOARD_MARGIN),
        (_profile(ink, axis=1), 10, (BOARD_H - 2 * BOARD_MARGIN) / 9.0,
         BOARD_H - BOARD_MARGIN),
    )

    deviation = 0.0
    pitch_error = 0.0
    line_strength = []
    for profile, count, step, last in checks:
        size = int(profile.size)
        measured = np.zeros(count, dtype=np.float64)
        strength = np.zeros(count, dtype=np.float64)
        for k in range(count):
            expected = BOARD_MARGIN + k * step
            # 窗口只开 ±4 px：外圈格子上的棋子边缘离网格线往往有 5~8 px，开太宽会把
            # 棋子边当成线，量出几像素的「假偏差」，把一个正确的候选判死。
            low = max(0, int(round(expected)) - 4)
            high = min(size, int(round(expected)) + 5)
            window = profile[low:high]
            if window.size == 0:
                return None
            peak = int(np.argmax(window)) + low
            measured[k] = peak
            strength[k] = float(profile[peak])
        fitted = _robust_comb_fit(measured, strength, count, step)
        if fitted is None:
            return None
        deviation = max(deviation,
                        abs(float(fitted[0]) - BOARD_MARGIN),
                        abs(float(fitted[-1]) - last))
        pitch = float(np.polyfit(np.arange(count), fitted, 1)[0])
        pitch_error = max(pitch_error, abs(pitch - step))
        line_strength.extend(strength.tolist())

    valid = deviation <= _ALIGN_TOL_PX and pitch_error <= 0.05 * 9.85
    score = float(np.mean(line_strength))
    return {
        "valid": bool(valid),
        "deviation": float(deviation),
        "pitch_error": float(pitch_error),
        "score": score,
    }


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
