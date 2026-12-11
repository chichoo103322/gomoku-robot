"""通过棋盘底色和规则网格定位四角，并做透视矫正。"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


class BoardNotFoundError(Exception):
    """未能在图像中找到棋盘。"""


@dataclass
class BoardGrid:
    """一次棋盘定位结果。"""
    corners: np.ndarray      # (4,2) float,TL/TR/BR/BL,原始图像坐标(px)
    homography: np.ndarray   # (3,3) canonical -> 原始图像
    grid_pixels: np.ndarray  # (15,15,2) float,交叉点在原始图像中的坐标(px)
    canonical: np.ndarray    # 透视矫正后的棋盘 BGR 图
    cell_px: float           # canonical 单格像素
    quality: float           # 网格交点拟合偏差(px)，越小越好
    fill_mask: np.ndarray    # canonical 中棋盘外的透视填充区(bool)


_FIT_CELL = 30
_FIT_MARGIN = 36


def detect_board_corners(image: np.ndarray, cfg: dict) -> tuple[np.ndarray, float]:
    """返回最外侧网格的四个交点及拟合误差（原图像素）。"""
    height, width = image.shape[:2]
    scale = min(1.0, 960 / max(height, width))
    work = (image if scale == 1 else
            cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    n_rows, n_cols = map(int, cfg["board"]["grid_size"])
    min_area = float(cfg["board"]["min_area_ratio"]) * gray.size

    # Lab b 通道保留木色与中性桌面的区别，较少受阴影影响。
    lab = cv2.cvtColor(work, cv2.COLOR_BGR2Lab)
    wood = cv2.inRange(lab[..., 2], 140, 255)
    size = max(3, (min(gray.shape) // 70) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    wood = cv2.morphologyEx(wood, cv2.MORPH_OPEN, kernel)
    wood = cv2.morphologyEx(wood, cv2.MORPH_CLOSE, kernel)

    # 深色网格连通时，暗色轮廓也可以作为初始位置。
    board_cfg = cfg["board"]
    if board_cfg["threshold"] == "fixed":
        _, dark = cv2.threshold(gray, board_cfg["fixed_threshold"], 255, cv2.THRESH_BINARY_INV)
    else:
        _, dark = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    # 木色棋盘边缘外的供棋纸、接缝和阴影不参与网格线定位。
    contours, _ = cv2.findContours(wood, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    paper = np.zeros_like(wood)
    largest = [c for c in contours if cv2.contourArea(c) >= min_area]
    cv2.drawContours(paper, largest, -1, 255, cv2.FILLED)
    paper = cv2.erode(paper, np.ones((3, 3), np.uint8))

    best = None
    for mask in (wood, dark):
        for seed in _candidate_quads(mask, min_area):
            fit = _fit_grid(gray, seed, n_rows, n_cols, paper if mask is wood else None)
            if fit is None:
                continue
            corners, quality = fit
            if cv2.contourArea(corners) < min_area:
                continue
            if best is None or quality / scale < best[1]:
                best = corners / scale, quality / scale
            if quality < 0.9:
                return best
    if best is None:
        raise BoardNotFoundError("未找到有完整横竖网格支撑的棋盘")
    return best


def _candidate_quads(mask: np.ndarray, min_area: float):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:4]:
        hull = cv2.convexHull(contour)
        if cv2.contourArea(hull) < min_area:
            continue
        perimeter = cv2.arcLength(hull, True)
        for fraction in (0.012, 0.02, 0.03, 0.04):
            polygon = cv2.approxPolyDP(hull, fraction * perimeter, True)
            if len(polygon) == 4:
                quad = _order_corners(polygon.reshape(4, 2))
                if cv2.isContourConvex(quad):
                    yield quad
                break


def _fit_grid(gray: np.ndarray, seed: np.ndarray, n_rows: int, n_cols: int, paper=None):
    margin = _FIT_MARGIN
    width = (n_cols - 1) * _FIT_CELL
    height = (n_rows - 1) * _FIT_CELL
    rectangle = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    warp = cv2.getPerspectiveTransform(seed, rectangle + margin)
    rectified = cv2.warpPerspective(
        gray, warp, (width + 2 * margin + 1, height + 2 * margin + 1),
        borderMode=cv2.BORDER_REPLICATE,
    ).astype(np.float32)

    mask = None if paper is None else cv2.warpPerspective(
        paper, warp, rectified.shape[1::-1], flags=cv2.INTER_NEAREST,
    )
    vertical = _axis_lines(rectified, n_cols, height, mask)
    horizontal = _axis_lines(rectified.T, n_rows, width, None if mask is None else mask.T)
    if not vertical or not horizontal:
        return None

    logical, measured = [], []
    for c, (vx, vb) in vertical.items():
        for r, (hy, hb) in horizontal.items():
            # x = vx*y + vb, y = hy*x + hb.
            x = (vx * hb + vb) / (1 - vx * hy)
            logical.append((c * _FIT_CELL, r * _FIT_CELL))
            measured.append((x, hy * x + hb))
    logical = np.float32(logical)
    measured = np.float32(measured)
    fit, inliers = cv2.findHomography(logical, measured, cv2.RANSAC, 2.6)
    if fit is None or inliers.mean() < 0.67:
        return None

    transform = np.linalg.solve(warp, fit)
    corners = cv2.perspectiveTransform(rectangle[None], transform)[0]
    if not cv2.isContourConvex(corners):
        return None
    h, w = gray.shape
    if ((corners < -1).any() or (corners > np.array([w, h])).any()):
        return None

    inverse_warp = np.linalg.inv(warp)
    ref = cv2.perspectiveTransform(measured[None], inverse_warp)[0]
    projected = cv2.perspectiveTransform(logical[None], transform)[0]
    quality = float(np.percentile(np.linalg.norm(projected - ref, axis=1), 80))
    return corners, quality


def _axis_lines(image: np.ndarray, count: int, other_span: int, paper=None) -> dict:
    """在初步矫正图上找一组网格线，按网格序号返回直线斜率和截距。"""
    # 只有中心比两侧都暗才算线。阴影阶跃和棋子轮廓主要只有一侧变暗。
    offset = 4
    response = np.zeros_like(image)
    response[:, offset:-offset] = np.clip(
        np.minimum(image[:, :-2 * offset], image[:, 2 * offset:]) -
        image[:, offset:-offset], 0, 35,
    )
    if paper is not None:
        response[paper == 0] = 0
    along = _FIT_MARGIN + np.linspace(0.11, 0.89, 19) * other_span
    strips = np.stack([
        response[int(y) - 5:int(y) + 6].mean(axis=0) for y in along
    ])
    # 候选纸框不总是和网格线平行。先对每个截距分别寻找支撑最强的
    # 小倾角，避免顶行倾斜时被忽略，最后把纸边当成第 15 条线。
    middle = np.floor(along) - np.floor(along).mean()
    slopes = np.linspace(-.13, .13, 19)
    offsets = np.rint(slopes[:, None] * middle).astype(int)
    columns = np.arange(image.shape[1])
    sample = np.clip(columns[None, None, :] + offsets[:, :, None],
                     0, len(columns) - 1)
    wide = cv2.dilate(strips, np.ones((1, 5), np.uint8))
    aligned = wide[np.arange(len(along))[None, :, None], sample]
    by_slope = np.sort(aligned, axis=1)[:, 2:-2, :].mean(axis=1)
    best_slopes = by_slope.argmax(axis=0)
    profile = by_slope.max(axis=0)
    profile = cv2.dilate(profile[None], np.ones((1, 5), np.uint8))[0]

    # 纸边到印刷线的距离不等，联合搜索首线和末线。
    end = _FIT_MARGIN + (count - 1) * _FIT_CELL
    start_candidates = np.arange(_FIT_MARGIN - 14, _FIT_MARGIN + 49, 2)
    end_candidates = np.arange(end - 48, end + 15, 2)
    expected = np.linspace(start_candidates[:, None], end_candidates[None, :],
                           count, axis=-1)
    indices = np.rint(expected).astype(np.int32)
    scores = profile[indices].mean(axis=-1)
    first, last = np.unravel_index(scores.argmax(), scores.shape)
    if scores[first, last] < 2.0:
        return {}

    lines = {}
    for number, center in enumerate(indices[first, last]):
        local = np.arange(center - 3, center + 4)
        center = local[by_slope[:, local].max(axis=0).argmax()]
        radius = 6
        strip_centers = center + offsets[best_slopes[center]]
        sample_x = np.clip(strip_centers[:, None] + np.arange(-radius, radius + 1),
                           0, image.shape[1] - 1)
        window = strips[np.arange(len(along))[:, None], sample_x]
        peaks = window.argmax(axis=1)
        strength = window[np.arange(len(along)), peaks]
        good = (strength >= 2.0) & (peaks > 0) & (peaks < 2 * radius)
        if good.sum() < 7 or np.ptp(along[good]) < other_span * 0.38:
            continue
        x = sample_x[np.arange(len(along)), peaks][good]
        y = np.floor(along[good])
        vx, vy, x0, y0 = cv2.fitLine(
            np.float32(np.column_stack((x, y))), cv2.DIST_HUBER, 0, 0.01, 0.01,
        ).ravel()
        if abs(vy) < 0.99:
            continue
        slope = vx / vy
        intercept = x0 - slope * y0
        if np.median(np.abs(x - slope * y - intercept)) <= 1.7:
            lines[number] = (float(slope), float(intercept))

    # 两端都需要有实测支撑，防止把少一行的局部棋盘当成完整网格。
    if len(lines) < count - 4 or 0 not in lines or count - 1 not in lines:
        return {}
    return lines


def build_grid(image: np.ndarray, corners: np.ndarray, cfg: dict) -> BoardGrid:
    """由四角构建 225 个交叉点与矫正棋盘图。

    矫正图包含边界像素，交叉点 (r,c) 位于
    (c*cell, r*cell)。交叉点经单应矩阵映射回原始图像坐标,保证
    BoardGeometry 处于原始(或去畸变后)像素域。
    """
    n_rows, n_cols = (int(v) for v in cfg["board"]["grid_size"])
    cell = float(cfg["board"]["canonical_cell_px"])
    w = int(round((n_cols - 1) * cell))
    h = int(round((n_rows - 1) * cell))

    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    # canonical -> 原始图像(用于把交叉点映射回原始像素域)
    homography = cv2.getPerspectiveTransform(dst, corners)
    # 把原图透视变换到矫正图。
    warp_m = cv2.getPerspectiveTransform(corners, dst)
    canonical = cv2.warpPerspective(image, warp_m, (w + 1, h + 1))
    # 填充掩膜:canonical 中映射不到原始图像的像素(warp 的黑边)
    fill_mask = (cv2.warpPerspective(
        np.full(image.shape[:2], 255, np.uint8), warp_m, (w + 1, h + 1)) == 0)

    # canonical 交叉点 -> 原始图像
    rows, cols = np.indices((n_rows, n_cols))
    pts = np.stack(
        [cols * cell, rows * cell, np.ones_like(rows, dtype=np.float64)], axis=-1
    )
    mapped = pts @ homography.T
    grid_pixels = mapped[..., :2] / mapped[..., 2:3]

    return BoardGrid(
        corners=corners,
        homography=homography,
        grid_pixels=grid_pixels,
        canonical=canonical,
        cell_px=cell,
        quality=0.0,  # 由 detect_board_corners 的返回值填充
        fill_mask=fill_mask,
    )


def _order_corners(pts: np.ndarray) -> np.ndarray:
    """任意顺序四角 -> TL, TR, BR, BL。"""
    pts = pts[np.argsort(pts[:, 0] + pts[:, 1])]  # sum 最小的在前
    tl = pts[0]
    br = pts[3]
    rest = pts[1:3]
    # 剩余两点里 diff(x-y) 大的为 TR,小的为 BL
    if rest[0, 0] - rest[0, 1] > rest[1, 0] - rest[1, 1]:
        tr, bl = rest[0], rest[1]
    else:
        tr, bl = rest[1], rest[0]
    return np.array([tl, tr, br, bl], dtype=np.float32)
