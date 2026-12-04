"""棋盘定位(A):四角检测、透视矫正、225 个交叉点定位。

流程:
1. 灰度 + 高斯模糊 + 阈值(默认 Otsu)——棋盘网格线为画面中的主暗色结构;
2. 形态学闭运算合并断裂,取暗色连通域;
3. 选"凸包面积最大"的连通域(棋盘边框+网格线整体远大于任何单颗棋子),
   凸包消除边缘/角落白色棋子造成的凹口;
4. 凸包多边形逼近得到四角,亚像素细化;
5. 求单应矩阵,把棋盘矫正到 canonical(15×15 规则网格),225 个交叉点
   映射回原始图像坐标。

已知局限(现场调参方向):
- 依赖"棋盘是画面中面积最大的暗色四边形",背景复杂时需要加 ROI 或
  换检测方式(docs/vision.md 有说明);
- 交叉点在原始图中的坐标通过单应映射得到,受四角定位精度影响,
  现场可考虑用直线拟合细化。
"""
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
    quality: float           # 边框拟合平均偏差(px),越小越好


def _make_binary(gray: np.ndarray, cfg: dict) -> np.ndarray:
    """棋盘暗色结构二值图(暗=255)。"""
    mode = cfg["board"]["threshold"]
    if mode == "fixed":
        _, binary = cv2.threshold(
            gray, float(cfg["board"]["fixed_threshold"]), 255, cv2.THRESH_BINARY_INV
        )
    else:
        _, binary = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
    return binary


def detect_board_corners(image: np.ndarray, cfg: dict) -> tuple[np.ndarray, float]:
    """检测棋盘四角。

    返回 (corners, quality):
      corners: (4,2) float32,TL/TR/BR/BL,原始图像坐标(px)
      quality: 边框拟合平均偏差(px)
    找不到棋盘时抛 BoardNotFoundError。
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    binary = _make_binary(gray, cfg)

    # 闭运算合并细小断裂,核大小随图像尺寸缩放
    k = max(5, int(round(min(image.shape[:2]) / 60.0)))
    k = k if k % 2 == 1 else k + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise BoardNotFoundError("图像中没有暗色区域")

    h, w = image.shape[:2]
    # 棋盘边框+网格线是一个连通整体,其凸包面积远大于任何单颗棋子;
    # 凸包同时消除边缘/角落白棋造成的凹口
    best = max(contours, key=lambda c: cv2.contourArea(cv2.convexHull(c)))
    hull = cv2.convexHull(best)
    if cv2.contourArea(hull) / (h * w) < float(cfg["board"]["min_area_ratio"]):
        raise BoardNotFoundError("最大暗色区域过小,棋盘不占主导或不在视野内")

    peri = cv2.arcLength(hull, True)
    for eps in (0.02, 0.01):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            break
    else:
        raise BoardNotFoundError("最大暗色区域不是四边形")

    corners = _order_corners(approx.reshape(4, 2).astype(np.float32))

    # 用边框直线拟合细化角点。初始凸包可能被角部棋子/图像边缘污染,
    # 先宽带宽粗定位,再收窄带宽精确拟合;边线主体对缺口鲁棒。
    # 注意:线交点已是亚像素精度,不再做 cornerSubPix —— 角上棋子
    # 的圆盘会覆盖真实角点,cornerSubPix 会被吸到棋子圆弧上。
    band = max(40.0, min(image.shape[:2]) / 20.0)
    corners, _ = _refine_corners_by_border_lines(binary, corners, band)
    corners, quality = _refine_corners_by_border_lines(binary, corners, band / 2)

    return corners, quality


def build_grid(image: np.ndarray, corners: np.ndarray, cfg: dict) -> BoardGrid:
    """由四角构建 225 个交叉点与矫正棋盘图。

    canonical 为正方形 (14*cell) x (14*cell),交叉点 (r,c) 位于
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
    # warpPerspective 的 M 是 目标 -> 源 方向,这里要用 图像 -> canonical
    warp_m = cv2.getPerspectiveTransform(corners, dst)
    canonical = cv2.warpPerspective(image, warp_m, (w, h))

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
    )


def _refine_corners_by_border_lines(binary: np.ndarray,
                                    corners: np.ndarray,
                                    band: float) -> tuple[np.ndarray, float]:
    """沿四条边框取暗色像素带拟合直线,用线交点重新求四角。

    初始角点来自凸包逼近;当棋子压在边框上时凸包角点会被切掉,
    而边框直线的主体仍然存在,fitLine(HUBER)对缺口鲁棒。

    返回 (refined_corners, quality):quality 为带内像素到拟合直线的
    距离中位数(px),反映边框直线拟合质量。
    """
    h, w = binary.shape[:2]
    lines = []
    residuals = []
    n = len(corners)
    for i in range(n):
        p0 = corners[i]
        p1 = corners[(i + 1) % n]
        direction = np.array([p1[0] - p0[0], p1[1] - p0[1]], np.float64)
        length = np.hypot(*direction)
        if length < 1e-6:
            raise BoardNotFoundError("四边形退化为点")
        normal = np.array([-direction[1], direction[0]]) / length

        # 裁掉边框两端各 8%:角上的棋子圆盘会凸出边框线,污染直线拟合;
        # 边框中部(即使是满盘对局)基本只有边框线本身
        trim = 0.08
        q0 = p0 + (p1 - p0) * trim
        q1 = p0 + (p1 - p0) * (1.0 - trim)
        quad = np.array([q0 - normal * band, q0 + normal * band,
                         q1 + normal * band, q1 - normal * band], np.float32)
        mask = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(mask, np.round(quad).astype(np.int32), 255)
        ys, xs = np.where((binary & mask) > 0)
        if len(xs) < 20:
            raise BoardNotFoundError("边框直线像素不足,定位失败")
        pts = np.column_stack([xs.astype(np.float32), ys.astype(np.float32)])
        # fitLine 输出 (vx, vy, x0, y0):单位方向向量 + 直线上一点
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01)
        vx, vy, x0, y0 = float(vx[0]), float(vy[0]), float(x0[0]), float(y0[0])
        lines.append((vx, vy, x0, y0))
        dist = np.abs(vy * (pts[:, 0] - x0) - vx * (pts[:, 1] - y0))
        residuals.append(float(np.median(dist)))

    refined = []
    for i in range(n):
        # 角 i 是"上一条边"与"本边"的交点(边 i 从角 i 指向角 i+1)
        refined.append(_line_intersection(*lines[(i - 1) % n], *lines[i]))
    quality = max(residuals)  # 以最差一条边的拟合中位偏差为准
    return np.array(refined, np.float32), quality


def _line_intersection(vx1, vy1, x1, y1, vx2, vy2, x2, y2) -> tuple[float, float]:
    """两条参数直线的交点。"""
    a1, b1, c1 = vy1, -vx1, vy1 * x1 - vx1 * y1
    a2, b2, c2 = vy2, -vx2, vy2 * x2 - vx2 * y2
    det = a1 * b2 - a2 * b1
    if abs(det) < 1e-9:
        raise BoardNotFoundError("边框直线近似平行,定位失败")
    x = (c1 * b2 - c2 * b1) / det
    y = (a1 * c2 - a2 * c1) / det
    return x, y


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
