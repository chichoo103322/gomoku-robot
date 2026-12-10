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
    fill_mask: np.ndarray    # canonical 中棋盘外的透视填充区(bool)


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

    两条路径并行,取边框拟合质量更好的一条:
    1. 凸包法:假设棋盘是画面中最大的暗色四边形(适合棋盘比背景暗的场景);
    2. 网格线法:霍夫直线找两个主方向,取投影间隔最规律的等距平行线簇
       (15 条网格线)定位边框——不依赖颜色极性,适合深色桌面上的浅色
       棋盘、背景杂乱等场景。

    返回 (corners, quality):
      corners: (4,2) float32,TL/TR/BR/BL,原始图像坐标(px)
      quality: 边框拟合中位偏差(px)
    找不到棋盘时抛 BoardNotFoundError。
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    results: list[tuple[np.ndarray, float]] = []
    for path in (_hull_path, _grid_lines_path):
        try:
            results.append(path(gray, image.shape[:2], cfg))
        except BoardNotFoundError:
            continue
    if not results:
        raise BoardNotFoundError("画面中未找到棋盘(凸包法与网格线法均失败)")
    return min(results, key=lambda r: r[1])


def _hull_path(gray: np.ndarray, size, cfg: dict) -> tuple[np.ndarray, float]:
    """路径 1:棋盘是画面中最大的暗色四边形。"""
    binary = _make_binary(gray, cfg)

    # 闭运算合并细小断裂,核大小随图像尺寸缩放
    k = max(5, int(round(min(size) / 60.0)))
    k = k if k % 2 == 1 else k + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise BoardNotFoundError("图像中没有暗色区域")

    h, w = size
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
    band = max(40.0, min(size) / 20.0)
    corners, _ = _refine_corners_by_border_lines(binary, corners, band)
    corners, quality = _refine_corners_by_border_lines(binary, corners, band / 2)

    return corners, quality


def _grid_lines_path(gray: np.ndarray, size, cfg: dict) -> tuple[np.ndarray, float]:
    """路径 2:用网格线本身定位棋盘,不依赖颜色明暗极性。

    霍夫直线 -> 滑动角度窗口内找"投影间隔规律"的等距平行线簇
    (透视下网格线在图中会聚,固定角度分组会把同一组线拆碎;
    滑动窗口保证每个角度子集都被完整考察) -> 两个近似垂直方向
    的候选簇两两组合成四边形 -> 用"网格对齐评分"选出真棋盘
    (真棋盘投影后边缘必然对齐 15x15 格,键盘等规律结构无垂直
    双向网格,会被评分排除) -> 边框带拟合细化。

    适合棋盘不是画面中最暗/最大四边形的场景(深色桌面上的浅色
    棋盘等)。棋盘过小/过暗导致网格线检不出时仍会失败,此时应
    调整相机位姿。
    """
    h, w = size
    s = min(h, w) / 480.0  # 相对 480p 的尺度
    edges = cv2.Canny(gray, 40, 120)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 360,
        threshold=max(15, int(12 * s)),
        minLineLength=max(15, int(16 * s)),
        maxLineGap=max(8, int(10 * s)),
    )
    if lines is None or len(lines) < 16:
        raise BoardNotFoundError("网格线段不足")

    segs = lines.reshape(-1, 4).astype(np.float64)
    angles = (np.arctan2(segs[:, 3] - segs[:, 1],
                         segs[:, 2] - segs[:, 0]) % np.pi)
    merge = max(5.0, min(h, w) * 0.02)

    clusters = _find_line_clusters(segs, angles, merge)
    if len(clusters) < 2:
        raise BoardNotFoundError("未找到等距平行线簇")

    # 候选四边形:两个近似垂直方向的簇两两组合(各取线数最多的前 5 个,
    # 噪音簇线数可能超过棋盘簇,真实棋盘由网格对齐评分选出)
    by_dir: dict[int, list] = {}
    for cl in clusters:
        by_dir.setdefault(cl["dir_bin"], []).append(cl)
    dirs = sorted(by_dir.keys(), key=lambda d: -len(by_dir[d]))
    if len(dirs) < 2:
        raise BoardNotFoundError("仅一个方向的等距线簇")
    best: tuple = None  # (score, corners, quality)
    for d1 in dirs[:5]:
        for d2 in dirs[:5]:
            if d1 == d2:
                continue
            for c1 in by_dir[d1][:5]:
                for c2 in by_dir[d2][:5]:
                    candidate = _candidate_from_cluster_pair(
                        c1, c2, edges, size, cfg)
                    if candidate is None:
                        continue
                    score, corners, quality = candidate
                    if best is None or score > best[0]:
                        best = (score, corners, quality)
    if best is None:
        raise BoardNotFoundError("候选四边形均未通过网格对齐验证")
    return best[1], best[2]


def _find_line_clusters(segs: np.ndarray, angles: np.ndarray,
                        merge: float) -> list[dict]:
    """滑动角度窗口,收集所有"投影间隔规律"的等距平行线簇。

    每个簇记录:平均方向(量化到方向 bin)、投影范围 lo/hi、间距、
    线数、覆盖的线段。透视会聚使同一组网格线角度散布 ±10°,
    滑动窗口(宽 0.12 rad,步长 0.04)保证每个角度子集被考察。
    """
    results: list[dict] = []
    seen: set = set()
    a_start = 0.0
    while a_start < np.pi - 0.06:
        a0 = a_start + 0.06
        sel = np.abs(((angles - a0 + np.pi / 2) % np.pi) - np.pi / 2) < 0.12
        if sel.sum() >= 8:
            group = segs[sel]
            n = np.array([-np.sin(a0), np.cos(a0)])
            proj = np.concatenate([group[:, :2], group[:, 2:]]) @ n
            lo, hi, spacing = _regular_line_cluster(proj, merge, min_lines=8)
            if spacing > 0:
                # 按线数去重:同一簇可能被相邻窗口重复发现
                key = (round(lo / max(spacing, 1e-6)), round(hi / max(spacing, 1e-6)))
                if key not in seen:
                    seen.add(key)
                    mids = ((group[:, :2] + group[:, 2:]) / 2.0) @ n
                    in_cluster = (mids >= lo - spacing) & (mids <= hi + spacing)
                    n_lines = len(np.unique(
                        np.round(np.concatenate(
                            [group[:, :2], group[:, 2:]]) @ n / spacing)))
                    results.append({
                        "a0": a0,
                        "dir_bin": int(round(a0 / (np.pi / 8))) % 8,
                        "group": group[in_cluster],
                        "lo": lo, "hi": hi, "spacing": spacing,
                        "n_lines": int(n_lines),
                    })
        a_start += 0.04
    # 按线数排序
    results.sort(key=lambda c: -c["n_lines"])
    return results


def _candidate_from_cluster_pair(c1: dict, c2: dict, edges: np.ndarray,
                                 size, cfg: dict):
    """由两个方向的簇构造候选四边形,返回 (网格对齐评分, 角点, quality)。"""
    n_rows, n_cols = (int(v) for v in cfg["board"]["grid_size"])
    cell = float(cfg["board"]["canonical_cell_px"])
    cw = int(round((n_cols - 1) * cell))
    ch = int(round((n_rows - 1) * cell))

    borders = []
    for cl in (c1, c2):
        a = cl["a0"]
        n = np.array([-np.sin(a), np.cos(a)])
        group = cl["group"]
        mids = ((group[:, :2] + group[:, 2:]) / 2.0) @ n
        for target in (cl["lo"], cl["hi"]):
            sel = group[np.abs(mids - target) < cl["spacing"] * 0.35]
            if len(sel) < 2:
                return None
            pts = np.vstack([sel[:, :2], sel[:, 2:]]).astype(np.float32)
            vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01)
            borders.append((float(vx[0]), float(vy[0]),
                            float(x0[0]), float(y0[0])))

    refined = []
    for b1 in borders[:2]:
        for b2 in borders[2:]:
            try:
                refined.append(_line_intersection(*b1, *b2))
            except BoardNotFoundError:
                return None
    corners = _order_corners(np.array(refined, np.float32))

    # 网格对齐评分:投影到 canonical 后,网格线上的边缘密度 vs 其余区域
    dst = np.array([[0, 0], [cw, 0], [cw, ch], [0, ch]], dtype=np.float32)
    warp_m = cv2.getPerspectiveTransform(corners, dst)
    can_edges = cv2.warpPerspective(edges, warp_m, (cw, ch))
    grid_mask = np.zeros((ch, cw), np.uint8)
    for i in range(n_rows):
        cv2.line(grid_mask, (0, int(round(i * cell))),
                 (cw - 1, int(round(i * cell))), 255, 3)
    for i in range(n_cols):
        cv2.line(grid_mask, (int(round(i * cell)), 0),
                 (int(round(i * cell)), ch - 1), 255, 3)
    on = float(can_edges[grid_mask > 0].mean())
    off = float(can_edges[grid_mask == 0].mean())
    score = on / max(off, 1e-6)

    # 边框带细化质量(与凸包路径同口径)
    binary = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    band = max(40.0, min(size) / 20.0)
    corners, _ = _refine_corners_by_border_lines(binary, corners, band)
    corners, quality = _refine_corners_by_border_lines(binary, corners, band / 2)
    return score, corners, quality


def _regular_line_cluster(proj: np.ndarray, merge: float,
                          min_lines: int = 8, gap_ratio: float = 1.35):
    """在投影序列中找最长的等距平行线簇。

    网格线被 Canny 检出双边缘,同一物理线产生相距数像素的多个投影:
    - 先细合并(阈值 merge*0.4)去掉相邻的双边缘;
    - 若棋盘斜放,透视会把印刷线的一向边缘拉宽(实测可达 10~15px),
      投影出现"10,15,10,15"式的成对交替,真实格距是成对 gap 之和。
      检测相邻 gap 交替变化的模式,按 1.5×中位 gap 再次合并成对
      投影(始终小于真实格距,不会吞掉相邻线);
    - 最后在排序后的投影上找"间距比例一致"的最长连续区间
      (透视下间距缓慢变化,相邻间距比接近 1)。
    返回 (lo, hi, spacing);找不到时 spacing 为 -1。
    """
    p = np.sort(proj)
    fine_merge = max(3.0, merge * 0.4)
    centers = [p[0]]
    for v in p[1:]:
        if v - centers[-1] >= fine_merge:
            centers.append(v)
    centers = np.array(centers)
    if len(centers) < min_lines:
        return None, None, -1.0
    # 双边缘成对交替(棋盘斜放时印刷线一边被透视拉宽,如投影
    # 10,15,10,15...)会让全序列的 gap 忽大忽小,规律簇搜不到;
    # 但奇偶子序列各自是均匀格距——对全序列/偶项/奇项三种抽样
    # 分别搜索,取线数最多的结果。lo/hi 允许偏差在 spacing/3 内,
    # 后续边框拟合窗口(±0.35×spacing)仍能命中真实边框线。
    best: tuple | None = None
    for seq in (centers, centers[::2], centers[1::2]):
        result = _longest_regular_run(seq, min_lines, gap_ratio)
        if result is not None and (best is None or result[2] > best[2]):
            best = result
    if best is None:
        return None, None, -1.0
    return best


def _longest_regular_run(centers: np.ndarray, min_lines: int,
                         gap_ratio: float) -> tuple | None:
    """在排序的线中心序列中找最长的"间距比例一致"连续区间。"""
    if len(centers) < min_lines:
        return None
    gaps = np.diff(centers)
    best_len, best_start = 0, 0
    i = 0
    while i < len(gaps):
        j = i
        while j < len(gaps):
            ref = float(np.median(gaps[i:j + 1]))
            if gaps[j] > ref * gap_ratio or gaps[j] < ref / gap_ratio:
                break
            j += 1
        # j 停在首个不一致的 gap(或末尾),通过的 gap 为 [i, j-1],
        # 覆盖 centers[i..j],共 j-i+1 条线
        length = j - i + 1
        if length > best_len:
            best_len, best_start = length, i
        i = max(i + 1, j)
    if best_len < min_lines:
        return None
    lo = float(centers[best_start])
    hi = float(centers[best_start + best_len - 1])
    spacing = float(np.median(gaps[best_start:best_start + best_len - 1]))
    return lo, hi, spacing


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
    # 填充掩膜:canonical 中映射不到原始图像的像素(warp 的黑边)
    fill_mask = (cv2.warpPerspective(
        np.full(image.shape[:2], 255, np.uint8), warp_m, (w, h)) == 0)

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
