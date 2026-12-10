"""棋子识别(A):在矫正后的棋盘图上对 225 个交点做 黑/白/空 三分类。

方法(传统视觉,不使用 YOLO):
- 先估计棋盘底色:在每格中心(离交点最远、最不易被棋子覆盖处)采样
  HSV 的 V 与 S,取中位数作为背景参考;
- 每个交点取中心小圆盘,统计 S(饱和度)与 V(亮度):
    * 关键判据是饱和度——木色棋盘 S≈135,黑白棋子 S≈0;
      星位小黑点半径只有 2.5mm,不会把邻域饱和度拉低到棋子水平;
    * 判定有棋后,再用 V 区分黑白(V 低为黑、高为白)。
      注意:亮木色底 V≈244 与白棋 V≈255 几乎同亮,只靠亮度会漏判白棋。
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from common.models import BLACK, EMPTY, WHITE


@dataclass
class PieceResult:
    board: np.ndarray        # (15,15) int: 0 空 / 1 黑 / -1 白
    confidence: np.ndarray   # (15,15) float,0~1
    bg_saturation: float     # 背景(棋盘木色)饱和度估计,调试用
    bg_value: float          # 背景亮度估计,调试用


def classify_pieces(canonical: np.ndarray, cfg: dict,
                    fill_mask: np.ndarray | None = None) -> PieceResult:
    """对透视矫正后的棋盘图做棋子分类。canonical 为 BGR 图。

    fill_mask: canonical 中棋盘外的透视填充区(bool 数组,由
    build_grid 计算)。棋盘边缘的交叉点采样圆盘有一半落在填充区
    (纯黑),若不排除会被误判成棋子(实测整列白棋误报)。
    """
    p = cfg["piece"]
    n_rows, n_cols = (int(v) for v in cfg["board"]["grid_size"])
    cell = float(cfg["board"]["canonical_cell_px"])

    hsv = cv2.cvtColor(canonical, cv2.COLOR_BGR2HSV)
    v_ch, s_ch = hsv[..., 2], hsv[..., 1]

    bg_s, bg_v = _estimate_background(v_ch, s_ch, n_rows, n_cols, cell)

    r_center = p["center_radius_cell"] * cell
    half = int(np.ceil(r_center)) + 1          # 采样窗半宽(不含中心像素)
    pad = half + 1                              # 填充量,保证边缘交点采样不越界
    v_pad = np.pad(v_ch, pad, mode="edge")
    s_pad = np.pad(s_ch, pad, mode="edge")
    # canonical 内有效区(边缘交点的采样盘越出 canonical 的部分
    # 是边缘复制的边框黑线,会让 V≈122 误判白棋,必须排除)
    valid_pad = np.pad(np.ones(canonical.shape[:2], dtype=bool), pad,
                       constant_values=False)
    fill_pad = None if fill_mask is None else np.pad(fill_mask, pad,
                                                     constant_values=False)

    board = np.zeros((n_rows, n_cols), dtype=np.int8)
    confidence = np.zeros((n_rows, n_cols), dtype=np.float32)

    # 中心圆盘掩膜
    yy, xx = np.mgrid[0:2 * half + 1, 0:2 * half + 1]
    mask = ((xx - half) ** 2 + (yy - half) ** 2) <= r_center ** 2

    for r in range(n_rows):
        for c in range(n_cols):
            cy = int(round(r * cell)) + pad
            cx = int(round(c * cell)) + pad
            sel = mask & valid_pad[cy - half:cy + half + 1,
                                   cx - half:cx + half + 1]
            if fill_pad is not None:
                sel &= ~fill_pad[cy - half:cy + half + 1,
                                 cx - half:cx + half + 1]
            if sel.sum() < 0.1 * mask.sum():  # 有效采样不足(极端边缘)
                board[r, c] = EMPTY
                confidence[r, c] = 0.0
                continue
            s_mean = float(s_pad[cy - half:cy + half + 1, cx - half:cx + half + 1][sel].mean())
            v_mean = float(v_pad[cy - half:cy + half + 1, cx - half:cx + half + 1][sel].mean())

            sat_delta = bg_s - s_mean
            is_piece = sat_delta > p["min_sat_delta"] and s_mean < p["max_sat_piece"]
            if is_piece:
                if v_mean < p["black_max_v"]:
                    board[r, c] = BLACK
                elif v_mean >= p["white_min_v"]:
                    board[r, c] = WHITE
                else:
                    # 饱和度低但亮度介于黑白的非典型区域,判空并降置信度
                    board[r, c] = EMPTY
                    is_piece = False
                if is_piece:
                    confidence[r, c] = min(1.0, 0.5 + 0.5 * sat_delta / (2 * p["min_sat_delta"]))
            else:
                confidence[r, c] = float(np.clip(
                    1.0 - 0.5 * sat_delta / p["min_sat_delta"], 0.0, 1.0))

    return PieceResult(board=board, confidence=confidence,
                       bg_saturation=bg_s, bg_value=bg_v)


def _estimate_background(v_ch: np.ndarray, s_ch: np.ndarray,
                         n_rows: int, n_cols: int, cell: float) -> tuple[float, float]:
    """在每格中心采样背景,取中位数,对个别被覆盖的格稳健。"""
    # 用 9x9 均值模糊近似小圆盘采样,再取格中心点
    k = max(5, int(round(0.3 * cell)))
    k = k if k % 2 == 1 else k + 1
    v_blur = cv2.blur(v_ch, (k, k))
    s_blur = cv2.blur(s_ch, (k, k))
    centers_v, centers_s = [], []
    for r in range(n_rows - 1):
        for c in range(n_cols - 1):
            y, x = int(round((r + 0.5) * cell)), int(round((c + 0.5) * cell))
            centers_v.append(float(v_blur[y, x]))
            centers_s.append(float(s_blur[y, x]))
    return float(np.median(centers_s)), float(np.median(centers_v))
