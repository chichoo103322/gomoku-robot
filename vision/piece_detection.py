"""通过交点圆盘与附近格心的颜色差异识别黑棋、白棋和空点。"""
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
    """对矫正后的 BGR 棋盘分类，透视变换的填充像素不参与统计。"""
    p = cfg["piece"]
    n_rows, n_cols = map(int, cfg["board"]["grid_size"])
    cell = float(cfg["board"]["canonical_cell_px"])
    hsv = cv2.cvtColor(canonical, cv2.COLOR_BGR2HSV)
    colors = hsv[..., 1:].astype(np.float32)
    valid = np.ones(canonical.shape[:2], dtype=bool) if fill_mask is None else ~fill_mask
    background = _cell_colors(colors, valid, n_rows, n_cols, cell)
    bg = np.nanmedian(background, axis=(0, 1)) if np.isfinite(background).any() else (0., 0.)

    radius = p["center_radius_cell"] * cell
    half = int(np.ceil(radius))
    padded = np.pad(colors, ((half, half), (half, half), (0, 0)))
    valid_pad = np.pad(valid, half, constant_values=False)
    dy, dx = np.ogrid[-half:half + 1, -half:half + 1]
    disk = dx**2 + dy**2 <= radius**2
    min_samples = 0.15 * disk.sum()
    board = np.full((n_rows, n_cols), EMPTY, dtype=np.int8)
    confidence = np.zeros((n_rows, n_cols), dtype=np.float32)

    for row in range(n_rows):
        for col in range(n_cols):
            cy, cx = int(round(row * cell)), int(round(col * cell))
            region = np.s_[cy:cy + 2 * half + 1, cx:cx + 2 * half + 1]
            use = disk & valid_pad[region]
            if use.sum() < min_samples:
                continue

            # 用紧邻交点的格心估计光照，边角只有一至两个可用格心。
            local = background[max(0, row - 1):row + 1, max(0, col - 1):col + 1]
            samples = local[np.isfinite(local[..., 0])]
            board_s, board_v = np.median(samples, axis=0) if len(samples) else bg
            sat, value = padded[region][use].T

            # 黑棋须成片比附近木色暗，深色网格线和星位只覆盖圆盘的小部分。
            dark_limit = min(p["black_max_v"], board_v * 0.72)
            black_fraction = np.mean(value < dark_limit)
            # 白棋通常和木色差不多亮，但同时有更低的饱和度。
            white_fraction = np.mean(
                (sat < p["max_sat_piece"]) & (board_s - sat > p["min_sat_delta"]) &
                (value >= max(p["white_min_v"], board_v * 0.86))
            )
            if black_fraction >= 0.58:
                board[row, col] = BLACK
                confidence[row, col] = black_fraction
            elif white_fraction >= 0.58:
                board[row, col] = WHITE
                confidence[row, col] = white_fraction
            else:
                confidence[row, col] = 1.0 - max(black_fraction, white_fraction)

    return PieceResult(board, confidence, float(bg[0]), float(bg[1]))


def _cell_colors(colors: np.ndarray, valid: np.ndarray,
                 n_rows: int, n_cols: int, cell: float) -> np.ndarray:
    """收集格心采样，每格中心离落子点和网格线最远。"""
    radius = max(1, int(round(0.10 * cell)))
    background = np.full((n_rows - 1, n_cols - 1, 2), np.nan, np.float32)
    for r in range(n_rows - 1):
        for c in range(n_cols - 1):
            y, x = int(round((r + 0.5) * cell)), int(round((c + 0.5) * cell))
            region = np.s_[y - radius:y + radius + 1, x - radius:x + radius + 1]
            usable = valid[region]
            if usable.mean() >= 0.5:
                background[r, c] = np.median(colors[region][usable], axis=0)
    return background
