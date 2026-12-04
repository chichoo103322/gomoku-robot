"""棋盘定位测试(A):四角、交叉点、方向约定、透视变形鲁棒性。"""
from __future__ import annotations

import numpy as np
import pytest

from vision.board_detection import (
    BoardNotFoundError,
    build_grid,
    detect_board_corners,
)


def test_empty_board_corners(cfg, load_fixture):
    img, gt = load_fixture("empty_board")
    corners, quality = detect_board_corners(img, cfg)
    assert quality < cfg["board"]["max_border_deviation_px"]
    gt_corners = np.asarray(gt["corners_px"], dtype=np.float64)
    assert np.abs(corners - gt_corners).max() < 3.0


def test_corner_order_tl_tr_br_bl(cfg, load_fixture):
    """四角必须按 TL,TR,BR,BL 排序,保证行列方向约定成立。"""
    img, _ = load_fixture("empty_board")
    corners, _ = detect_board_corners(img, cfg)
    tl, tr, br, bl = corners
    assert tl[0] < tr[0] and tl[1] < bl[1]      # TL 左上
    assert br[0] > bl[0] and br[1] > tr[1]      # BR 右下
    assert tr[1] < br[1] and bl[0] < br[0]


def test_grid_matches_known_geometry(cfg, load_fixture):
    img, gt = load_fixture("empty_board")
    corners, _ = detect_board_corners(img, cfg)
    grid = build_grid(img, corners, cfg)
    gt_grid = np.asarray(gt["grid_px"], dtype=np.float64)
    assert np.abs(grid.grid_pixels - gt_grid).max() < 1.5


def test_grid_origin_is_top_left(cfg, load_fixture):
    """(0,0) 必须是俯视图左上交叉点:行向下、列向右。"""
    img, gt = load_fixture("empty_board")
    corners, _ = detect_board_corners(img, cfg)
    grid = build_grid(img, corners, cfg)
    x0, y0 = grid.grid_pixels[0, 0]
    xr, _ = grid.grid_pixels[0, 14]
    _, yb = grid.grid_pixels[14, 0]
    assert xr > x0 and yb > y0
    # 与设计图左上角一致
    rx0, ry0, _, _ = gt["board_rect_px"]
    assert abs(x0 - rx0) < 2.0 and abs(y0 - ry0) < 2.0


def test_warped_board_corners_and_grid(cfg, load_fixture):
    """透视变形的棋盘:四角与 225 个交点仍应准确定位。"""
    img, gt = load_fixture("midgame_board_warped")
    corners, quality = detect_board_corners(img, cfg)
    assert quality < cfg["board"]["max_border_deviation_px"]
    gt_corners = np.asarray(gt["corners_px"], dtype=np.float64)
    assert np.abs(corners - gt_corners).max() < 4.0

    grid = build_grid(img, corners, cfg)
    gt_grid = np.asarray(gt["grid_px"], dtype=np.float64)
    assert np.abs(grid.grid_pixels - gt_grid).max() < 3.0


def test_board_not_found_on_blank(cfg):
    blank = np.full((600, 800, 3), 255, np.uint8)
    with pytest.raises(BoardNotFoundError):
        detect_board_corners(blank, cfg)


def test_board_not_found_when_too_small(cfg, load_fixture):
    img, _ = load_fixture("empty_board")
    small = img[500:800, 400:700]  # 只留棋盘一角,不占主导
    with pytest.raises(BoardNotFoundError):
        detect_board_corners(small, cfg)
