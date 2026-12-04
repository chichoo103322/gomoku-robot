"""棋子识别测试(A):黑/白/空三分类,含星位、边角、密集与透视变形。"""
from __future__ import annotations

import numpy as np

from vision.board_detection import build_grid, detect_board_corners
from vision.piece_detection import classify_pieces


def _classify(img, cfg):
    corners, _ = detect_board_corners(img, cfg)
    grid = build_grid(img, corners, cfg)
    return classify_pieces(grid.canonical, cfg)


def test_empty_board_all_zero(cfg, load_fixture):
    img, _ = load_fixture("empty_board")
    result = _classify(img, cfg)
    assert (result.board == 0).all(), "空盘不应出现棋子"
    # 背景估计应在木色范围附近(调试保护)
    assert 80 < result.bg_saturation < 200


def test_star_points_not_misread(cfg, load_fixture):
    """星位小黑点(半径 2.5mm)不能被误判为黑棋。"""
    img, _ = load_fixture("empty_board")
    result = _classify(img, cfg)
    for r, c in [(3, 3), (3, 11), (7, 7), (11, 3), (11, 11)]:
        assert result.board[r, c] == 0, f"星位 ({r},{c}) 被误判"


def test_midgame_matrix_exact(cfg, load_fixture):
    img, gt = load_fixture("midgame_board")
    result = _classify(img, cfg)
    expected = np.asarray(gt["board"])
    assert (result.board == expected).all(), _diff_report(result.board, expected)


def test_warped_midgame_matrix_exact(cfg, load_fixture):
    img, gt = load_fixture("midgame_board_warped")
    result = _classify(img, cfg)
    expected = np.asarray(gt["board"])
    assert (result.board == expected).all(), _diff_report(result.board, expected)


def test_piece_confidence(cfg, load_fixture):
    img, _ = load_fixture("midgame_board")
    result = _classify(img, cfg)
    conf = result.confidence
    assert float(conf.min()) >= 0.0 and float(conf.max()) <= 1.0
    assert (conf[result.board != 0] > 0.5).all(), "有棋交点置信度应偏高"


def _diff_report(actual: np.ndarray, expected: np.ndarray) -> str:
    wrong = [(int(r), int(c), int(actual[r, c]), int(expected[r, c]))
             for r in range(15) for c in range(15)
             if actual[r, c] != expected[r, c]]
    return f"不一致交点: {wrong[:20]}"
