"""回归测试：真实相机空盘与覆盖四角的黑白棋。"""
from pathlib import Path

import cv2
import numpy as np

from vision.observation import VisionSystem


def test_camera_empty_board_and_corner_stones(cfg):
    path = Path(__file__).parent / "fixtures/vision/camera_empty_board.png"
    frame = cv2.imread(str(path))
    assert frame is not None
    # 从这帧原始照片人工标注最外圈的四个交点，单位为像素。
    corners = np.float32([[165, 53], [531, 45], [521, 432], [106, 394]])

    empty = VisionSystem(cfg).observe(frame)
    assert empty.stable, empty.reason
    assert np.count_nonzero(empty.board) == 0
    measured = np.asarray(empty.geometry.grid_pixels)[[0, 0, 14, 14], [0, 14, 14, 0]]
    np.testing.assert_allclose(measured, corners, atol=5)

    # 将棋子按格距放到同一真实背景上，包含被覆盖的四个角点。
    black = [(0, 0), (3, 3), (3, 11), (7, 7), (14, 0), (14, 14)]
    white = [(0, 14), (11, 3), (11, 11)]
    expected = np.zeros((15, 15), dtype=np.int8)
    reference = np.float32([[0, 0], [14, 0], [14, 14], [0, 14]])
    to_camera = cv2.getPerspectiveTransform(reference, corners)
    for locations, color, value in [(black, (46, 47, 48), 1), (white, (208, 216, 220), -1)]:
        for r, c in locations:
            pt = cv2.perspectiveTransform(np.float32([[[c, r]]]), to_camera)[0, 0]
            cv2.circle(frame, tuple(pt.round().astype(int)), 13, color, -1, cv2.LINE_AA)
            expected[r, c] = value

    observed = VisionSystem(cfg).observe(frame)
    assert observed.stable, observed.reason
    np.testing.assert_array_equal(observed.board, expected)


def test_lab_frame_detects_main_board(cfg):
    image = cv2.imread(str(Path(__file__).parent / "fixtures/vision/board_camera_frame.png"))
    assert image is not None
    observation = VisionSystem(cfg).observe(image)
    assert observation.stable, observation.reason
    board = np.array(observation.board)
    assert np.argwhere(board == 1).tolist() == [
        [0, 2], [4, 6], [6, 5], [7, 5], [7, 7], [11, 3], [11, 6],
    ]
    assert np.argwhere(board == -1).tolist() == [[0, 0], [5, 3], [14, 14]]
    corners = np.array(observation.geometry.grid_pixels)[[0, 0, 14, 14], [0, 14, 14, 0]]
    np.testing.assert_allclose(corners, [[246, 48], [502, 56], [538, 284], [205, 267]], atol=3)
