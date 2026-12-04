"""棋局观测测试(A):observe() 接口、遮挡检测、多帧稳定性、断线检测。"""
from __future__ import annotations

import cv2
import numpy as np

from common.models import Observation
from vision.observation import VisionSystem


def _skin_ellipse(img, center, axes=(180, 180)):
    """在图像上画一块肤色椭圆,模拟人手遮住棋盘。"""
    hsv_color = np.uint8([[[15, 150, 200]]])
    bgr = tuple(int(v) for v in np.squeeze(cv2.cvtColor(hsv_color, cv2.COLOR_HSV2BGR)))
    out = img.copy()
    cv2.ellipse(out, center, axes, 0, 0, 360, bgr, -1)
    return out


def test_observe_static_image(cfg, load_fixture):
    img, gt = load_fixture("midgame_board")
    system = VisionSystem(cfg)
    obs = system.observe(img)
    assert isinstance(obs, Observation)
    assert obs.stable and obs.reason == "ok"
    assert obs.board == gt["board"]
    assert obs.geometry is not None
    assert len(obs.geometry.grid_pixels) == 15
    assert all(len(row) == 15 for row in obs.geometry.grid_pixels)
    assert obs.frame_id == 0
    assert system.observe(img).frame_id == 1  # 帧号递增


def test_observe_hand_occlusion(cfg, load_fixture):
    img, _ = load_fixture("midgame_board")
    blocked = _skin_ellipse(img, (img.shape[1] // 2, img.shape[0] // 2))
    obs = VisionSystem(cfg).observe(blocked)
    assert not obs.stable
    assert "occlusion" in obs.reason
    assert obs.board is None, "被遮挡时不应输出不可靠棋局"


def test_observe_no_frame_source(cfg):
    obs = VisionSystem(cfg).observe()  # 无相机也无输入帧
    assert obs.board is None and obs.stable is False
    assert obs.reason == "no frame source"


def test_camera_mode_stability(cfg, load_fixture, fake_camera):
    img, _ = load_fixture("empty_board")
    cam = fake_camera([img.copy()] * 10)
    system = VisionSystem(cfg, camera=cam)
    n = cfg["stability"]["min_consistent_frames"]
    obs_list = [system.observe() for _ in range(n)]
    assert all(not o.stable for o in obs_list[:-1]), "未达连续一致帧数前不应 stable"
    assert obs_list[-1].stable
    assert obs_list[-1].reason == "ok"


def test_camera_mode_board_change_unstable(cfg, load_fixture, fake_camera):
    empty, _ = load_fixture("empty_board")
    mid, _ = load_fixture("midgame_board")
    cam = fake_camera([empty.copy()] * 3 + [mid.copy()])
    system = VisionSystem(cfg, camera=cam)
    for _ in range(3):
        system.observe()
    obs = system.observe()
    assert not obs.stable
    assert "unstable" in obs.reason


def test_camera_disconnected(cfg, fake_camera):
    cam = fake_camera([])  # 第一帧就取不到
    obs = VisionSystem(cfg, camera=cam).observe()
    assert obs.board is None
    assert "camera disconnected" in obs.reason
    assert obs.stable is False


def test_reset_clears_temporal_state(cfg, load_fixture, fake_camera):
    img, _ = load_fixture("empty_board")
    cam = fake_camera([img.copy()] * 10)
    system = VisionSystem(cfg, camera=cam)
    n = cfg["stability"]["min_consistent_frames"]
    for _ in range(n):
        system.observe()
    system.reset()
    obs = system.observe()
    assert not obs.stable, "reset 后时间滤波应重新计数"
