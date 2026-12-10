"""棋局观测测试(A):observe() 接口、遮挡检测、多帧稳定性、断线检测。"""
from __future__ import annotations

import cv2
import numpy as np
import pytest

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


def test_fixed_corners_teaching_mode(cfg, load_fixture):
    """手动示教模式:给定四角后跳过自动定位,仍输出正确棋局。"""
    import json
    from pathlib import Path

    img, _ = load_fixture("midgame_board")
    with open(Path(__file__).resolve().parents[1]
              / "tests/fixtures/vision/midgame_board.json", encoding="utf-8") as f:
        gt = json.load(f)
    corners = np.asarray(gt["corners_px"], np.float32)  # TL,TR,BR,BL
    system = VisionSystem(cfg, fixed_corners=corners)
    obs = system.observe(img)
    assert obs.stable and obs.reason == "ok"
    assert obs.board == gt["board"]
    assert obs.geometry is not None


class _SequenceSource:
    """按序列返回帧;None 表示该次 read 失败(模拟断线)。"""

    def __init__(self, items):
        self.items = list(items)
        self.i = 0

    def read(self):
        if self.i >= len(self.items):
            return False, None
        item = self.items[self.i]
        self.i += 1
        if item is None:
            return False, None
        return True, item


@pytest.mark.parametrize("gap_kind", ["disconnect", "occlusion", "board_lost"])
def test_camera_mode_interrupt_resets_counter(cfg, load_fixture, gap_kind):
    """中断(断线/遮挡/定位失败)后连续计数必须清零,恢复后重新计数。

    验收序列:两帧有效 → 一帧中断 → 三帧有效 →
    stable 标记 [F, F, F, F, F, T]。旧代码会把中断前的计数带到
    恢复后,重连第一帧就误报 True。
    """
    empty, _ = load_fixture("empty_board")
    blank = np.full(empty.shape, 255, np.uint8)
    if gap_kind == "disconnect":
        seq = [empty.copy()] * 2 + [None] + [empty.copy()] * 3
        expected = [False, False, False, False, False, True]
    elif gap_kind == "occlusion":
        blocked = _skin_ellipse(empty, (empty.shape[1] // 2, empty.shape[0] // 2))
        seq = [empty.copy()] * 2 + [blocked] + [empty.copy()] * 3
        expected = [False, False, False, False, False, True]
    else:  # board_lost: 棋盘移出画面/定位失败
        # 定位失败帧本身清一次计数;棋盘回归帧与空白帧帧差大,会再触发
        # 一次运动检测(安全倾向),之后连续 3 帧一致才 stable
        seq = [empty.copy()] * 2 + [blank] + [empty.copy()] * 4
        expected = [False, False, False, False, False, False, True]
    system = VisionSystem(cfg, camera=_SequenceSource(seq))
    flags = [system.observe().stable for _ in seq]
    assert flags == expected, f"{gap_kind}: {flags}"


def test_camera_mode_motion_resets_counter(cfg, load_fixture):
    """画面在动时计数清零;运动有"进入+退出"两帧过渡,恢复后重数。

    运动帧用平移 150px 的棋盘图;帧差经高斯模糊后约 11,故本测试
    显式把阈值降到 10 来触发(默认阈值 12 是为真实相机自动曝光
    闪烁留的余量,不能用贴边帧差做默认阈值测试)。
    """
    import copy

    empty, _ = load_fixture("empty_board")
    shifted = np.roll(empty, 150, axis=1)
    seq = [empty.copy()] * 2 + [shifted] + [empty.copy()] * 4
    cfg2 = copy.deepcopy(cfg)
    cfg2["stability"]["max_frame_diff_mean"] = 10.0
    system = VisionSystem(cfg2, camera=_SequenceSource(seq))
    flags = [system.observe().stable for _ in seq]
    # 帧3(平移帧到达)与帧4(回归)都检测到运动并清零;
    # 帧5-7 静止且棋局一致,第 7 帧才 stable
    assert flags == [False, False, False, False, False, False, True], flags
