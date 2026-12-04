"""相机内参标定测试(A):合成棋盘格图像验证标定与存取。"""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from vision.camera_calibration import (
    Undistorter,
    calibrate,
    collect_chessboard_frames,
    load_intrinsics,
    save_intrinsics,
)


def _chessboard_assets(pattern, square_mm, cell=40):
    """合成棋盘所需的静态资源:外角点、正交棋盘、源四角与角点索引。

    pattern=(9,6) 内角点 -> 方格 10x7 -> 外角点 11x8。
    ext 按行主序排列: ext[i*n_pts_y+j] = (i,j)。
    """
    n_pts_x, n_pts_y = pattern[0] + 2, pattern[1] + 2
    ext = np.zeros((n_pts_x * n_pts_y, 3), np.float32)
    ii, jj = np.meshgrid(np.arange(n_pts_x), np.arange(n_pts_y), indexing="ij")
    ext[:, 0] = ii.ravel() * square_mm
    ext[:, 1] = jj.ravel() * square_mm

    n_sq_x, n_sq_y = n_pts_x - 1, n_pts_y - 1
    ortho = np.full((n_sq_y * cell, n_sq_x * cell), 255, np.uint8)
    for i in range(n_sq_x):
        for j in range(n_sq_y):
            if (i + j) % 2 == 0:
                cv2.rectangle(ortho, (i * cell, j * cell),
                              ((i + 1) * cell, (j + 1) * cell), 0, -1)
    src4 = np.float32([[0, 0], [n_sq_x * cell, 0],
                       [n_sq_x * cell, n_sq_y * cell], [0, n_sq_y * cell]])
    corners_idx = [0, (n_pts_x - 1) * n_pts_y,
                   n_pts_x * n_pts_y - 1, (n_pts_y - 1)]
    return ext, ortho, src4, corners_idx


def _render_chessboard_view(ext, ortho, src4, corners_idx, K, dist, size,
                            rvec, tvec, mapx=None, mapy=None):
    """按给定位姿渲染一帧带畸变的棋盘格 BGR 图。

    渲染方式:正交棋盘图 -> warpPerspective 到无畸变投影 ->
    remap 施加畸变。注意不能逐格 fillConvexPoly 画硬边四边形,
    OpenCV 的角点检测对那种渲染不稳定;warp/remap 的插值图像与
    真实相机成像一致。
    """
    if mapx is None:
        mapx, mapy = _distortion_maps(K, dist, size)
    dpts, _ = cv2.projectPoints(ext, rvec, tvec, K, dist)
    dpts = dpts.reshape(-1, 2)
    upts, _ = cv2.projectPoints(ext, rvec, tvec, K, np.zeros((1, 5), np.float64))
    upts = upts.reshape(-1, 2)
    m = cv2.getPerspectiveTransform(src4, upts[corners_idx].astype(np.float32))
    clean = cv2.warpPerspective(ortho, m, size, borderValue=200)
    distorted = cv2.remap(clean, mapx, mapy, cv2.INTER_LINEAR, borderValue=200)
    return cv2.cvtColor(distorted, cv2.COLOR_GRAY2BGR), dpts


def _synthetic_chessboards(K, dist, pattern=(9, 6), square_mm=20.0,
                           n_views=8, size=(640, 480), seed=42):
    """渲染一组带已知内参/畸变的棋盘格图像。"""
    rng = np.random.default_rng(seed)
    ext, ortho, src4, corners_idx = _chessboard_assets(pattern, square_mm)
    mapx, mapy = _distortion_maps(K, dist, size)

    images = []
    margin = 10
    # 视角多样性是关键:全部近正对的视图会让 fx/fy/畸变系数互相换位
    # (退化配置,拟合 rms 很小但内参错得离谱)。这里 2/3 视图强制
    # 大倾角(≥17°),其余近正对。
    tilt_ranges = [(0.30, 0.70)] * (n_views * 2 // 3) + [(0.0, 0.18)] * (n_views - n_views * 2 // 3)
    attempts = 0
    while len(images) < n_views and attempts < 600:
        attempts += 1
        lo, hi = tilt_ranges[len(images)]
        rvec = np.array([rng.uniform(lo, hi) * rng.choice([-1, 1]),
                         rng.uniform(lo, hi) * rng.choice([-1, 1]),
                         rng.uniform(-0.4, 0.4)], np.float64)
        tvec = np.array([rng.uniform(-120, 120), rng.uniform(-100, 100),
                         480 + rng.uniform(0, 140)], np.float64)
        # 畸变后的角点位置用于越界检查
        dpts, _ = cv2.projectPoints(ext, rvec, tvec, K, dist)
        dpts = dpts.reshape(-1, 2)
        if (dpts[:, 0] < margin).any() or (dpts[:, 0] > size[0] - margin).any() \
           or (dpts[:, 1] < margin).any() or (dpts[:, 1] > size[1] - margin).any():
            continue
        frame, _ = _render_chessboard_view(ext, ortho, src4, corners_idx,
                                           K, dist, size, rvec, tvec,
                                           mapx, mapy)
        images.append(frame)
    assert len(images) == n_views, "未能生成足够多的视角"
    return images


def _distortion_maps(K, dist, size, grid=None):
    """构建"施加畸变"的重映射表: dst(畸变像素) = src(其无畸变对应点)。

    默认全分辨率(grid=None):每个像素都经 undistortPoints 精确计算,
    与理想相机模型一致(逐像素计算 ~0.1s 级,只算一次可忽略)。
    低分辨率网格 + 线性上采样会导致合成图像偏离理想模型,
    使标定 fy 偏小 ~2%(评审已实测 64×48 映射 fy=782 vs 全分辨率 fy=801)。
    """
    w, h = size
    gw, gh = grid if grid is not None else (w, h)
    xs, ys = np.meshgrid(np.linspace(0, w - 1, gw), np.linspace(0, h - 1, gh))
    uv = np.stack([xs, ys], axis=-1).astype(np.float32).reshape(-1, 1, 2)
    norm = cv2.undistortPoints(uv, K, dist).reshape(-1, 2)
    mx = (K[0, 0] * norm[:, 0] + K[0, 2]).reshape(gh, gw)
    my = (K[1, 1] * norm[:, 1] + K[1, 2]).reshape(gh, gw)
    if grid is None:
        return mx.astype(np.float32), my.astype(np.float32)
    mapx = cv2.resize(mx, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    mapy = cv2.resize(my, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    return mapx, mapy


def test_calibrate_recovers_known_intrinsics():
    """全分辨率畸变映射下,标定应恢复已知内参与 k1/k2(实测 rms≈0.11px)。

    注意:calibrate 默认 fix_k3=True(k3 与 k2 强相关,放开会互相
    污染,见 test_calibrate_fix_k3_recovers_k2)。真实相机的高阶项
    同样弱可观测,本测试只对可验证的量做断言。
    """
    K = np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1]], np.float64)
    dist = np.array([[-0.25, 0.08, 0.0, 0.0, 0.0]], np.float64)
    images = _synthetic_chessboards(K, dist, n_views=12)
    result = calibrate(images, pattern_size=(9, 6), square_mm=20.0)
    assert result.rms < 0.3, f"重投影误差过大: {result.rms:.3f}px"
    assert abs(result.camera_matrix[0, 0] - 800) < 10
    assert abs(result.camera_matrix[1, 1] - 800) < 10
    assert abs(result.camera_matrix[0, 2] - 320) < 10
    assert abs(result.camera_matrix[1, 2] - 240) < 10
    # 畸变系数:k1 强可观测,严判;k2 弱可观测,宽判;k3 已固定为 0
    assert abs(result.dist_coeffs[0, 0] + 0.25) < 0.05, "k1 恢复失败"
    assert abs(result.dist_coeffs[0, 1] - 0.08) < 0.15, "k2 恢复失败"
    assert result.dist_coeffs[0, 4] == 0.0


def test_calibrate_fix_k3_recovers_k2():
    """放开 k3 时 k2 被严重污染(合成数据实测差 10 倍以上),fix_k3 恢复。"""
    K = np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1]], np.float64)
    dist = np.array([[-0.25, 0.08, 0.0, 0.0, 0.0]], np.float64)
    images = _synthetic_chessboards(K, dist, n_views=12, seed=99)
    with pytest.warns(UserWarning, match="剔除"):  # seed 99 含坏帧,预期剔除
        free = calibrate(images, pattern_size=(9, 6), square_mm=20.0, fix_k3=False)
        fixed = calibrate(images, pattern_size=(9, 6), square_mm=20.0, fix_k3=True)
    assert abs(fixed.dist_coeffs[0, 1] - 0.08) < abs(free.dist_coeffs[0, 1] - 0.08), \
        f"fix_k3 后 k2 应更接近真值(free={free.dist_coeffs[0, 1]:.3f}, " \
        f"fixed={fixed.dist_coeffs[0, 1]:.3f})"
    assert fixed.dist_coeffs[0, 4] == 0.0


def test_calibrate_rejects_outlier_frames():
    """含角点误检帧的数据集应自动剔除离群帧并恢复 k1。

    seed 99 的视角集里有 3 帧经典检测器定位偏差大的帧(逐帧误差
    ~0.85px,其余 ~0.1px),全部保留时 k1 从 -0.25 崩到 -0.16;
    自动剔除后 k1 恢复。坏帧留在数据里会毁掉整个标定。
    """
    K = np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1]], np.float64)
    dist = np.array([[-0.25, 0.08, 0.0, 0.0, 0.0]], np.float64)
    images = _synthetic_chessboards(K, dist, n_views=12, seed=99)
    with pytest.warns(UserWarning, match="剔除"):
        result = calibrate(images, pattern_size=(9, 6), square_mm=20.0)
    assert result.n_rejected >= 1
    assert result.rms < 0.3, f"剔除后 rms 应显著下降: {result.rms:.3f}px"
    assert abs(result.camera_matrix[0, 0] - 800) < 10
    assert abs(result.dist_coeffs[0, 0] + 0.25) < 0.05


def test_calibrate_rejects_mixed_resolutions():
    """混入不同分辨率的帧必须报错,而不是静默用最后一帧的尺寸。"""
    K = np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1]], np.float64)
    dist = np.array([[-0.25, 0.08, 0.0, 0.0, 0.0]], np.float64)
    images = _synthetic_chessboards(K, dist, n_views=5)
    small = cv2.resize(images[0], (320, 240))
    with pytest.raises(ValueError, match="分辨率不一致"):
        calibrate(images + [small], pattern_size=(9, 6), square_mm=20.0)


def test_pose_distance_same_axis_different_angle():
    """绕同轴 17.2° 与 34.4° 是两个不同姿态,向量夹角为 0 但姿态距离不能为 0。"""
    from vision.camera_calibration import _pose_distance
    d = _pose_distance([0.3, 0, 0], [0, 0, 600], [0.6, 0, 0], [0, 0, 600])
    assert d > 0.25, f"姿态差应约 0.3 rad,实际 {d:.3f}"


def test_pose_distance_translation_direction():
    """水平位置不同、距离相同的两个位姿不能被视为相似。"""
    from vision.camera_calibration import _pose_distance
    d = _pose_distance([0, 0, 0], [-100, 0, 600], [0, 0, 0], [100, 0, 600])
    assert d > 0.25, f"方向差应约 0.33 rad,实际 {d:.3f}"


def test_pose_distance_identical_is_zero():
    from vision.camera_calibration import _pose_distance
    assert _pose_distance([0.3, -0.1, 0.05], [50, -30, 600],
                          [0.3, -0.1, 0.05], [50, -30, 600]) < 1e-6


def test_board_tilt_ignores_in_plane_rotation():
    """绕光轴的纯平面内旋转不改变棋盘平面倾斜角,不能计入倾斜样本。"""
    from vision.camera_calibration import _board_tilt_rad
    assert _board_tilt_rad([0, 0, 0.3]) < 1e-6
    assert abs(_board_tilt_rad([0.3, 0, 0]) - 0.3) < 0.01
    assert abs(_board_tilt_rad([0, 0.5, 0]) - 0.5) < 0.01


def test_collect_in_plane_rotation_not_counted_as_tilt(fake_camera):
    """姿态各异的纯平面内旋转帧,不应被统计为倾斜样本。

    注:经典 findChessboardCorners 对平面内旋转 >~17°(0.3 rad)会
    漏检(合成数据实测 0.4 rad 起失败),故本测试旋转角取 0.1~0.3。
    """
    K = np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1]], np.float64)
    dist = np.array([[-0.25, 0.08, 0.0, 0.0, 0.0]], np.float64)
    ext, ortho, src4, corners_idx = _chessboard_assets((9, 6), 20.0)
    mapx, mapy = _distortion_maps(K, dist, (640, 480))
    frames = []
    for rz in (0.1, 0.2, 0.3):
        frame, _ = _render_chessboard_view(ext, ortho, src4, corners_idx,
                                           K, dist, (640, 480),
                                           np.array([0.0, 0.0, rz]),
                                           np.array([0.0, 0.0, 600.0]),
                                           mapx, mapy)
        frames.append(frame)
    src = fake_camera(frames)
    with pytest.warns(UserWarning, match="倾斜"):
        collected = collect_chessboard_frames(src, pattern_size=(9, 6),
                                              square_mm=20.0, max_frames=3,
                                              min_pose_distance=0.05,
                                              min_tilt_rad=0.2,
                                              min_tilted_frames=1)
    assert len(collected) == 3, "姿态各异,应全部保留"


# ---- 第三轮评审新增:采集退出机制 / 倾斜阈值与方向 / 原始帧索引 ----


class _EndlessCamera:
    """持续输出同一帧的视频流(真实相机不会自己断开)。"""

    def __init__(self, frame):
        self.frame = frame

    def read(self):
        return True, self.frame.copy()


class _InterruptSource:
    """读满 N 帧后抛出 KeyboardInterrupt。"""

    def __init__(self, frames, raise_after):
        self.frames = list(frames)
        self.raise_after = raise_after
        self.n = 0

    def read(self):
        if self.n >= self.raise_after:
            raise KeyboardInterrupt
        frame = self.frames[self.n]
        self.n += 1
        return True, frame


def _K_dist():
    K = np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1]], np.float64)
    dist = np.array([[-0.25, 0.08, 0.0, 0.0, 0.0]], np.float64)
    return K, dist


def test_collect_terminates_on_endless_source():
    """真实相机是持续视频流:姿态重复时靠 max_attempts 退出,不能死循环。"""
    K, dist = _K_dist()
    images = _synthetic_chessboards(K, dist, n_views=1)
    src = _EndlessCamera(images[0])
    with pytest.warns(UserWarning, match="未采满"), \
            pytest.warns(UserWarning, match="旋转姿态"):
        frames = collect_chessboard_frames(src, pattern_size=(9, 6),
                                           square_mm=20.0, max_frames=25,
                                           max_attempts=30,
                                           min_tilted_frames=0)
    assert len(frames) == 1, "姿态不变的视频流只应保留 1 帧"


def test_collect_should_stop_callback(fake_camera):
    """调用方可通过回调主动结束采集(按键/UI)。"""
    K, dist = _K_dist()
    images = _synthetic_chessboards(K, dist, n_views=12)
    src = fake_camera(images)
    reads = {"n": 0}

    def stop():
        reads["n"] += 1
        return reads["n"] >= 5

    frames = collect_chessboard_frames(src, pattern_size=(9, 6),
                                       square_mm=20.0, max_frames=25,
                                       should_stop=stop, min_tilted_frames=0)
    assert reads["n"] == 5
    assert 2 <= len(frames) <= 5


def test_collect_keyboard_interrupt_returns_partial():
    """Ctrl+C 中断时已采帧应原样返回,而不是全部丢失。"""
    K, dist = _K_dist()
    images = _synthetic_chessboards(K, dist, n_views=12)
    src = _InterruptSource(images, raise_after=5)
    frames = collect_chessboard_frames(src, pattern_size=(9, 6),
                                       square_mm=20.0, max_frames=25,
                                       min_tilted_frames=0)
    assert len(frames) == 5


def test_collect_default_tilt_threshold_0_26(fake_camera):
    """默认倾斜阈值 0.26 rad(≈15°),与文档推荐一致;0.2 rad 不计入。"""
    K, dist = _K_dist()
    ext, ortho, src4, corners_idx = _chessboard_assets((9, 6), 20.0)
    mapx, mapy = _distortion_maps(K, dist, (640, 480))
    frames = []
    for rz in (0.0, 0.15):
        frame, _ = _render_chessboard_view(ext, ortho, src4, corners_idx,
                                           K, dist, (640, 480),
                                           np.array([0.2, 0.0, rz]),
                                           np.array([0.0, 0.0, 600.0]),
                                           mapx, mapy)
        frames.append(frame)
    src = fake_camera(frames)
    with pytest.warns(UserWarning, match="倾斜"):
        collect_chessboard_frames(src, pattern_size=(9, 6), square_mm=20.0,
                                  max_frames=2, min_pose_distance=0.05,
                                  min_tilted_frames=1)  # 用默认 min_tilt_rad


def test_collect_warns_single_tilt_direction(fake_camera):
    """全部绕同一轴倾斜时,即使数量足够也应提示方向单一。"""
    K, dist = _K_dist()
    ext, ortho, src4, corners_idx = _chessboard_assets((9, 6), 20.0)
    mapx, mapy = _distortion_maps(K, dist, (640, 480))
    frames = []
    for rz in (0.0, 0.15, 0.3):
        frame, _ = _render_chessboard_view(ext, ortho, src4, corners_idx,
                                           K, dist, (640, 480),
                                           np.array([0.4, 0.0, rz]),
                                           np.array([0.0, 0.0, 600.0]),
                                           mapx, mapy)
        frames.append(frame)
    src = fake_camera(frames)
    with pytest.warns(UserWarning, match="方向"):
        collected = collect_chessboard_frames(src, pattern_size=(9, 6),
                                              square_mm=20.0, max_frames=3,
                                              min_pose_distance=0.05,
                                              min_tilt_rad=0.26,
                                              min_tilted_frames=1)
    assert len(collected) == 3


def _local_bulge(frame, center, radius, amp):
    """在图像局部加一个径向鼓包位移,模拟角点检测偏差的坏帧。"""
    h, w = frame.shape[:2]
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32),
                         np.arange(h, dtype=np.float32))
    dx = xs - center[0]
    dy = ys - center[1]
    r2 = dx * dx + dy * dy
    k = amp * np.exp(-r2 / (2.0 * radius * radius))
    mapx = (xs + dx * k).astype(np.float32)
    mapy = (ys + dy * k).astype(np.float32)
    return cv2.remap(frame, mapx, mapy, cv2.INTER_LINEAR)


def test_calibrate_reports_original_frame_indices():
    """剔除帧编号必须是原始输入编号,多轮剔除时不能被本地索引污染。

    向第 5、9 帧注入局部鼓包畸变(模拟角点误检):不剔除时两帧坏帧
    会把 k1 从 -0.25 拖到 -0.21;剔除后 k1 恢复,且报告的编号是
    原始编号 (5, 9)。
    """
    K, dist = _K_dist()
    images = _synthetic_chessboards(K, dist, n_views=12, seed=42)
    for i in (5, 9):
        images[i] = _local_bulge(images[i], (420, 300), 90, 0.06)
    with pytest.warns(UserWarning, match="剔除"):
        result = calibrate(images, pattern_size=(9, 6), square_mm=20.0)
    assert result.rejected_indices == (5, 9)
    assert result.n_rejected == 2
    assert result.rms < 0.3
    assert abs(result.dist_coeffs[0, 0] + 0.25) < 0.05


def test_calibrate_stable_across_seeds():
    """多随机种子的合成数据都应稳定恢复内参与 k1/k2(fix_k3+剔除)。

    容差依据 30 组随机种子实验实测:fx/fy 最大偏差 13px、k1 最大
    偏差 0.018、k2 最大偏差 0.178。k2 弱可观测,容差放宽到 0.2,
    不为了测试数字好看而收紧。
    """
    K, dist = _K_dist()
    import warnings as _w
    for seed in (42, 7, 99, 123, 2024, 33, 314, 2718, 555, 808):
        images = _synthetic_chessboards(K, dist, n_views=16, seed=seed)
        with _w.catch_warnings():
            _w.simplefilter("ignore")  # 离群剔除警告属预期
            result = calibrate(images, pattern_size=(9, 6), square_mm=20.0)
        assert result.rms < 0.5, f"seed {seed} rms={result.rms:.3f}"
        assert abs(result.camera_matrix[0, 0] - 800) < 15, f"seed {seed} fx 偏差"
        assert abs(result.camera_matrix[1, 1] - 800) < 15, f"seed {seed} fy 偏差"
        assert abs(result.dist_coeffs[0, 0] + 0.25) < 0.05, f"seed {seed} k1"
        assert abs(result.dist_coeffs[0, 1] - 0.08) < 0.2, f"seed {seed} k2"


def test_calibrate_strict_diversity_rejects_fronto_parallel():
    """全部正对的帧集拟合 rms 极小但 fx 严重偏差,严格模式必须拒绝。

    实测(8 帧正对、不同位置/距离):rms≈0.057px 而 fx 偏差 80px。
    这是标定最经典的陷阱:拟合得好 ≠ 参数真实。collect 阶段只发
    警告,calibrate 必须自己把关(默认 strict_diversity=True)。
    """
    K, dist = _K_dist()
    ext, ortho, src4, corners_idx = _chessboard_assets((9, 6), 20.0)
    mapx, mapy = _distortion_maps(K, dist, (640, 480))
    tvecs = [[-100, 0, 550], [100, 0, 550], [0, -80, 600], [0, 80, 600],
             [-80, -60, 650], [80, 60, 650], [-40, 40, 700], [40, -40, 700]]
    frames = []
    for t in tvecs:
        frame, _ = _render_chessboard_view(ext, ortho, src4, corners_idx,
                                           K, dist, (640, 480),
                                           np.zeros(3), np.array(t, np.float64),
                                           mapx, mapy)
        frames.append(frame)
    with pytest.raises(ValueError, match="质量检查"):
        calibrate(frames, pattern_size=(9, 6), square_mm=20.0)  # 默认严格
    with pytest.warns(UserWarning, match="质量检查"):
        result = calibrate(frames, pattern_size=(9, 6), square_mm=20.0,
                           strict_diversity=False)
    # 强制继续得到的是退化解:rms 很小但 fx 严重偏差(锁定这个陷阱)
    assert result.rms < 0.2
    assert abs(result.camera_matrix[0, 0] - 800) > 50


def test_collect_timeout_seconds():
    """timeout_seconds 超时后应返回已采帧(真实相机不会自己结束)。"""
    K, dist = _K_dist()
    images = _synthetic_chessboards(K, dist, n_views=1)
    src = _EndlessCamera(images[0])
    with pytest.warns(UserWarning, match="超过"), \
            pytest.warns(UserWarning, match="旋转姿态"):
        frames = collect_chessboard_frames(src, pattern_size=(9, 6),
                                           square_mm=20.0, max_frames=25,
                                           max_attempts=10**9,
                                           timeout_seconds=0.6,
                                           min_tilted_frames=0)
    assert 1 <= len(frames) <= 25


def test_no_outlier_frames():
    """逐帧重投影误差不应出现离群帧(棋盘尺寸/对应关系错误的表征)。

    历史上出现过两帧最大误差 13px,根因是合成棋盘少画一行一列方格,
    检测器找到的子格与实际棋盘对应关系偏移半格;修复后逐帧最大
    误差 < 1px,本测试锁定该回归。
    """
    K = np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1]], np.float64)
    dist = np.array([[-0.25, 0.08, 0.0, 0.0, 0.0]], np.float64)
    images = _synthetic_chessboards(K, dist, n_views=12)
    result = calibrate(images, pattern_size=(9, 6), square_mm=20.0)
    objp = np.zeros((9 * 6, 3), np.float32)
    objp[:, :2] = np.mgrid[0:9, 0:6].T.reshape(-1, 2) * 20.0
    # 重投影需要每帧的角点与外参,直接用 calibrateCamera 复算
    obj_points, img_points = [], []
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    for frame in images:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, (9, 6), None)
        assert found
        obj_points.append(objp)
        img_points.append(cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                           criteria))
    _, K2, d2, rvecs, tvecs = cv2.calibrateCamera(
        obj_points, img_points, (640, 480), None, None)
    for i, (rvec, tvec) in enumerate(zip(rvecs, tvecs)):
        proj, _ = cv2.projectPoints(objp, rvec, tvec, K2, d2)
        proj = proj.reshape(-1, 2)
        ip = img_points[i].reshape(-1, 2)
        err = np.hypot(proj[:, 0] - ip[:, 0], proj[:, 1] - ip[:, 1])
        assert err.max() < 2.0, f"帧 {i} 最大重投影误差 {err.max():.2f}px,存在离群"


def test_undistorter_applies(cfg):
    K = np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1]], np.float64)
    dist = np.array([[-0.25, 0.08, 0.0, 0.0, 0.0]], np.float64)
    from vision.camera_calibration import CameraIntrinsics
    intrinsics = CameraIntrinsics(K, dist, (640, 480), 0.0)
    und = Undistorter(intrinsics)
    img = np.zeros((480, 640, 3), np.uint8)
    out = und.apply(img)
    assert out.shape == img.shape


def test_undistorter_warns_on_size_change():
    K = np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1]], np.float64)
    dist = np.array([[-0.25, 0.08, 0.0, 0.0, 0.0]], np.float64)
    from vision.camera_calibration import CameraIntrinsics
    intrinsics = CameraIntrinsics(K, dist, (640, 480), 0.0)
    und = Undistorter(intrinsics)
    und.apply(np.zeros((480, 640, 3), np.uint8))  # 同尺寸:不告警
    with pytest.warns(UserWarning, match="标定尺寸"):
        out = und.apply(np.zeros((240, 320, 3), np.uint8))
    assert out.shape == (240, 320, 3)
    und.apply(np.zeros((240, 320, 3), np.uint8))  # 只告警一次


def test_collect_dedups_similar_poses(fake_camera):
    """同一姿态连拍只应保留一帧:数量够了不等于数据丰富。"""
    K = np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1]], np.float64)
    dist = np.array([[-0.25, 0.08, 0.0, 0.0, 0.0]], np.float64)
    images = _synthetic_chessboards(K, dist, n_views=1)
    src = fake_camera([images[0].copy()] * 20)
    with pytest.warns(UserWarning, match="旋转姿态"):  # 只剩 1 帧,多样性不足
        frames = collect_chessboard_frames(src, pattern_size=(9, 6),
                                           square_mm=20.0, max_frames=20,
                                           min_tilted_frames=0)  # 本测试只看去重
    assert len(frames) == 1


def test_collect_keeps_diverse_views(fake_camera):
    K = np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1]], np.float64)
    dist = np.array([[-0.25, 0.08, 0.0, 0.0, 0.0]], np.float64)
    images = _synthetic_chessboards(K, dist, n_views=12)
    src = fake_camera(images)
    frames = collect_chessboard_frames(src, pattern_size=(9, 6),
                                       square_mm=20.0, max_frames=12)
    assert len(frames) >= 8, f"多样性筛选过严,仅保留 {len(frames)} 帧"


def test_collect_warns_on_low_tilt(fake_camera):
    K = np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1]], np.float64)
    dist = np.array([[-0.25, 0.08, 0.0, 0.0, 0.0]], np.float64)
    images = _synthetic_chessboards(K, dist, n_views=6)
    src = fake_camera(images)
    with pytest.warns(UserWarning, match="倾斜"):
        frames = collect_chessboard_frames(src, pattern_size=(9, 6),
                                           square_mm=20.0, max_frames=6,
                                           min_tilt_rad=100.0)  # 不可能满足
    assert len(frames) == 6, "警告不应阻止采集,由标定方决定如何处理"


def test_save_load_roundtrip(tmp_path):
    K = np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1]], np.float64)
    dist = np.array([[-0.25, 0.08, 0.0, 0.0, 0.0]], np.float64)
    from vision.camera_calibration import CameraIntrinsics
    intrinsics = CameraIntrinsics(K, dist, (640, 480), 0.12, source="synthetic")
    path = tmp_path / "intrinsics.yaml"
    save_intrinsics(path, intrinsics)
    loaded = load_intrinsics(path)
    assert loaded is not None
    assert np.allclose(loaded.camera_matrix, K)
    assert np.allclose(loaded.dist_coeffs, dist)
    assert loaded.image_size == (640, 480)
    assert loaded.source == "synthetic"


def test_load_missing_returns_none(tmp_path):
    assert load_intrinsics(tmp_path / "nope.yaml") is None


def test_calibrate_insufficient_frames():
    with pytest.raises(ValueError):
        calibrate([np.zeros((100, 100, 3), np.uint8)])


# ---- 第五轮评审新增:旋转多样性与位置多样性分离 / RMS 门槛 / 内参合理性 ----


def test_analyze_diversity_identical_rotation_varying_position():
    """同一旋转+不同位置:位置变化不能算旋转多样性,必须报告问题。"""
    from vision.camera_calibration import _analyze_diversity
    rvec = np.array([0.35, 0.4, 0.05])
    tvecs = [[x, y, z] for x in (-100, 0, 100) for y in (-80, 0, 80)
             for z in (550, 650)]
    poses = [(rvec.copy(), np.array(t, np.float64)) for t in tvecs]
    problems = _analyze_diversity(poses)
    assert any("旋转姿态" in p for p in problems), f"未检出旋转单一: {problems}"
    # 倾斜帧数与方向检查都应被同一方向骗过——单独断言方向检查也报问题
    assert any("倾斜方向" in p for p in problems), f"未检出方向单一: {problems}"


def test_calibrate_rejects_identical_rotation_varying_position():
    """同一旋转+变位置的真实退化集:严格模式必须拒绝(评审实测 fx 偏差 70%)。"""
    K, dist = _K_dist()
    ext, ortho, src4, corners_idx = _chessboard_assets((9, 6), 20.0)
    mapx, mapy = _distortion_maps(K, dist, (640, 480))
    rvec = np.array([0.35, 0.4, 0.05])
    frames = []
    for x in (-100, -50, 0, 50, 100):
        for z in (550, 620, 700):
            frame, _ = _render_chessboard_view(ext, ortho, src4, corners_idx,
                                               K, dist, (640, 480),
                                               rvec, np.array([x, 0.0, z]),
                                               mapx, mapy)
            frames.append(frame)
    assert len(frames) == 15
    with pytest.raises(ValueError, match="旋转姿态"):
        calibrate(frames, pattern_size=(9, 6), square_mm=20.0)
    with pytest.warns(UserWarning, match="旋转姿态"):
        result = calibrate(frames, pattern_size=(9, 6), square_mm=20.0,
                           strict_diversity=False)
    # 强制继续得到的是退化解(锁定陷阱)
    assert abs(result.camera_matrix[0, 0] - 800) > 50


def test_calibrate_max_rms_gate():
    """重投影误差超过 max_rms 上限时严格模式必须拒绝。"""
    K, dist = _K_dist()
    images = _synthetic_chessboards(K, dist, n_views=12, seed=42)  # rms≈0.11
    with pytest.raises(ValueError, match="重投影误差"):
        calibrate(images, pattern_size=(9, 6), square_mm=20.0, max_rms=0.01)


def test_intrinsics_sanity_unit():
    """内参合理性检查:拦截明显异常的值(数量级门槛)。"""
    from vision.camera_calibration import _intrinsics_sanity
    K_ok = np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1]], np.float64)
    dist_ok = np.array([[-0.25, 0.08, 0, 0, 0]], np.float64)
    assert _intrinsics_sanity(K_ok, dist_ok, (640, 480)) == []
    K_bad = np.array([[-200, 0, 320], [0, 800, 240], [0, 0, 1]], np.float64)
    assert any("焦距" in p for p in _intrinsics_sanity(K_bad, dist_ok, (640, 480)))
    K_bad2 = np.array([[800, 0, 9999], [0, 800, 240], [0, 0, 1]], np.float64)
    assert any("主点" in p for p in _intrinsics_sanity(K_bad2, dist_ok, (640, 480)))
    dist_bad = np.array([[-3.0, 0.0, 0, 0, 0]], np.float64)
    assert any("畸变" in p for p in _intrinsics_sanity(K_ok, dist_bad, (640, 480)))
