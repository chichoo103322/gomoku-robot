"""棋局观测(A):把 取图 -> 去畸变 -> 棋盘定位 -> 棋子分类 串成
统一接口 observe() -> Observation,并负责遮挡检测与多帧稳定性判断。

可靠性语义(与分工规范一致):
- board 为 None 表示本次没有可靠观测(定位失败/被遮挡/画面在动等);
- stable 仅在 无遮挡 + 相机模式下连续 min_consistent_frames 帧棋盘一致
  时为 True;静态图片模式下无遮挡且定位成功即为 True;
- 是否接受某次落子由 B 决定,A 只负责判断图像是否可信。
"""
from __future__ import annotations

import cv2
import numpy as np

from common.models import BoardGeometry, Observation

from .board_detection import BoardGrid, BoardNotFoundError, build_grid, detect_board_corners
from .camera_calibration import Undistorter, load_intrinsics
from .piece_detection import classify_pieces

# 肤色 HSV 范围(两段,覆盖黄种人肤色)。
# V 上限压到 210:本棋盘木色 HSV≈(20,135,244) 与肤色极像,
# 只靠颜色无法区分,靠"木色很亮"排除;光线暗时可能误报,
# 相机模式另有帧间运动检测兜底(见 docs/vision.md 已知局限)。
_SKIN_RANGES = [((0, 40, 70), (25, 255, 210)), ((160, 40, 70), (180, 255, 210))]


class VisionSystem:
    """视觉识别系统。observe() 为对 B 的唯一主接口。"""

    def __init__(self, config: dict, camera=None, undistorter=None,
                 fixed_corners=None):
        self.cfg = config
        self.camera = camera
        self._camera_mode = camera is not None
        # 手动示教四角(TL,TR,BR,BL,图像坐标),作为自动定位的兜底:
        # 自动检测质量好时优先用检测结果(相机小移动时网格能跟随),
        # 检测失败/质量差时退回固定四角。用于自动检测失败的场景
        # 快速验证,或现场固定支架上的人工初始化。相机移动过大时
        # 固定四角会失准,需重新示教。
        self._fixed_corners = (None if fixed_corners is None
                               else np.asarray(fixed_corners, np.float32).reshape(4, 2))

        self._undistorter = undistorter
        if undistorter is None:
            calib_file = config["calibration"]["file"]
            intrinsics = load_intrinsics(calib_file)
            if intrinsics is not None and config["calibration"]["undistort"]:
                self._undistorter = Undistorter(intrinsics)

        self._frame_id = 0
        self._last_board = None       # 相机模式时间滤波用
        self._consistent = 0
        self._prev_gray = None

    def reset(self) -> None:
        """清空时间滤波状态(换局/清盘后调用)。"""
        self._last_board = None
        self._consistent = 0
        self._prev_gray = None

    def _invalidate(self, clear_reference: bool = False) -> None:
        """中断连续有效帧计数(断线/定位失败/遮挡/运动等)。

        中断前的计数不能带到中断后——否则重连/恢复后的第一帧可能
        误报 stable。clear_reference=True(相机断线)时连同帧间运动
        检测的参考图一起清空,重连后第一帧不做运动判断。
        """
        self._consistent = 0
        if clear_reference:
            self._prev_gray = None

    def observe(self, frame=None) -> Observation:
        """采集一帧并输出观测。frame 为 None 时从相机取图。

        相机模式下,stable 只统计"无遮挡、画面静止、定位成功且棋局
        内容一致"的连续有效帧;任何中断(断线/定位失败/质量差/遮挡/
        运动)都会清零计数,恢复后从头再数;有效棋局变化时也从当前
        帧重新计数。单张静态图模式不受计数影响。
        """
        frame_id = self._frame_id
        self._frame_id += 1

        # ---- 1. 取图与去畸变 ----
        if frame is None:
            if self.camera is None:
                return Observation(None, None, False, frame_id, "no frame source")
            ok, frame = self.camera.read()
            if not ok or frame is None:
                self._invalidate(clear_reference=True)  # 断线:计数+运动参考图
                return Observation(None, None, False, frame_id, "camera disconnected")
        if self._undistorter is not None:
            frame = self._undistorter.apply(frame)

        # ---- 2. 运动检测(相机模式:画面在动说明手/臂未离开) ----
        motion = False
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # 先模糊再差分:抑制传感器噪声与自动曝光轻微闪烁(实测曝光
        # 闪烁可造成 5~10 灰度级的帧差,阈值按 12 配置)
        if self._camera_mode and self._prev_gray is not None:
            diff = cv2.absdiff(cv2.GaussianBlur(gray, (5, 5), 0),
                               cv2.GaussianBlur(self._prev_gray, (5, 5), 0))
            motion = float(diff.mean()) > float(self.cfg["stability"]["max_frame_diff_mean"])
        self._prev_gray = gray

        # ---- 3. 棋盘定位 ----
        # 示教四角是兜底而非强制:自动检测质量好时优先用检测结果
        # (相机小幅度移动时网格能跟随棋盘),检测失败或质量差时
        # 退回固定四角。相机移动过大时固定四角会失准,需重新示教。
        if self._fixed_corners is None:
            try:
                corners, quality = detect_board_corners(frame, self.cfg)
            except BoardNotFoundError as e:
                self._invalidate()
                return Observation(None, None, False, frame_id, f"board not found: {e}")
        else:
            try:
                corners, quality = detect_board_corners(frame, self.cfg)
            except BoardNotFoundError:
                corners, quality = self._fixed_corners, 0.0
            if quality > float(self.cfg["board"]["max_border_deviation_px"]):
                corners, quality = self._fixed_corners, 0.0  # 检测不可信,退回示教四角

        # 质量阈值随图像分辨率缩放:同样相对精度的边框,在大图上
        # 的绝对偏差(px)更大(实测 2556px 图质量 4.5px 约等于
        # 1237px 基准图的 2.2px)。配置值为 1200px 基准。
        max_dev = float(self.cfg["board"]["max_border_deviation_px"]) \
            * max(1.0, min(frame.shape[:2]) / 1200.0)
        if quality > max_dev:
            self._invalidate()
            return Observation(
                None, None, False, frame_id,
                f"board detection quality low ({quality:.1f}px > {max_dev:.1f}px)",
            )

        # ---- 4. 遮挡检测(棋盘区内的肤色占比) ----
        occluded = self._occlusion_ratio(frame, corners) > float(
            self.cfg["occlusion"]["skin_ratio_threshold"]
        )
        if occluded:
            self._invalidate()
            return Observation(None, None, False, frame_id, "hand occlusion detected")

        # ---- 5. 网格与棋子分类 ----
        grid: BoardGrid = build_grid(frame, corners, self.cfg)
        grid.quality = quality
        result = classify_pieces(grid.canonical, self.cfg, grid.fill_mask)
        board = result.board.tolist()

        # ---- 6. 时间稳定性 ----
        stable = True
        reason = "ok"
        if self._camera_mode:
            if motion:
                self._invalidate()  # 画面在动:本帧不算有效帧,计数清零
                stable, reason = False, "unstable (motion)"
            else:
                if board == self._last_board:
                    self._consistent += 1
                else:
                    self._consistent = 1  # 棋局变化,从当前帧重新计数
                    self._last_board = board
                if self._consistent < int(self.cfg["stability"]["min_consistent_frames"]):
                    stable, reason = False, "unstable (board changing)"
        elif motion:
            stable, reason = False, "unstable (motion)"

        geometry = BoardGeometry(
            grid_pixels=grid.grid_pixels.tolist(),
            calibration_id=self._calibration_id(),
        )
        return Observation(board=board, geometry=geometry,
                           stable=stable, frame_id=frame_id, reason=reason)

    def _calibration_id(self) -> str:
        base = str(self.cfg["calibration"]["calibration_id"])
        if self._undistorter is not None:
            return f"undistorted:{base}"
        return base

    def _occlusion_ratio(self, frame: np.ndarray, corners: np.ndarray) -> float:
        """棋盘四边形区域内"疑似手部"像素占比。

        木色棋盘在暗光下 HSV 会落入肤色区间(实测 V 降到 209 时整盘
        49% 被误判为手),纯颜色检测不可靠,这里做三层过滤:
        1. 基础肤色掩膜;
        2. 剔除与棋盘本色接近的像素:棋盘本色取四边形内颜色中位数
           (随光照自适应),距其 BGR 距离小于阈值的不算手;
        3. 形态学开运算滤细条 + 只统计面积足够的紧凑色块(手是
           大块,残留噪点是散点)。
        """
        h, w = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        skin = np.zeros((h, w), np.uint8)
        for (lo, hi) in _SKIN_RANGES:
            skin |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        poly = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(poly, np.round(corners).astype(np.int32), 255)
        inside = frame[poly > 0]
        if len(inside) < 100:
            return 0.0
        # 棋盘本色(自适应)排除
        board_bgr = np.median(inside.astype(np.float64), axis=0)
        color_dist = np.linalg.norm(frame.astype(np.float64) - board_bgr, axis=2)
        skin[color_dist < float(self.cfg["occlusion"]["board_color_tolerance"])] = 0
        # 开运算滤细条
        k = max(5, min(h, w) // 150)
        k = k if k % 2 == 1 else k + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, kernel)
        # 只统计足够大的紧凑色块
        n_labels, _, stats, _ = cv2.connectedComponentsWithStats(skin, 8)
        min_blob = float(self.cfg["occlusion"]["min_blob_area_ratio"]) * h * w
        large_area = float(sum(a for a in stats[1:, cv2.CC_STAT_AREA] if a >= min_blob))
        area = float(np.count_nonzero(poly))
        return large_area / max(area, 1e-6)


def observe_image(image_path, config=None) -> Observation:
    """便捷入口:对单张静态图片做一次观测。"""
    from .config import load_vision_config
    cfg = config if config is not None else load_vision_config()
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"无法读取图片: {image_path}")
    return VisionSystem(cfg).observe(img)
