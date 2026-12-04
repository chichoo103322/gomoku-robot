"""相机内参标定(A):张正友棋盘格标定、畸变校正、内参存取。

用法(现场):
    from vision.camera_calibration import collect_chessboard_frames, calibrate, save_intrinsics
    frames = collect_chessboard_frames(camera, pattern_size=(9, 6), max_frames=25)
    intrinsics = calibrate(frames, pattern_size=(9, 6), square_mm=20.0)
    save_intrinsics("config/camera_intrinsics.yaml", intrinsics)

生成的内参文件属于设备相关数据,默认被 .gitignore 排除;
如需共享,记录相机型号与标定日期(见 docs/vision.md)。
"""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import yaml


@dataclass
class CameraIntrinsics:
    camera_matrix: np.ndarray          # (3,3)
    dist_coeffs: np.ndarray            # (1,5)
    image_size: tuple[int, int]        # (w, h)
    rms: float                         # 重投影误差(px)
    source: str = ""                   # 相机型号/标定日期等来源说明
    n_rejected: int = 0                # 标定时被剔除的离群帧数
    rejected_indices: tuple = ()       # 被剔除帧的原始输入编号


def collect_chessboard_frames(source, pattern_size: tuple[int, int] = (9, 6),
                              square_mm: float = 20.0, max_frames: int = 25,
                              min_pose_distance: float = 0.2,
                              min_tilt_rad: float = 0.26,
                              min_tilted_frames: int = 3,
                              max_attempts: int = 1000,
                              timeout_seconds: float | None = None,
                              should_stop=None) -> list[np.ndarray]:
    """从相机/图像源收集用于标定的棋盘格帧,带姿态多样性筛选。

    只有检出棋盘角的帧才进入候选;随后用名义内参(焦距取图像长边)
    对每帧做 solvePnP 估计姿态,与已接受帧比较姿态距离:
    - 姿态太相似的帧(同一角度连拍)会被跳过,数量够了不等于数据丰富;
    - 结束时检查倾斜帧数量与方向覆盖,不足会发出警告——
      全部近正对的视角会让 fx/fy 与畸变系数互相换位(退化配置,
      拟合残差很小但内参错得离谱,见 test_vision_calibration 的说明)。

    退出条件(真实相机是持续视频流,不能假定 read() 会断开):
    - 采满 max_frames;
    - 读取次数达到 max_attempts(默认 1000 帧,约 30fps 下 33 秒);
    - 超过 timeout_seconds(若设置);
    - should_stop 回调返回 True(供调用方做按键/UI 主动结束);
    - source.read() 失败或 Ctrl+C 中断(已采帧原样返回)。

    参数在真机上按采集效果调整;名义内参只用于相对比较,不影响
    最终标定精度。
    """
    objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
    objp[:, :2] = (np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2)
                   * square_mm)

    frames: list[np.ndarray] = []
    poses: list[tuple[np.ndarray, np.ndarray]] = []
    k_nom = None
    t_start = time.monotonic()
    attempts = 0
    try:
        while len(frames) < max_frames:
            if attempts >= max_attempts:
                warnings.warn(
                    f"读取 {max_attempts} 帧后仍未采满 {max_frames} 帧,提前结束"
                    f"(当前 {len(frames)} 帧)。移动标定板改变姿态,或调大 "
                    f"max_attempts。",
                    stacklevel=2,
                )
                break
            if timeout_seconds is not None \
                    and time.monotonic() - t_start > timeout_seconds:
                warnings.warn(
                    f"超过 {timeout_seconds}s 仍未采满 {max_frames} 帧,提前结束"
                    f"(当前 {len(frames)} 帧)。",
                    stacklevel=2,
                )
                break
            if should_stop is not None and should_stop():
                break
            attempts += 1
            ok, frame = source.read()
            if not ok or frame is None:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            found, corners = cv2.findChessboardCorners(gray, pattern_size, None)
            if not found:
                continue
            if k_nom is None:
                h, w = gray.shape[:2]
                f_nom = float(max(w, h))
                k_nom = np.array(
                    [[f_nom, 0, w / 2.0], [0, f_nom, h / 2.0], [0, 0, 1]],
                    np.float64,
                )
            ok_pose, rvec, tvec = cv2.solvePnP(objp, corners, k_nom, None)
            if not ok_pose:
                continue
            if any(_pose_distance(rvec, tvec, r0, t0) < min_pose_distance
                   for r0, t0 in poses):
                continue
            frames.append(frame)
            poses.append((rvec, tvec))
    except KeyboardInterrupt:
        pass  # 用户主动中断,已采帧原样返回

    _warn_if_poor_diversity(frames, poses, min_tilt_rad, min_tilted_frames)
    return frames


# 判定两个旋转姿态"互异"的最小角度差(rad)
_ROTATION_DISTINCT_RAD = 0.2
# 判定两个倾斜方向"互异"的最小方向夹角(rad)
_TILT_DIRECTION_DISTINCT_RAD = 1.0  # ≈57°,要求大致正交的方向覆盖


def _analyze_diversity(poses, min_tilt_rad: float = 0.26,
                       min_tilted_frames: int = 3,
                       min_distinct_rotations: int = 4,
                       min_tilt_directions: int = 2) -> list[str]:
    """姿态多样性分析,返回问题列表(空列表 = 通过)。

    供 collect_chessboard_frames(警告)与 calibrate(严格模式)共用。
    **旋转多样性与位置多样性分开统计**——平移不能代替旋转:
    - 旋转多样性:只按旋转姿态贪心去重,要求互异旋转 ≥ 4 个
      (角度差 ≥ 11.5°)。同一旋转+不同位置的帧集是退化的,实测
      fx 偏差可达 70%;
    - 倾斜帧数:棋盘平面相对光轴倾斜 ≥ min_tilt_rad 的帧数;
    - 倾斜方向:倾斜法线的方向(atan2(ny, nx))贪心去重,要求 ≥ 2 个
      方向差 ≥ 57° 的有效方向。单一斜向倾斜同时具有 nx/ny 两个分量,
      旧版"两轴覆盖"检查会被骗过,必须按真实方向去重。

    拟合残差小不代表内参正确:全部正对(或同旋转)的帧集会让
    fx/fy 与畸变系数互相换位,拟合 rms 可以小到 0.05px 而 fx 偏差
    超过 10%(实测)。姿态多样性是标定有效性的必要条件。
    """
    problems = []

    # 1) 旋转多样性(平移不参与)
    distinct_rot: list[np.ndarray] = []
    for rvec, _ in poses:
        if all(_rotation_distance(rvec, r0) >= _ROTATION_DISTINCT_RAD
               for r0 in distinct_rot):
            distinct_rot.append(np.asarray(rvec, np.float64).ravel())
    if len(distinct_rot) < min_distinct_rotations:
        problems.append(
            f"互异旋转姿态仅 {len(distinct_rot)} 个(建议 ≥ {min_distinct_rotations}),"
            f"位置变化不能代替旋转多样性"
        )

    # 2) 倾斜帧数
    tilted = sum(1 for rvec, _ in poses
                 if _board_tilt_rad(rvec) >= min_tilt_rad)
    if tilted < min_tilted_frames:
        problems.append(
            f"倾斜角 ≥ {min_tilt_rad:.2f} rad 的仅 {tilted} 帧"
            f"(建议 ≥ {min_tilted_frames})"
        )

    # 3) 倾斜方向:按真实方向去重,而不是按分量覆盖
    if tilted >= 1:
        directions = []
        for rvec, _ in poses:
            if _board_tilt_rad(rvec) >= min_tilt_rad:
                R, _ = cv2.Rodrigues(np.asarray(rvec, np.float64).reshape(3, 1))
                directions.append(float(np.arctan2(R[1, 2], R[0, 2])))
        distinct_dir: list[float] = []
        for d in directions:
            if all(_angular_diff(d, d0) >= _TILT_DIRECTION_DISTINCT_RAD
                   for d0 in distinct_dir):
                distinct_dir.append(d)
        if len(distinct_dir) < min_tilt_directions:
            problems.append(
                f"有效倾斜方向仅 {len(distinct_dir)} 个"
                f"(建议 ≥ {min_tilt_directions} 个、方向差 ≥ "
                f"{_TILT_DIRECTION_DISTINCT_RAD * 57.3:.0f}°)"
            )
    return problems


def _angular_diff(a: float, b: float) -> float:
    """两个角度的最小夹角(rad),处理 ±π 环绕。"""
    d = abs(a - b) % (2.0 * np.pi)
    return float(min(d, 2.0 * np.pi - d))


def _warn_if_poor_diversity(frames, poses, min_tilt_rad, min_tilted_frames):
    """倾斜数量与方向覆盖检查(不足只警告,由调用方决定是否重采)。"""
    problems = _analyze_diversity(poses, min_tilt_rad=min_tilt_rad,
                                  min_tilted_frames=min_tilted_frames)
    if problems:
        warnings.warn(
            f"标定帧多样性不足(已采 {len(frames)} 帧):" + ";".join(problems)
            + "。多角度、多方向倾斜采集可以避免 fx/fy 与畸变系数退化,建议重采。",
            stacklevel=2,
        )


def _rotation_distance(rvec1, rvec2) -> float:
    """两个旋转姿态的角度差(rad):相对旋转 R1·R2ᵀ 的旋转角。

    **不能**直接用两个旋转向量的夹角——[0.3,0,0] 与 [0.6,0,0] 是
    绕同轴 17.2° 与 34.4° 的两个不同姿态,但向量夹角为 0。
    """
    r1 = np.asarray(rvec1, np.float64).reshape(3, 1)
    r2 = np.asarray(rvec2, np.float64).reshape(3, 1)
    R1, _ = cv2.Rodrigues(r1)
    R2, _ = cv2.Rodrigues(r2)
    R_rel = R1 @ R2.T
    cos_rot = (np.trace(R_rel) - 1.0) / 2.0
    return float(np.arccos(np.clip(cos_rot, -1.0, 1.0)))


def _pose_distance(rvec1, tvec1, rvec2, tvec2) -> float:
    """两个位姿的差异度量:旋转姿态角差(rad) + 平移方向差 + 相对距离差。

    - 旋转:见 _rotation_distance;
    - 平移:同时比较方向(单位向量夹角)与距离(相对差)。
      **不能**只比较模长——[-100,0,600] 与 [100,0,600] 距离相同,
      但在图像中棋盘位置水平移动了很大距离。

    只用于筛选相似帧,名义焦距下的 tvec 尺度即可满足需要。
    """
    rot = _rotation_distance(rvec1, rvec2)

    t1 = np.asarray(tvec1, np.float64).ravel()
    t2 = np.asarray(tvec2, np.float64).ravel()
    d1, d2 = float(np.linalg.norm(t1)), float(np.linalg.norm(t2))
    if d1 < 1e-6 or d2 < 1e-6:
        direction = 0.0
    else:
        cos_dir = np.clip(float(np.dot(t1, t2) / (d1 * d2)), -1.0, 1.0)
        direction = float(np.arccos(cos_dir))
    distance = abs(d1 - d2) / max(d1, d2, 1e-6)
    return rot + direction + distance


def _board_tilt_rad(rvec) -> float:
    """棋盘平面相对相机光轴的倾斜角(rad)。

    即旋转后棋盘法线 R·[0,0,1] 与光轴 [0,0,1] 的夹角 = arccos(R[2,2])。
    **不能**用 |rvec| 代替——[0,0,0.3] 是绕光轴的纯平面内旋转,
    棋盘平面倾斜角为 0,但对标定来说它并不提供新的透视信息。
    """
    R, _ = cv2.Rodrigues(np.asarray(rvec, np.float64).reshape(3, 1))
    cos_tilt = float(np.clip(R[2, 2], -1.0, 1.0))
    return float(np.arccos(cos_tilt))


def calibrate(frames: Iterable[np.ndarray],
              pattern_size: tuple[int, int] = (9, 6),
              square_mm: float = 20.0,
              source: str = "",
              fix_k3: bool = True,
              refine_outliers: bool = True,
              strict_diversity: bool = True,
              max_rms: float = 1.0) -> CameraIntrinsics:
    """张正友标定。frames 为包含棋盘格的图像;不足 3 帧时抛 ValueError。

    - 分辨率不一致的帧会抛 ValueError(不同分辨率对应不同内参);
    - fix_k3(默认 True)把 k3 固定为 0:普通网络相机/固定工位场景下
      高阶径向项弱可观测,k3 与 k2 强相关,放开 k3 会污染 k2 甚至 k1
      (合成数据实测:放开时 k2 估计可差 10 倍以上,fix_k3 后 k1/k2
      均恢复良好)。畸变很大的镜头可传 fix_k3=False;
    - refine_outliers(默认 True)做最多两轮离群帧剔除:逐帧重投影误差
      超过 max(0.5px, 4×中位数) 的帧被剔除后重新标定,剔除帧索引在
      警告中列出,数量记入返回值的 n_rejected。角点误检/模糊/反光的
      坏帧留在数据里会毁掉整个标定,这是有明确准则的自动剔除,不是
      手动挑帧;若某次标定剔除帧异常多,应检查采集条件与检测质量。
    """
    objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
    objp[:, :2] = (np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2)
                   * square_mm)

    obj_points, img_points, orig_indices = [], [], []
    img_size = None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    for orig_idx, frame in enumerate(frames):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        size = gray.shape[::-1]
        if img_size is None:
            img_size = size
        elif size != img_size:
            raise ValueError(
                f"标定图像分辨率不一致:{img_size} 与 {size} 混用。"
                f"不同分辨率的图像对应不同的内参,不能放在一起标定,"
                f"请固定采集分辨率后重试。"
            )
        found, corners = cv2.findChessboardCorners(gray, pattern_size, None)
        if not found:
            continue
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        obj_points.append(objp)
        img_points.append(corners)
        orig_indices.append(orig_idx)

    if len(obj_points) < 3:
        raise ValueError(
            f"有效棋盘格图像不足(仅 {len(obj_points)} 帧),至少需要 3 帧"
        )

    flags = cv2.CALIB_FIX_K3 if fix_k3 else 0
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        obj_points, img_points, img_size, None, None, flags=flags
    )

    rejected: list[int] = []
    if refine_outliers:
        for _ in range(2):  # 最多两轮剔除
            per_frame = [
                _frame_reprojection_rms(objp, ip, rv, tv, K, dist)
                for ip, rv, tv in zip(img_points, rvecs, tvecs)
            ]
            threshold = max(0.5, 4.0 * float(np.median(per_frame)))
            bad = [i for i, e in enumerate(per_frame) if e > threshold]
            if not bad:
                break
            # 记录的是原始输入帧编号(多轮剔除时本地索引会变)
            rejected.extend(orig_indices[i] for i in bad)
            keep = [i for i in range(len(obj_points)) if i not in bad]
            obj_points = [obj_points[i] for i in keep]
            img_points = [img_points[i] for i in keep]
            orig_indices = [orig_indices[i] for i in keep]
            if len(obj_points) < 3:
                raise ValueError("离群帧剔除后有效帧不足 3 帧,检查采集质量")
            rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
                obj_points, img_points, img_size, None, None, flags=flags
            )

    if rejected:
        warnings.warn(
            f"标定剔除 {len(rejected)} 帧离群帧(原始帧编号 {rejected},"
            f"重投影误差超过 max(0.5px, 4×中位数))。建议检查这些帧的角点"
            f"检测质量;若剔除帧占比过高,检查采集条件。",
            stacklevel=2,
        )

    # 标定质量门槛:用标定得到的外参检查,不能只依赖采集阶段的警告。
    # 拟合残差小 ≠ 内参正确:退化帧集(全部正对/同一旋转)实测 rms 可
    # 小到 0.05px 而 fx 偏差超过 10%;反过来残差大也说明有问题。
    # strict_diversity=True(默认)时直接拒绝生成正式内参;
    # 确认数据可用时传 False 强制继续(会发出警告)。
    problems = _analyze_diversity(list(zip(rvecs, tvecs)))
    if float(rms) > max_rms:
        problems.append(f"重投影误差 {float(rms):.3f}px 超过上限 {max_rms:.1f}px")
    problems.extend(_intrinsics_sanity(K, dist, img_size))
    if problems:
        message = (
            "标定质量检查未通过(拟合残差小也不能保证内参正确):"
            + ";".join(problems)
            + "。请重新采集多角度、多方向的倾斜帧,"
        )
        if strict_diversity:
            raise ValueError(message + "或传 strict_diversity=False 强制继续(不推荐)。")
        warnings.warn(message + "已按 strict_diversity=False 强制继续。",
                      stacklevel=2)

    return CameraIntrinsics(
        camera_matrix=K, dist_coeffs=dist, image_size=img_size,
        rms=float(rms), source=source, n_rejected=len(rejected),
        rejected_indices=tuple(rejected),
    )


def _intrinsics_sanity(K: np.ndarray, dist: np.ndarray,
                       img_size: tuple[int, int]) -> list[str]:
    """内参合理性检查(宽松的"数量级"门槛,不是精度检查)。

    只能拦下明显异常的结果(负焦距、主点跑到画面外、畸变系数大得
    离谱),拦不住"数值看着正常但退化"的内参——那由姿态多样性门槛
    和重投影误差门槛负责。
    """
    w, h = img_size
    f_ref = float(max(w, h))
    problems = []
    fx, fy = float(K[0, 0]), float(K[1, 1])
    if not (0.4 * f_ref <= fx <= 4.0 * f_ref) \
            or not (0.4 * f_ref <= fy <= 4.0 * f_ref):
        problems.append(f"焦距异常 fx={fx:.0f} fy={fy:.0f}(图像长边 {f_ref:.0f})")
    cx, cy = float(K[0, 2]), float(K[1, 2])
    if not (0.2 * w <= cx <= 0.8 * w) or not (0.2 * h <= cy <= 0.8 * h):
        problems.append(f"主点异常 cx={cx:.1f} cy={cy:.1f}(画面 {w}x{h})")
    k1, k2 = float(dist[0, 0]), float(dist[0, 1])
    if abs(k1) > 1.0 or abs(k2) > 1.0:
        problems.append(f"畸变系数异常 k1={k1:.2f} k2={k2:.2f}")
    return problems


def _frame_reprojection_rms(objp: np.ndarray, img_points: np.ndarray,
                            rvec, tvec, K: np.ndarray,
                            dist: np.ndarray) -> float:
    """单帧重投影误差(px)。"""
    proj, _ = cv2.projectPoints(objp, rvec, tvec, K, dist)
    proj = proj.reshape(-1, 2)
    ip = img_points.reshape(-1, 2)
    err = np.hypot(proj[:, 0] - ip[:, 0], proj[:, 1] - ip[:, 1])
    return float(np.mean(err))


def save_intrinsics(path: str | Path, intrinsics: CameraIntrinsics) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "camera_matrix": intrinsics.camera_matrix.tolist(),
        "dist_coeffs": intrinsics.dist_coeffs.tolist(),
        "image_size": list(intrinsics.image_size),
        "rms": intrinsics.rms,
        "source": intrinsics.source,
        "n_rejected": intrinsics.n_rejected,
        "rejected_indices": list(intrinsics.rejected_indices),
    }
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)


def load_intrinsics(path: str | Path) -> CameraIntrinsics | None:
    path = Path(path)
    if not path.is_file():
        return None
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return CameraIntrinsics(
        camera_matrix=np.asarray(data["camera_matrix"], dtype=np.float64),
        dist_coeffs=np.asarray(data["dist_coeffs"], dtype=np.float64),
        image_size=tuple(data["image_size"]),
        rms=float(data.get("rms", float("nan"))),
        source=str(data.get("source", "")),
        n_rejected=int(data.get("n_rejected", 0)),
        rejected_indices=tuple(data.get("rejected_indices", ())),
    )


class Undistorter:
    """基于内参的去畸变器。

    图像尺寸与标定尺寸不一致时,内参矩阵按比例缩放后重建映射表,
    并发出警告。缩放是近似处理:cx/cy 的缩放严格成立,焦距缩放近似成立;
    **建议固定标定分辨率与实际使用分辨率一致**,再考虑不同分辨率下
    重新标定。
    """

    def __init__(self, intrinsics: CameraIntrinsics):
        self.intrinsics = intrinsics
        self._maps = None
        self._maps_size = None
        self._warned = False

    def apply(self, image: np.ndarray) -> np.ndarray:
        size = (image.shape[1], image.shape[0])
        if self._maps is None or self._maps_size != size:
            K = self._scaled_matrix(size)
            d = self.intrinsics.dist_coeffs
            map1, map2 = cv2.initUndistortRectifyMap(
                K, d, None, K, size, cv2.CV_32FC1
            )
            self._maps, self._maps_size = (map1, map2), size
        return cv2.remap(image, *self._maps, cv2.INTER_LINEAR)

    def _scaled_matrix(self, size: tuple[int, int]) -> np.ndarray:
        """按当前图像分辨率缩放内参矩阵。"""
        K = self.intrinsics.camera_matrix.copy()
        cw, ch = self.intrinsics.image_size
        w, h = size
        if (w, h) != (cw, ch):
            if not self._warned:
                warnings.warn(
                    f"图像尺寸 {(w, h)} 与标定尺寸 {(cw, ch)} 不一致,"
                    f"内参按比例缩放(近似处理)。建议固定标定分辨率与"
                    f"实际使用分辨率一致。",
                    stacklevel=2,
                )
                self._warned = True
            K[0, 0] *= w / cw
            K[1, 1] *= h / ch
            K[0, 2] *= w / cw
            K[1, 2] *= h / ch
        return K
