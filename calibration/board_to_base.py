"""使用三个外侧交叉点在机械臂基座中建立棋盘平面。"""

from collections.abc import Sequence
from dataclasses import dataclass
from math import hypot, isclose
from numbers import Integral
from pathlib import Path

import numpy as np
import yaml

from common.models import BOARD_SIZE, Move, Quaternion, RobotPose, Vector3


def _coordinates(values: Sequence[float], size: int, name: str) -> np.ndarray:
    vector = np.asarray(values, dtype=float)
    if vector.shape != (size,) or not np.isfinite(vector).all():
        raise ValueError(f"{name} 需要包含 {size} 个有限数值")
    return vector


@dataclass(frozen=True)
class BoardCalibration:
    top_left_mm: Vector3
    top_right_mm: Vector3
    bottom_left_mm: Vector3
    quaternion_xyzw: Quaternion

    def __post_init__(self) -> None:
        left = _coordinates(self.top_left_mm, 3, "top_left_mm")
        right = _coordinates(self.top_right_mm, 3, "top_right_mm")
        bottom = _coordinates(self.bottom_left_mm, 3, "bottom_left_mm")
        orientation = _coordinates(self.quaternion_xyzw, 4, "quaternion_xyzw")

        if np.linalg.matrix_rank(np.stack((right - left, bottom - left))) != 2:
            raise ValueError("棋盘的三个标定点必须互不重合且不共线")
        if not isclose(hypot(*orientation), 1.0, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError("quaternion_xyzw 必须为单位四元数")

        # 保留不可变的基座坐标和姿态，避免加载配置后被意外修改。
        object.__setattr__(self, "top_left_mm", tuple(left.tolist()))
        object.__setattr__(self, "top_right_mm", tuple(right.tolist()))
        object.__setattr__(self, "bottom_left_mm", tuple(bottom.tolist()))
        object.__setattr__(self, "quaternion_xyzw", tuple(orientation.tolist()))

    @classmethod
    def from_yaml(cls, path: Path) -> "BoardCalibration":
        with path.open(encoding="utf-8") as file:
            config = yaml.safe_load(file)

        if not isinstance(config, dict):
            raise ValueError("标定配置必须是 YAML 映射")

        return cls(
            top_left_mm=config["top_left_mm"],
            top_right_mm=config["top_right_mm"],
            bottom_left_mm=config["bottom_left_mm"],
            quaternion_xyzw=config["quaternion_xyzw"],
        )

    def grid_to_pose(self, move: Move) -> RobotPose:
        for index in (move.row, move.col):
            if isinstance(index, bool) or not isinstance(index, Integral):
                raise ValueError("棋盘行列必须是整数")
            if not 0 <= index < BOARD_SIZE:
                raise ValueError(f"棋盘行列必须在 0–{BOARD_SIZE - 1} 之间")

        # 两个方向分别使用各自的基座向量，也适用于旋转、倾斜安装的棋盘。
        intervals = BOARD_SIZE - 1
        column_fraction = move.col / intervals
        row_fraction = move.row / intervals
        x_mm, y_mm, z_mm = (
            origin + column_fraction * (right - origin) + row_fraction * (bottom - origin)
            for origin, right, bottom in zip(
                self.top_left_mm, self.top_right_mm, self.bottom_left_mm
            )
        )
        return RobotPose(x_mm, y_mm, z_mm, self.quaternion_xyzw)
