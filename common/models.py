"""项目模块之间传递的数据。"""

from dataclasses import dataclass
from enum import Enum

BOARD_SIZE = 15
EMPTY = 0
BLACK = 1
WHITE = -1

Board = list[list[int]]
Vector3 = tuple[float, float, float]
Quaternion = tuple[float, float, float, float]


@dataclass(frozen=True)
class Move:
    row: int
    col: int


@dataclass
class BoardGeometry:
    """225 个交点的像素坐标。标定编号对应 A、C 约定的像素坐标系。"""

    grid_pixels: list[list[tuple[float, float]]]
    calibration_id: str


@dataclass
class Observation:
    board: Board | None
    geometry: BoardGeometry | None
    stable: bool
    frame_id: int
    reason: str = ""


@dataclass(frozen=True)
class RobotPose:
    """机械臂基座下的吸盘目标位姿，位置单位 mm。"""

    x_mm: float
    y_mm: float
    z_mm: float
    quaternion_xyzw: Quaternion


@dataclass
class ExecutionResult:
    ok: bool
    code: str
    message: str = ""


class RobotStatus(str, Enum):
    READY = "READY"
    NOT_READY = "NOT_READY"
    UNKNOWN = "UNKNOWN"
