"""供三个模块对接的接口契约。"""

from typing import Protocol

from common.models import Board, ExecutionResult, Move, Observation, RobotPose, RobotStatus


class Vision(Protocol):
    def observe(self) -> Observation:
        """读取一次棋局观测和可靠性状态。"""
        ...


class GameEngine(Protocol):
    def choose_move(self, board: Board, player: int) -> Move | None:
        """选择下一手，终局或无合法落点时返回 None。"""
        ...


class Calibration(Protocol):
    def grid_to_pose(self, move: Move) -> RobotPose:
        """将零起始行列转换为基座下的目标位姿。"""
        ...


class Robot(Protocol):
    def get_status(self) -> RobotStatus:
        ...

    def place(self, move: Move) -> ExecutionResult:
        """发出一次完整取放请求并返回执行结果。"""
        ...
