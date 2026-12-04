"""无 SDK 的模拟机器人，供对弈主控测试执行结果。"""

from enum import Enum

from common.interfaces import Calibration
from common.models import ExecutionResult, Move, RobotPose, RobotStatus


class MockOutcome(str, Enum):
    SUCCESS = "success"
    FAILED = "failed"
    TIMEOUT = "timeout"


class MockRobot:
    def __init__(self, calibration: Calibration, outcome: MockOutcome = MockOutcome.SUCCESS):
        self.calibration = calibration
        self.outcome = MockOutcome(outcome)
        self.last_pose: RobotPose | None = None
        self._status = RobotStatus.READY

    def get_status(self) -> RobotStatus:
        return self._status

    def place(self, move: Move) -> ExecutionResult:
        if self._status is RobotStatus.UNKNOWN:
            return ExecutionResult(False, "NOT_READY", "上次执行结果未知，需确认状态后恢复")

        try:
            self.last_pose = self.calibration.grid_to_pose(move)
        except ValueError as error:
            return ExecutionResult(False, "INVALID_MOVE", str(error))

        if self.outcome is MockOutcome.TIMEOUT:
            self._status = RobotStatus.UNKNOWN
            return ExecutionResult(False, "TIMEOUT", "模拟超时，实际取放状态未知")
        if self.outcome is MockOutcome.FAILED:
            return ExecutionResult(False, "FAILED", "模拟取放失败")
        return ExecutionResult(True, "OK", "模拟取放完成")
