"""B 的整合测试用模拟机器人：成功落子到共享“物理棋盘”，可配置失败/超时。

注意：这是 B 为无硬件联调维护的替身，会把落子同步到 MockVision 的物理棋盘
以驱动视觉复检闭环；区别于 C 的 robot/mock_robot.py（标定测试用，不维护棋盘）。
行为对齐 C 的 mock_robot：超时后进入 UNKNOWN，拒绝后续取放请求。
"""

from __future__ import annotations

from common.models import ExecutionResult, RobotStatus
from game_ai.rules import apply_move, is_empty


class MockRobot:
    def __init__(self, vision, color: int = -1, mode: str = "OK"):
        self.vision = vision      # 共享物理棋盘（模拟“相机看到机械臂落子”）
        self.color = color        # 机器人执子颜色
        self.mode = mode          # "OK" / "FAILED" / "TIMEOUT" / "NOT_READY"
        self._status = RobotStatus.READY

    def get_status(self) -> RobotStatus:
        if self.mode == "NOT_READY":
            return RobotStatus.NOT_READY
        return self._status

    def place(self, move) -> ExecutionResult:
        if self._status is RobotStatus.UNKNOWN:
            return ExecutionResult(False, "NOT_READY", "上次执行结果未知，需确认状态后恢复")
        if self.mode == "NOT_READY":
            return ExecutionResult(False, "NOT_READY", "模拟机器人未就绪")
        if self.mode == "TIMEOUT":
            self._status = RobotStatus.UNKNOWN
            return ExecutionResult(False, "TIMEOUT", "模拟执行超时")
        if self.mode == "FAILED":
            return ExecutionResult(False, "FAILED", "模拟执行失败")
        if not is_empty(self.vision.board, move.row, move.col):
            return ExecutionResult(False, "FAILED", "目标位置已有棋子")
        self.vision.board = apply_move(self.vision.board, move, self.color)
        return ExecutionResult(True, "OK")
