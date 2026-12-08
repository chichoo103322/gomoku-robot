"""异常定义与分类：识别、机器人、规则、一致性等错误。"""

from __future__ import annotations


class GomokuError(Exception):
    """所有对弈流程异常的基类。"""


class VisionError(GomokuError):
    """视觉识别不可靠、无有效观测。"""


class RobotError(GomokuError):
    """机器人执行失败、通信错误、超时。"""


class RobotTimeoutError(RobotError):
    pass


class RobotNotReadyError(RobotError):
    pass


class IllegalMoveError(GomokuError):
    """落子非法（越界、占用、规则不符）。"""


class InconsistentBoardError(GomokuError):
    """观测与逻辑棋局不一致。"""


class GameOverError(GomokuError):
    """棋局已结束仍请求落子。"""


def from_execution_result(result) -> None:
    """把 C 的 ExecutionResult 转换为异常（失败时抛出，成功时无操作）。"""
    if result.ok:
        return
    code = (result.code or "FAILED").upper()
    if code == "TIMEOUT":
        raise RobotTimeoutError(result.message or code)
    if code in ("NOT_READY", "DISCONNECTED"):
        raise RobotNotReadyError(result.message or code)
    raise RobotError(result.message or code)
