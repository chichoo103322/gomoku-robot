"""对弈状态机：状态定义与合法转移。

对应 docs/team_plan.md 4.3 的流程：
INIT -> WAIT_HUMAN -> VERIFY_HUMAN -> THINK -> EXECUTE -> VERIFY_ROBOT
     -> CHECK_END -> (WAIT_HUMAN | FINISHED)；任何阶段异常 -> PAUSED/ERROR。
"""

from __future__ import annotations

from enum import Enum, auto


class State(Enum):
    INIT = auto()
    WAIT_HUMAN = auto()
    VERIFY_HUMAN = auto()
    THINK = auto()
    EXECUTE = auto()
    VERIFY_ROBOT = auto()
    CHECK_END = auto()
    FINISHED = auto()
    PAUSED = auto()
    ERROR = auto()


TRANSITIONS = {
    State.INIT: {State.WAIT_HUMAN, State.THINK},
    State.WAIT_HUMAN: {State.VERIFY_HUMAN},
    State.VERIFY_HUMAN: {State.CHECK_END},
    State.THINK: {State.EXECUTE},
    State.EXECUTE: {State.VERIFY_ROBOT},
    State.VERIFY_ROBOT: {State.CHECK_END},
    State.CHECK_END: {State.WAIT_HUMAN, State.THINK, State.FINISHED},
    State.FINISHED: set(),
    State.PAUSED: {State.WAIT_HUMAN, State.THINK, State.FINISHED, State.ERROR},
    State.ERROR: {State.FINISHED, State.INIT},
}


class StateMachine:
    """记录当前状态，并提供严格/宽松两种方式更新状态。

    transition()：校验合法转移（供测试与规范核对）。
    set()：直接记录（主控内部使用，状态仅作为可观测的进度标签）。
    """

    def __init__(self, initial: State = State.INIT):
        self.state = initial

    def transition(self, to: State):
        if to not in TRANSITIONS[self.state]:
            raise ValueError(f"非法状态转移: {self.state.name} -> {to.name}")
        self.state = to

    def set(self, to: State):
        self.state = to

    def __repr__(self):
        return f"<StateMachine {self.state.name}>"
