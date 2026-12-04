"""对弈主控：串联视觉、博弈、机器人，维护逻辑棋局与状态机。

职责（B）：
- 维护逻辑棋局 board 与当前回合 turn；
- 开局先确认实物棋盘稳定且为空，再进入对弈流程；
- 真人落子：合法性校验 + 视觉复检（只接受单个合法新增棋子）；
- 机器人落子：choose_move 决策 -> place 执行 -> 视觉复检；
- 胜负/和棋判定；异常进入暂停，恢复时核对上一手是否实际完成，再决定换手或继续暂停。

依赖 common.interfaces 中的 Vision / GameEngine / Robot 协议（鸭子类型）。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from common.models import BLACK, EMPTY, Move, WHITE
from game_ai.rules import apply_move, empty_board, is_empty, is_full, winner
from .exception_handler import (
    GomokuError,
    IllegalMoveError,
    InconsistentBoardError,
    RobotNotReadyError,
    VisionError,
    from_execution_result,
)
from .state_machine import State, StateMachine


@dataclass
class GameConfig:
    human_color: int = BLACK
    engine_time_limit: float = 2.0
    engine_max_depth: int = 6


def load_config(path=None) -> GameConfig:
    """读取 config/game.yaml（可选），返回 GameConfig。"""
    cfg = GameConfig()
    if path is None:
        return cfg
    p = Path(path)
    if p.exists():
        try:
            import yaml
        except ImportError as e:
            raise ImportError("读取配置需要 PyYAML，请先 pip install pyyaml") from e
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        engine = data.get("engine") or {}
        game = data.get("game") or {}
        cfg.engine_time_limit = float(engine.get("time_limit", cfg.engine_time_limit))
        cfg.engine_max_depth = int(engine.get("max_depth", cfg.engine_max_depth))
        hc = str(game.get("human_color", "black")).lower()
        cfg.human_color = WHITE if hc in ("white", "-1", "w") else BLACK
    return cfg


def _board_diff(old, new):
    """返回两棋盘差异点列表 [(row, col, old_val, new_val)]。"""
    diff = []
    for r in range(15):
        for c in range(15):
            if old[r][c] != new[r][c]:
                diff.append((r, c, old[r][c], new[r][c]))
    return diff


def _status_value(status) -> str:
    """兼容 get_status() 返回 RobotStatus 枚举或普通字符串两种情况。"""
    return str(getattr(status, "value", status)).upper()


class GameController:
    """对弈主控。vision/robot/engine 分别来自 A/C/B 的接口实现。"""

    def __init__(self, vision, robot, engine, config=None, ui=None, human_input=None):
        self.vision = vision
        self.robot = robot
        self.engine = engine
        self.config = config or GameConfig()
        self.ui = ui
        # 可选：人工输入来源 callable(board, player) -> Move。
        # 未提供时回退到 ui.get_move。
        self.human_input = human_input

        self.human_color = self.config.human_color
        self.robot_color = -self.human_color

        self.board = empty_board()
        self.turn = BLACK
        self.sm = StateMachine(State.INIT)
        self.result = None
        self.last_move = None
        self.history = []
        # 机器人已请求但结果未确认的落点（用于超时/执行失败后的恢复核对）
        self.pending_move = None

    # ---- 生命周期 ----
    def initialize(self):
        status = _status_value(self.robot.get_status())
        if status in ("NOT_READY", "ERROR", "FAULT", "DISCONNECTED", "UNKNOWN"):
            raise RobotNotReadyError(f"机器人未就绪: {status}")

        obs = self.vision.observe()
        if obs.board is None or not obs.stable:
            raise VisionError("开局无法获得稳定棋盘观测: " + obs.reason)
        if any(cell != EMPTY for row in obs.board for cell in row):
            raise InconsistentBoardError("开局实物棋盘非空，请清空棋盘后再开始")

        self.board = [row[:] for row in obs.board]
        self.turn = BLACK
        self.sm.set(State.WAIT_HUMAN if self.human_color == BLACK else State.THINK)
        self._ui("系统就绪。真人执" + ("黑" if self.human_color == BLACK else "白") + "棋。")

    def get_human_move(self) -> Move:
        if self.human_input is not None:
            return self.human_input(self.board, self.human_color)
        if self.ui is not None:
            return self.ui.get_move(self.board, self.human_color)
        raise RuntimeError("未提供人工输入来源")

    # ---- 真人回合 ----
    def apply_human_move(self, move: Move):
        if not is_empty(self.board, move.row, move.col):
            raise IllegalMoveError(f"落子非法（已占用或越界）: {move}")
        self.sm.set(State.VERIFY_HUMAN)
        obs = self.vision.observe()
        if obs.board is None:
            raise VisionError("无有效棋盘观测: " + obs.reason)
        if not obs.stable:
            raise VisionError("画面不稳定或存在遮挡: " + obs.reason)
        diff = _board_diff(self.board, obs.board)
        if len(diff) == 1:
            r, c, oldv, newv = diff[0]
            if (r, c) == (move.row, move.col) and oldv == EMPTY and newv == self.human_color:
                self.board = [row[:] for row in obs.board]
                self.last_move = move
                self.history.append(move)
                self._ui(f"真人落子 {move.row},{move.col}")
                return
        raise InconsistentBoardError(f"观测变化与输入不符: {diff}")

    # ---- 机器人回合 ----
    def robot_turn(self) -> Move:
        self.sm.set(State.THINK)
        move = self.engine.choose_move(self.board, self.robot_color)
        if move is None:
            raise IllegalMoveError("引擎无可用落子")
        if not is_empty(self.board, move.row, move.col):
            raise IllegalMoveError(f"引擎返回非法落子: {move}")

        self.sm.set(State.EXECUTE)
        self.pending_move = move
        result = self.robot.place(move)
        from_execution_result(result)  # 失败抛 RobotError 子类（此时 pending_move 保留）

        self.sm.set(State.VERIFY_ROBOT)
        obs = self.vision.observe()
        if obs.board is None or not obs.stable:
            raise VisionError("落子后无法复检: " + obs.reason)
        expected = apply_move(self.board, move, self.robot_color)
        if obs.board != expected:
            raise InconsistentBoardError(f"机器人落子复检不一致: {_board_diff(self.board, obs.board)}")

        self.board = expected
        self.last_move = move
        self.history.append(move)
        self.pending_move = None
        self._ui(f"机器人落子 {move.row},{move.col}")
        return move

    # ---- 胜负判定 ----
    def check_end(self):
        w = winner(self.board)
        if w == self.human_color:
            return "HUMAN_WIN"
        if w == self.robot_color:
            return "ROBOT_WIN"
        if is_full(self.board):
            return "DRAW"
        return None

    # ---- 主循环 ----
    def run(self, interactive: bool = True):
        self.initialize()
        while True:
            end = self.check_end()
            if end is not None:
                self._finish(end)
                return self.result

            try:
                if self.turn == self.human_color:
                    self.apply_human_move(self.get_human_move())
                else:
                    self.robot_turn()
            except GomokuError as exc:
                self._pause(exc)
                if not interactive or not self._ask_resume(exc):
                    self.sm.set(State.ERROR)
                    raise
                self._resume_loop(interactive)
                continue

            self.turn = -self.turn
            self.sm.set(State.WAIT_HUMAN if self.turn == self.human_color else State.THINK)

    # ---- 暂停与恢复 ----
    def _pause(self, exc):
        self.sm.set(State.PAUSED)
        self._ui("流程暂停: " + str(exc))

    def _finish(self, result):
        self.result = result
        self.sm.set(State.FINISHED)
        self._ui("对弈结束: " + result)

    def _ask_resume(self, exc) -> bool:
        if self.ui is not None and hasattr(self.ui, "ask_resume"):
            return self.ui.ask_resume(str(exc))
        return False

    def _resume_loop(self, interactive: bool):
        """反复尝试恢复，直到确认可继续；恢复失败则继续询问人工。"""
        while True:
            try:
                self._resume()
                return
            except GomokuError as exc:
                self._ui("恢复失败，仍需人工确认: " + str(exc))
                if not interactive or not self._ask_resume(exc):
                    self.sm.set(State.ERROR)
                    raise

    def _resume(self):
        obs = self.vision.observe()
        if obs.board is None or not obs.stable:
            raise VisionError("恢复时无法获得稳定观测")
        if self.pending_move is not None:
            self._reconcile_pending(obs)
        else:
            self.board = [row[:] for row in obs.board]
            self._ui("已恢复，重新同步棋局")

    def _reconcile_pending(self, obs):
        """核对上一手机器人落子是否实际完成。

        - 若稳定观测确认只有 pending 那颗棋子新增 -> 记入历史、换手；
        - 否则保持暂停，绝不重发取放请求。
        """
        diff = _board_diff(self.board, obs.board)
        mv = self.pending_move
        if len(diff) == 1:
            r, c, oldv, newv = diff[0]
            if (r, c) == (mv.row, mv.col) and oldv == EMPTY and newv == self.robot_color:
                self.board = [row[:] for row in obs.board]
                self.last_move = mv
                self.history.append(mv)
                self.pending_move = None
                self.turn = -self.turn
                self._ui(f"恢复：确认机器人上一手已落子 {mv.row},{mv.col}")
                return
        status = _status_value(self.robot.get_status())
        raise InconsistentBoardError(
            f"上一手({mv.row},{mv.col})是否完成无法确认（机器人状态 {status}，观测变化 {diff}），保持暂停"
        )

    def _ui(self, msg: str):
        if self.ui is not None and hasattr(self.ui, "message"):
            self.ui.message(msg)
        else:
            print(msg)
