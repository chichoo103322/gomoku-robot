"""对弈主控：串联视觉、博弈、机器人，维护逻辑棋局与状态机。

职责（B）：
- 维护逻辑棋局 board 与当前回合 turn；
- 开局先等待稳定空盘观测，再进入对弈流程；
- 真人落子：在期限内反复取帧，确认只有一颗符合回合/落点的棋子新增；
- 机器人落子：choose_move 决策 -> place 执行 -> 在期限内反复取帧复检预期棋局；
- 胜负/和棋判定；异常进入暂停，恢复时核对待确认的真人/机器人落子。

依赖 common.interfaces 中的 Vision / GameEngine / Robot 协议（鸭子类型）。
"""

from __future__ import annotations

import time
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
    observation_timeout: float = 5.0   # 获取稳定观测的期限（秒）
    retry_interval: float = 0.1        # 观测重试间隔（秒）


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
        controller = data.get("controller") or {}
        game = data.get("game") or {}
        cfg.engine_time_limit = float(engine.get("time_limit", cfg.engine_time_limit))
        cfg.engine_max_depth = int(engine.get("max_depth", cfg.engine_max_depth))
        cfg.observation_timeout = float(controller.get("observation_timeout", cfg.observation_timeout))
        cfg.retry_interval = float(controller.get("retry_interval", cfg.retry_interval))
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
        # 已请求但结果未确认的落点及其执子方（用于恢复核对）
        self.pending_move = None
        self.pending_player = None

    # ---- 观测辅助 ----
    def _deadline(self):
        return time.monotonic() + self.config.observation_timeout

    def _timed_out(self, deadline) -> bool:
        return time.monotonic() >= deadline

    def _sleep_retry(self):
        time.sleep(self.config.retry_interval)

    def _observe_stable(self, purpose, deadline):
        """在期限内反复取帧，直到获得稳定且非空的观测；超时抛 VisionError。"""
        while True:
            obs = self.vision.observe()
            if obs.board is not None and obs.stable:
                return obs
            if self._timed_out(deadline):
                raise VisionError(f"{purpose}：期限内未获得稳定观测（{obs.reason or '观测不稳定'}）")
            self._sleep_retry()

    def _ensure_robot_ready(self):
        """每次下发取放请求前确认电控就绪；未就绪则抛 RobotNotReadyError。"""
        status = _status_value(self.robot.get_status())
        if status != "READY":
            raise RobotNotReadyError(f"电控未就绪（{status}），不下发取放请求")
        return status

    def _accept_move(self, obs, move, label):
        """把已确认的落子写入逻辑棋局、历史与最近一手，并清除待确认状态。"""
        self.board = [row[:] for row in obs.board]
        self.last_move = move
        self.history.append(move)
        self.pending_move = None
        self.pending_player = None
        self._ui(f"{label} {move.row},{move.col}")

    # ---- 生命周期 ----
    def initialize(self):
        self._ensure_robot_ready()

        obs = self._observe_stable("开局", self._deadline())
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
        self.pending_move = move
        self.pending_player = self.human_color
        deadline = self._deadline()
        while True:
            obs = self.vision.observe()
            if obs.board is None or not obs.stable:
                if self._timed_out(deadline):
                    raise VisionError(f"真人落子复检：期限内未获得稳定观测（{obs.reason or '观测不稳定'}）")
                self._sleep_retry()
                continue
            diff = _board_diff(self.board, obs.board)
            if len(diff) == 1:
                r, c, oldv, newv = diff[0]
                if (r, c) == (move.row, move.col) and oldv == EMPTY and newv == self.human_color:
                    self._accept_move(obs, move, "真人落子")
                    return
                raise InconsistentBoardError(f"真人落子观测变化与输入不符: {diff}")
            if len(diff) == 0:
                # 仍是落子前棋局：继续等待
                if self._timed_out(deadline):
                    raise VisionError("真人落子复检：期限内未观测到落子")
                self._sleep_retry()
                continue
            raise InconsistentBoardError(f"真人落子观测到多处变化: {diff}")

    # ---- 机器人回合 ----
    def robot_turn(self) -> Move:
        self.sm.set(State.THINK)
        move = self.engine.choose_move(self.board, self.robot_color)
        if move is None:
            raise IllegalMoveError("引擎无可用落子")
        if not is_empty(self.board, move.row, move.col):
            raise IllegalMoveError(f"引擎返回非法落子: {move}")

        self.sm.set(State.EXECUTE)
        self._ensure_robot_ready()  # 下发前确认电控就绪
        self.pending_move = move
        self.pending_player = self.robot_color
        result = self.robot.place(move)
        from_execution_result(result)  # 失败抛 RobotError 子类（pending 保留）

        self.sm.set(State.VERIFY_ROBOT)
        expected = apply_move(self.board, move, self.robot_color)
        deadline = self._deadline()
        while True:
            obs = self.vision.observe()
            if obs.board is None or not obs.stable:
                if self._timed_out(deadline):
                    raise VisionError(f"机器人落子复检：期限内未获得稳定观测（{obs.reason or '观测不稳定'}）")
                self._sleep_retry()
                continue
            if obs.board == expected:
                self._accept_move(obs, move, "机器人落子")
                return move
            if obs.board == self.board:
                # 仍是落子前棋局：继续等待
                if self._timed_out(deadline):
                    raise VisionError("机器人落子复检：期限内未观测到落子")
                self._sleep_retry()
                continue
            raise InconsistentBoardError(f"机器人落子复检不一致: {_board_diff(self.board, obs.board)}")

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
        obs = self._observe_stable("恢复", self._deadline())
        if self.pending_move is not None:
            self._reconcile_pending(obs)
        else:
            self.board = [row[:] for row in obs.board]
            self._ui("已恢复，重新同步棋局")

    def _reconcile_pending(self, obs):
        """核对上一手（真人或机器人）是否实际完成。

        - 若稳定观测确认只有 pending 那颗棋子新增 -> 记入历史并换手；
        - 真人回合未变化 -> 保持真人回合，重新等待落子；
        - 其余情况（落点/颜色不符、多格变化、机器人结果未知）-> 保持暂停。
        """
        diff = _board_diff(self.board, obs.board)
        mv = self.pending_move
        player = self.pending_player
        if len(diff) == 1:
            r, c, oldv, newv = diff[0]
            if (r, c) == (mv.row, mv.col) and oldv == EMPTY and newv == player:
                self._accept_move(obs, mv, "恢复：确认落子")
                self.turn = -self.turn
                return
            raise InconsistentBoardError(f"恢复：落点或颜色与待确认不符（{diff}），保持暂停")
        if len(diff) == 0:
            if player == self.human_color:
                # 真人尚未落子：保持真人回合，重新等待
                self.pending_move = None
                self.pending_player = None
                self._ui("恢复：未观测到真人落子，请重新落子")
                return
            status = _status_value(self.robot.get_status())
            raise InconsistentBoardError(
                f"恢复：上一手机器人落子({mv.row},{mv.col})未确认（机器人状态 {status}），保持暂停"
            )
        raise InconsistentBoardError(f"恢复：观测到多处变化（{diff}），保持暂停")

    def _ui(self, msg: str):
        if self.ui is not None and hasattr(self.ui, "message"):
            self.ui.message(msg)
        else:
            print(msg)
