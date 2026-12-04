"""端到端整合测试：用 Mock 视觉/机器人跑完整对弈闭环。"""

from __future__ import annotations

import pytest

from common.models import BLACK, EMPTY, Move, WHITE
from controller.game_controller import GameConfig, GameController
from controller.state_machine import State
from game_ai.search import Engine
from simulation.mock_robot import MockRobot
from simulation.mock_vision import MockVision


def test_full_game_robot_beats_naive_human():
    vision = MockVision()
    robot = MockRobot(vision, color=WHITE)
    engine = Engine(time_limit=0.5, max_depth=4)
    cfg = GameConfig(human_color=BLACK)  # 真人黑先手，机器人执白

    def naive_human(board, player):
        # 弱策略：按行优先取第一个空位
        for r in range(15):
            for c in range(15):
                if board[r][c] == EMPTY:
                    move = Move(r, c)
                    vision.simulate_human_move(move, player)
                    return move
        return None

    ctrl = GameController(vision, robot, engine, cfg, human_input=naive_human)
    result = ctrl.run(interactive=False)

    assert ctrl.sm.state is State.FINISHED
    assert result == "ROBOT_WIN"
    assert vision.board == ctrl.board  # 逻辑棋局与物理棋盘一致

    occupied = set()
    for m in ctrl.history:
        assert (m.row, m.col) not in occupied  # 无重复落子
        occupied.add((m.row, m.col))


def test_run_propagates_error_when_not_interactive():
    vision = MockVision()
    robot = MockRobot(vision, color=WHITE)
    engine = Engine(time_limit=0.1, max_depth=2)
    cfg = GameConfig(human_color=BLACK)

    calls = {"n": 0}

    def bad_human(board, player):
        calls["n"] += 1
        if calls["n"] == 1:
            vision.simulate_human_move(Move(0, 0), player)
            return Move(0, 0)
        # 第二次仍返回已占用点（不更新物理棋盘）
        return Move(0, 0)

    ctrl = GameController(vision, robot, engine, cfg, human_input=bad_human)
    with pytest.raises(Exception):
        ctrl.run(interactive=False)
    assert ctrl.sm.state is State.ERROR


def test_full_game_with_human_white_robot_starts():
    vision = MockVision()
    robot = MockRobot(vision, color=BLACK)
    engine = Engine(time_limit=0.5, max_depth=4)
    cfg = GameConfig(human_color=WHITE)  # 机器人执黑先手

    def naive_human(board, player):
        for r in range(15):
            for c in range(15):
                if board[r][c] == EMPTY:
                    move = Move(r, c)
                    vision.simulate_human_move(move, player)
                    return move
        return None

    ctrl = GameController(vision, robot, engine, cfg, human_input=naive_human)
    result = ctrl.run(interactive=False)
    assert ctrl.sm.state is State.FINISHED
    assert result in ("HUMAN_WIN", "ROBOT_WIN", "DRAW")
    assert ctrl.history  # 至少走了若干步
