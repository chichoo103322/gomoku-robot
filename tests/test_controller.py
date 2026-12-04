"""主控与状态机单元测试。"""

from __future__ import annotations

import pytest

from common.models import BLACK, EMPTY, Move
from controller.exception_handler import (
    IllegalMoveError,
    InconsistentBoardError,
    RobotError,
)
from controller.game_controller import GameConfig, GameController
from controller.state_machine import State, StateMachine
from game_ai.rules import apply_move
from game_ai.search import Engine
from simulation.mock_robot import MockRobot
from simulation.mock_vision import MockVision


def make_controller(human_color=BLACK, **robot_kwargs):
    vision = MockVision()
    robot = MockRobot(vision, color=-human_color, **robot_kwargs)
    engine = Engine(time_limit=0.2, max_depth=3)
    cfg = GameConfig(human_color=human_color)
    return GameController(vision, robot, engine, cfg), vision, robot


# ---- 状态机 ----

def test_state_machine_valid_transition():
    sm = StateMachine(State.INIT)
    sm.transition(State.WAIT_HUMAN)
    assert sm.state is State.WAIT_HUMAN


def test_state_machine_invalid_transition():
    sm = StateMachine(State.INIT)
    with pytest.raises(ValueError):
        sm.transition(State.FINISHED)


# ---- 真人落子 ----

def test_apply_human_move_success():
    ctrl, vision, robot = make_controller()
    ctrl.initialize()
    move = Move(7, 7)
    vision.simulate_human_move(move, ctrl.human_color)  # 真人物理落子
    ctrl.apply_human_move(move)
    assert ctrl.board[7][7] == BLACK
    assert ctrl.last_move == move


def test_apply_human_move_rejects_occupied():
    ctrl, vision, robot = make_controller()
    ctrl.initialize()
    ctrl.board = apply_move(ctrl.board, Move(7, 7), ctrl.robot_color)
    vision.board = [row[:] for row in ctrl.board]
    with pytest.raises(IllegalMoveError):
        ctrl.apply_human_move(Move(7, 7))


def test_apply_human_move_inconsistent_observation():
    ctrl, vision, robot = make_controller()
    ctrl.initialize()
    # 真人声称下 (7,7)，但物理棋盘上变化在 (7,8)
    vision.simulate_human_move(Move(7, 8), ctrl.human_color)
    with pytest.raises(InconsistentBoardError):
        ctrl.apply_human_move(Move(7, 7))


def test_apply_human_move_multiple_changes_rejected():
    ctrl, vision, robot = make_controller()
    ctrl.initialize()
    vision.simulate_human_move(Move(7, 7), ctrl.human_color)
    vision.simulate_human_move(Move(7, 8), ctrl.human_color)
    with pytest.raises(InconsistentBoardError):
        ctrl.apply_human_move(Move(7, 7))


# ---- 机器人落子 ----

def test_robot_turn_success():
    ctrl, vision, robot = make_controller()
    ctrl.initialize()
    ctrl.turn = ctrl.robot_color
    move = ctrl.robot_turn()
    assert move is not None
    assert ctrl.board[move.row][move.col] == ctrl.robot_color
    assert vision.board[move.row][move.col] == ctrl.robot_color


def test_robot_failure_raises():
    ctrl, vision, robot = make_controller()
    robot.mode = "FAILED"
    ctrl.initialize()
    ctrl.turn = ctrl.robot_color
    with pytest.raises(RobotError):
        ctrl.robot_turn()
