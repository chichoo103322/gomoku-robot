"""主控与状态机单元测试。"""

from __future__ import annotations

import pytest

from common.models import BLACK, EMPTY, Move, WHITE
from controller.exception_handler import (
    IllegalMoveError,
    InconsistentBoardError,
    RobotError,
    RobotNotReadyError,
    RobotTimeoutError,
    VisionError,
)
from controller.game_controller import GameConfig, GameController
from controller.state_machine import State, StateMachine
from game_ai.rules import apply_move, empty_board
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


# ---- 开局校验 ----

def test_initialize_rejects_nonempty_board():
    vision = MockVision()
    vision.board = apply_move(empty_board(), Move(7, 7), BLACK)  # 实物棋盘预放一颗
    robot = MockRobot(vision, color=WHITE)
    engine = Engine(time_limit=0.1, max_depth=2)
    cfg = GameConfig(human_color=WHITE)  # 机器人先手
    ctrl = GameController(vision, robot, engine, cfg)
    with pytest.raises(InconsistentBoardError):
        ctrl.initialize()


# ---- 恢复核对 ----

def test_resume_reconciles_timeout_that_actually_placed():
    vision = MockVision()
    robot = MockRobot(vision, color=WHITE, mode="TIMEOUT")
    engine = Engine(time_limit=0.1, max_depth=2)
    cfg = GameConfig(human_color=BLACK)
    ctrl = GameController(vision, robot, engine, cfg)
    ctrl.initialize()
    ctrl.turn = ctrl.robot_color
    with pytest.raises(RobotTimeoutError):
        ctrl.robot_turn()
    assert ctrl.pending_move is not None
    pending = ctrl.pending_move
    # 模拟机械臂其实已把棋子放下（尽管接口报超时）
    vision.board = apply_move(vision.board, pending, robot.color)
    ctrl._resume()
    assert ctrl.pending_move is None
    assert ctrl.board[pending.row][pending.col] == robot.color
    assert ctrl.turn == ctrl.human_color  # 已换手给真人，不再连下两手


def test_resume_stays_paused_when_timeout_unresolved():
    vision = MockVision()
    robot = MockRobot(vision, color=WHITE, mode="TIMEOUT")
    engine = Engine(time_limit=0.1, max_depth=2)
    cfg = GameConfig(human_color=BLACK)
    ctrl = GameController(vision, robot, engine, cfg)
    ctrl.initialize()
    ctrl.turn = ctrl.robot_color
    with pytest.raises(RobotTimeoutError):
        ctrl.robot_turn()
    pending = ctrl.pending_move
    # 物理棋盘没变化、状态仍是 UNKNOWN：保持暂停，不重发取放
    with pytest.raises(InconsistentBoardError):
        ctrl._resume()
    assert ctrl.pending_move is not None  # 仍未确认
    assert ctrl.turn == ctrl.robot_color   # 未换手
    assert ctrl.board[pending.row][pending.col] == EMPTY


# ---- 等待稳定观测 ----

def test_initialize_waits_for_stable_observation():
    vision = MockVision()
    vision.arm_unstable(2)  # 前两帧不稳定，第三帧才稳定
    robot = MockRobot(vision, color=WHITE)
    engine = Engine(time_limit=0.1, max_depth=2)
    cfg = GameConfig(human_color=BLACK)
    ctrl = GameController(vision, robot, engine, cfg)
    ctrl.initialize()  # 不应抛异常
    assert vision.frame_id >= 3


def test_initialize_reports_timeout_when_occluded():
    vision = MockVision(stable=False)  # 持续遮挡
    robot = MockRobot(vision, color=WHITE)
    engine = Engine(time_limit=0.1, max_depth=2)
    cfg = GameConfig(human_color=BLACK, observation_timeout=0.05, retry_interval=0.01)
    ctrl = GameController(vision, robot, engine, cfg)
    with pytest.raises(VisionError):
        ctrl.initialize()


def test_robot_verify_retries_unstable_and_places_once():
    vision = MockVision()
    robot = MockRobot(vision, color=WHITE)
    place_calls = []
    orig_place = robot.place

    def counting_place(move):
        place_calls.append(move)
        result = orig_place(move)
        vision.arm_unstable(1)  # 落子后第一帧不稳定
        return result

    robot.place = counting_place
    engine = Engine(time_limit=0.1, max_depth=2)
    cfg = GameConfig(human_color=BLACK)
    ctrl = GameController(vision, robot, engine, cfg)
    ctrl.initialize()
    ctrl.turn = ctrl.robot_color
    move = ctrl.robot_turn()  # 复检重试了不稳定帧后成功
    assert move is not None
    assert len(place_calls) == 1
    assert ctrl.board[move.row][move.col] == ctrl.robot_color


# ---- 恢复核对待确认真人落子 ----

def test_resume_reconciles_human_move():
    vision = MockVision()
    robot = MockRobot(vision, color=WHITE)
    engine = Engine(time_limit=0.1, max_depth=2)
    cfg = GameConfig(human_color=BLACK)
    ctrl = GameController(vision, robot, engine, cfg)
    ctrl.initialize()
    move = Move(2, 5)
    vision.simulate_human_move(move, BLACK)  # 真人已实际落子
    ctrl.pending_move = move
    ctrl.pending_player = ctrl.human_color
    ctrl._resume()
    assert ctrl.history == [move]
    assert ctrl.last_move == move
    assert ctrl.board[2][5] == BLACK
    assert ctrl.turn == ctrl.robot_color
    assert ctrl.pending_move is None


def test_resume_human_move_unchanged_stays_human_turn():
    vision = MockVision()
    robot = MockRobot(vision, color=WHITE)
    engine = Engine(time_limit=0.1, max_depth=2)
    cfg = GameConfig(human_color=BLACK)
    ctrl = GameController(vision, robot, engine, cfg)
    ctrl.initialize()
    move = Move(2, 5)
    ctrl.pending_move = move
    ctrl.pending_player = ctrl.human_color
    # 物理棋盘没变化（真人尚未落子）
    ctrl._resume()  # 不抛异常
    assert ctrl.history == []
    assert ctrl.turn == ctrl.human_color  # 保持真人回合
    assert ctrl.pending_move is None


def test_resume_human_move_wrong_position_stays_paused():
    vision = MockVision()
    robot = MockRobot(vision, color=WHITE)
    engine = Engine(time_limit=0.1, max_depth=2)
    cfg = GameConfig(human_color=BLACK)
    ctrl = GameController(vision, robot, engine, cfg)
    ctrl.initialize()
    # 真人声称 (2,5)，但物理棋盘变化在 (2,6)
    vision.simulate_human_move(Move(2, 6), BLACK)
    ctrl.pending_move = Move(2, 5)
    ctrl.pending_player = ctrl.human_color
    with pytest.raises(InconsistentBoardError):
        ctrl._resume()
    # 逻辑棋局/历史/回合保持最后确认状态
    assert ctrl.history == []
    assert ctrl.turn == ctrl.human_color
    assert ctrl.board[2][5] == EMPTY


def test_resume_human_move_multiple_changes_stays_paused():
    vision = MockVision()
    robot = MockRobot(vision, color=WHITE)
    engine = Engine(time_limit=0.1, max_depth=2)
    cfg = GameConfig(human_color=BLACK)
    ctrl = GameController(vision, robot, engine, cfg)
    ctrl.initialize()
    vision.simulate_human_move(Move(2, 5), BLACK)
    vision.simulate_human_move(Move(2, 6), BLACK)
    ctrl.pending_move = Move(2, 5)
    ctrl.pending_player = ctrl.human_color
    with pytest.raises(InconsistentBoardError):
        ctrl._resume()
    assert ctrl.history == []
    assert ctrl.turn == ctrl.human_color


def test_robot_does_not_place_when_status_unknown():
    # 组长复现：上一手超时后，相机已看到棋子但电控仍 UNKNOWN，
    # 主控下一轮必须在 place 前确认电控就绪，不能再次下发。
    vision = MockVision()
    robot = MockRobot(vision, color=WHITE, mode="TIMEOUT")
    engine = Engine(time_limit=0.1, max_depth=2)
    cfg = GameConfig(human_color=BLACK)
    ctrl = GameController(vision, robot, engine, cfg)
    ctrl.initialize()
    ctrl.turn = ctrl.robot_color

    # 第一次 place 超时，电控进入 UNKNOWN
    with pytest.raises(RobotTimeoutError):
        ctrl.robot_turn()
    pending = ctrl.pending_move
    # 相机确认棋子已落下：恢复确认该手并换手给真人
    vision.board = apply_move(vision.board, pending, robot.color)
    ctrl._resume()
    assert ctrl.turn == ctrl.human_color

    # 真人落子后再轮到机器人
    vision.simulate_human_move(Move(7, 8), BLACK)
    ctrl.apply_human_move(Move(7, 8))
    ctrl.turn = ctrl.robot_color  # 模拟 run() 的换手

    # 电控仍 UNKNOWN：应在 place 前拒绝，且不调用 place
    place_called = []
    orig_place = robot.place
    robot.place = lambda m: place_called.append(m) or orig_place(m)
    with pytest.raises(RobotNotReadyError):
        ctrl.robot_turn()
    assert place_called == []
