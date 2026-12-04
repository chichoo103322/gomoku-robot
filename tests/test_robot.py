import pytest

from calibration.board_to_base import BoardCalibration
from common.models import Move, RobotStatus
from robot.mock_robot import MockOutcome, MockRobot


@pytest.fixture
def calibration() -> BoardCalibration:
    return BoardCalibration((300, 100, 50), (580, 100, 50), (300, 394, 50), (0, 0, 0, 1))


def test_success_updates_requested_pose(calibration: BoardCalibration) -> None:
    robot = MockRobot(calibration)

    result = robot.place(Move(7, 7))

    assert result.ok and result.code == "OK"
    assert robot.last_pose == calibration.grid_to_pose(Move(7, 7))
    assert robot.get_status() is RobotStatus.READY


def test_reports_failed_placement(calibration: BoardCalibration) -> None:
    robot = MockRobot(calibration, MockOutcome.FAILED)

    result = robot.place(Move(5, 2))

    assert not result.ok and result.code == "FAILED"


def test_timeout_blocks_new_requests(calibration: BoardCalibration) -> None:
    robot = MockRobot(calibration, MockOutcome.TIMEOUT)

    result = robot.place(Move(7, 7))
    original_pose = robot.last_pose

    assert not result.ok and result.code == "TIMEOUT"
    assert robot.get_status() is RobotStatus.UNKNOWN
    assert robot.place(Move(0, 0)).code == "NOT_READY"
    assert robot.last_pose == original_pose


def test_invalid_move_is_rejected(calibration: BoardCalibration) -> None:
    robot = MockRobot(calibration)

    assert robot.place(Move(20, 1)).code == "INVALID_MOVE"
    assert robot.last_pose is None
