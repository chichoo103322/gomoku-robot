from pathlib import Path

import pytest

from calibration.board_to_base import BoardCalibration
from common.models import BOARD_SIZE, Move

CONFIG = Path(__file__).resolve().parents[1] / "config" / "robot.example.yaml"


def test_example_board_geometry() -> None:
    calibration = BoardCalibration.from_yaml(CONFIG)

    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            pose = calibration.grid_to_pose(Move(row, col))
            assert (pose.x_mm, pose.y_mm, pose.z_mm) == pytest.approx(
                (300 + col * 20, 100 + row * 21, 50)
            )
            assert pose.quaternion_xyzw == (0, 0, 0, 1)


def test_rotated_and_tilted_board() -> None:
    calibration = BoardCalibration((1, 2, 3), (1, 30, 3), (-41, 2, 17), (0, 0, 0, 1))

    pose = calibration.grid_to_pose(Move(7, 14))

    assert (pose.x_mm, pose.y_mm, pose.z_mm) == pytest.approx((-20, 30, 10))


@pytest.mark.parametrize("move", [Move(-1, 0), Move(0, 15), Move(1.5, 2), Move(True, 2)])
def test_invalid_grid_coordinate(move: Move) -> None:
    calibration = BoardCalibration.from_yaml(CONFIG)

    with pytest.raises(ValueError, match="棋盘行列"):
        calibration.grid_to_pose(move)


def test_collinear_calibration_points_are_rejected() -> None:
    with pytest.raises(ValueError, match="不共线"):
        BoardCalibration((0, 0, 0), (20, 0, 0), (40, 0, 0), (0, 0, 0, 1))
