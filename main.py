"""项目入口。当前可运行一次无硬件的落子接口演示。"""

import argparse
from pathlib import Path

import yaml

from calibration.board_to_base import BoardCalibration
from common.models import Move
from robot.mock_robot import MockOutcome, MockRobot

DEFAULT_CONFIG = Path(__file__).resolve().parent / "config" / "robot.example.yaml"


def main() -> int:
    parser = argparse.ArgumentParser(description="模拟一次五子棋机器人取放")
    parser.add_argument("row", type=int, nargs="?", default=7, help="棋盘行，0–14")
    parser.add_argument("col", type=int, nargs="?", default=7, help="棋盘列，0–14")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="模拟标定配置")
    parser.add_argument(
        "--outcome",
        choices=[outcome.value for outcome in MockOutcome],
        default=MockOutcome.SUCCESS.value,
        help="模拟取放结果",
    )
    args = parser.parse_args()

    try:
        calibration = BoardCalibration.from_yaml(args.config)
    except (KeyError, OSError, TypeError, ValueError, yaml.YAMLError) as error:
        parser.error(f"读取标定配置失败。{error}")

    move = Move(args.row, args.col)
    robot = MockRobot(calibration, MockOutcome(args.outcome))
    result = robot.place(move)

    if robot.last_pose is not None:
        pose = robot.last_pose
        print(
            f"棋盘点 ({move.row}, {move.col}) → "
            f"基座坐标 ({pose.x_mm:.2f}, {pose.y_mm:.2f}, {pose.z_mm:.2f}) mm"
        )
    print(f"{result.code} | {result.message} | 状态 {robot.get_status().value}")
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
