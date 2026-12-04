"""五子棋机器人 · 对弈主程序（B 负责）。

用法：
    python main.py                     # 真人(黑) vs 机器人(白)，Mock 硬件演示
    python main.py --human white       # 机器人(黑)先手
    python main.py --config config/game.yaml
    python main.py --selfplay          # 机器人自对弈（无人参与）
    python main.py --no-mock           # 使用真实 vision/robot 模块（A/C 实现后）

默认使用 simulation 中的 Mock 替身；真实模块按 common/interfaces.py 的
Vision / Robot 协议接入后，再提供 --no-mock 入口。
"""

from __future__ import annotations

import argparse
import sys

from common.models import BLACK, WHITE
from controller.game_controller import GameController, load_config
from game_ai.search import Engine
from ui.console import ConsoleUI


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="五子棋机器人对弈主程序")
    p.add_argument("--config", default="config/game.yaml", help="配置文件路径")
    p.add_argument("--human", default=None, help="真人执子颜色：black/white（默认 black）")
    p.add_argument("--no-mock", action="store_true", help="使用真实 vision/robot 模块")
    p.add_argument("--selfplay", action="store_true", help="机器人自对弈演示")
    p.add_argument("--time-limit", type=float, default=None, help="覆盖单步决策时间上限（秒）")
    return p.parse_args(argv)


def build_backends(args, human_color):
    if not args.no_mock:
        from simulation.mock_robot import MockRobot
        from simulation.mock_vision import MockVision
        vision = MockVision()
        robot = MockRobot(vision, color=-human_color)
        return vision, robot

    # 真实硬件：A/C 实现 common.interfaces 的 Vision / Robot 后，在此提供各自入口。
    try:
        from vision import create_vision
        from robot import create_robot
    except ImportError as e:
        sys.exit(f"未找到真实 vision/robot 模块（{e}）。请先实现它们，或去掉 --no-mock 使用 Mock。")
    return create_vision(), create_robot()


def run_selfplay(vision, robot, engine, ui, config):
    def human_input(board, player):
        move = engine.choose_move(board, player)
        if move is None:
            raise RuntimeError("自对弈无可用落子")
        vision.simulate_human_move(move, player)
        return move

    ctrl = GameController(vision, robot, engine, config, ui=ui, human_input=human_input)
    ctrl.run(interactive=False)
    print("自对弈结果:", ctrl.result)
    ui.render(ctrl.board, ctrl.last_move)


def main(argv=None):
    args = parse_args(argv)
    config = load_config(args.config)
    if args.human:
        config.human_color = WHITE if args.human.lower() in ("white", "w", "-1") else BLACK
    if args.time_limit is not None:
        config.engine_time_limit = args.time_limit

    vision, robot = build_backends(args, config.human_color)
    engine = Engine(time_limit=config.engine_time_limit, max_depth=config.engine_max_depth)
    ui = ConsoleUI()

    if args.selfplay:
        run_selfplay(vision, robot, engine, ui, config)
        return

    human_input = None
    if not args.no_mock:
        def human_input(board, player):
            move = ui.get_move(board, player)
            vision.simulate_human_move(move, player)
            return move

    ctrl = GameController(vision, robot, engine, config, ui=ui, human_input=human_input)
    try:
        ctrl.run(interactive=True)
    except Exception as e:
        print("对弈异常终止:", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
