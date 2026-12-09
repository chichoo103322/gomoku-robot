"""视觉模块独立运行入口(A 的交付物之一)。

用法:
    python -m vision <图片路径> [--config config/vision.yaml] [--save out.png]

输出识别出的 15x15 棋局矩阵(. 空 / X 黑 / O 白)与观测状态,
--save 时额外保存标注了交叉点与分类结果的图。
"""
from __future__ import annotations

import argparse
import sys

import cv2
import numpy as np

from common.models import BLACK, WHITE

from .config import load_vision_config
from .observation import VisionSystem


def format_board(board) -> str:
    symbol = {0: ".", BLACK: "X", WHITE: "O"}
    return "\n".join(" ".join(symbol[v] for v in row) for row in board)


def annotate(image: np.ndarray, geometry, board, out_path: str) -> None:
    vis = image.copy()
    grid = np.asarray(geometry.grid_pixels)
    for r in range(grid.shape[0]):
        for c in range(grid.shape[1]):
            u, v = grid[r, c]
            pt = (int(round(u)), int(round(v)))
            cv2.circle(vis, pt, 2, (0, 0, 255), -1)  # 交点红点
            if board[r][c] == BLACK:
                cv2.circle(vis, pt, 11, (30, 30, 30), 2)
            elif board[r][c] == WHITE:
                cv2.circle(vis, pt, 11, (255, 255, 255), 2)
                cv2.circle(vis, pt, 11, (0, 0, 0), 1)
    cv2.imwrite(out_path, vis)
    print(f"标注图已保存: {out_path}")


def run_camera(cfg, args) -> int:
    """实时相机模式:画面窗口 + 状态变化提示,q/ESC 退出。"""
    from .camera import Camera

    cam = Camera(index=cfg["camera"]["index"],
                 width=cfg["camera"]["width"], height=cfg["camera"]["height"])
    if not cam.open():
        print(f"无法打开相机(索引 {cfg['camera']['index']}),检查连接/占用", file=sys.stderr)
        return 2

    system = VisionSystem(cfg, camera=cam)
    last_state = None
    last_board = None
    print("相机模式:q 或 ESC 退出")
    try:
        while True:
            ok, frame = cam.read()
            if not ok or frame is None:
                print("相机断开")
                break
            obs = system.observe(frame)
            # 状态按类别比较(忽略 px 数值等细节),避免同类信息刷屏
            state = (obs.stable, obs.reason.split(":")[0])
            if state != last_state:
                print(f"[frame {obs.frame_id}] stable={obs.stable} reason={obs.reason!r}")
                last_state = state
            if obs.stable and obs.board is not None and obs.board != last_board:
                print("棋局更新:")
                print(format_board(obs.board))
                last_board = obs.board
            # 预览窗口始终显示实时画面;识别到棋盘时叠加交点与棋子标注
            vis = (_annotate_frame(frame, obs)
                   if obs.geometry is not None and obs.board is not None
                   else frame)
            cv2.putText(vis, f"stable={obs.stable} {obs.reason}"[:80],
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
            cv2.imshow("gomoku-vision", vis)
            key = cv2.waitKey(1)
            if key in (ord("q"), 27):
                break
    except KeyboardInterrupt:
        pass
    finally:
        cam.release()
        cv2.destroyAllWindows()
    return 0


def _annotate_frame(frame, obs):
    """在原始图上画交叉点与棋子,用于实时预览。"""
    if frame is None:
        return np.zeros((240, 320, 3), np.uint8)
    vis = frame.copy()
    grid = np.asarray(obs.geometry.grid_pixels)
    for r in range(grid.shape[0]):
        for c in range(grid.shape[1]):
            u, v = grid[r, c]
            pt = (int(round(u)), int(round(v)))
            cv2.circle(vis, pt, 2, (0, 0, 255), -1)
            if obs.board[r][c] == BLACK:
                cv2.circle(vis, pt, 11, (30, 30, 30), 2)
            elif obs.board[r][c] == WHITE:
                cv2.circle(vis, pt, 11, (255, 255, 255), 2)
                cv2.circle(vis, pt, 11, (0, 0, 0), 1)
    return vis


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m vision", description="五子棋棋盘识别(A)")
    ap.add_argument("image", nargs="?", help="输入图片路径(--camera 模式可省略)")
    ap.add_argument("--config", default=None, help="视觉配置 YAML(默认用内置默认值)")
    ap.add_argument("--save", default=None, help="保存标注结果图")
    ap.add_argument("--camera", action="store_true", help="实时相机模式")
    args = ap.parse_args(argv)

    cfg = load_vision_config(args.config)
    if args.camera:
        return run_camera(cfg, args)
    if not args.image:
        ap.error("需要图片路径,或使用 --camera 进入相机模式")

    img = cv2.imread(args.image)
    if img is None:
        print(f"无法读取图片: {args.image}", file=sys.stderr)
        return 2

    obs = VisionSystem(cfg).observe(img)
    print(f"frame_id={obs.frame_id} stable={obs.stable} reason={obs.reason!r}")
    if obs.board is None:
        print("本次无可靠观测")
        return 1
    print(format_board(obs.board))
    if args.save:
        annotate(img, obs.geometry, obs.board, args.save)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
