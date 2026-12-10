"""视觉模块独立运行入口(A 的交付物之一)。

用法:
    python -m vision <图片路径> [--config config/vision.yaml] [--save out.png]

输出识别出的 15x15 棋局矩阵(. 空 / X 黑 / O 白)与观测状态,
--save 时额外保存标注了交叉点与分类结果的图。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from common.models import BLACK, WHITE

from .board_detection import _order_corners, build_grid
from .config import load_vision_config
from .observation import VisionSystem


def format_board(board) -> str:
    symbol = {0: ".", BLACK: "X", WHITE: "O"}
    return "\n".join(" ".join(symbol[v] for v in row) for row in board)


def annotate(image: np.ndarray, geometry, board, out_path: str) -> None:
    vis = _annotate_frame(image, geometry, board)
    if not cv2.imwrite(out_path, vis):
        raise OSError(f"无法写入标注图: {out_path}")
    print(f"标注图已保存: {out_path}")


def run_camera(cfg, args) -> int:
    """实时相机模式:画面窗口 + 状态变化提示,q/ESC 退出。"""
    from .camera import Camera

    cam = Camera(index=cfg["camera"]["index"],
                 width=cfg["camera"]["width"], height=cfg["camera"]["height"])
    if not cam.open():
        print(f"无法打开相机(索引 {cfg['camera']['index']}),检查连接/占用", file=sys.stderr)
        return 2
    print("相机模式:q 或 ESC 退出")
    return _live_loop(cam, VisionSystem(cfg, camera=cam))


def run_camera_click(cfg, args) -> int:
    """手动示教模式:点选棋盘四角后,用固定角点运行识别流程。

    用于自动检测失败/场景杂乱的快速验证,或现场固定支架的人工
    初始化。依次点击 左上 → 右上 → 右下 → 左下,Enter 确认。
    相机移动后需要重新示教。
    """
    from .camera import Camera

    cam = Camera(index=cfg["camera"]["index"],
                 width=cfg["camera"]["width"], height=cfg["camera"]["height"])
    if not cam.open():
        print(f"无法打开相机(索引 {cfg['camera']['index']}),检查连接/占用", file=sys.stderr)
        return 2
    clicks: list[tuple[float, float]] = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 4:
            clicks.append((float(x), float(y)))

    cv2.namedWindow("gomoku-click")
    cv2.setMouseCallback("gomoku-click", on_mouse)
    print("窗口为实时画面:先调整相机位置,对准后点击棋盘最外圈线的四个交点")
    print("点击顺序不限,点满 4 个后自动按 左上/右上/右下/左下 排序;")
    print("Enter 确认, r 重新点, q 退出")
    teaching = VisionSystem(cfg)
    while True:
        ok, frame = cam.read()  # 持续取帧,调整位置时画面实时更新
        if not ok or frame is None:
            print("相机断开")
            cv2.destroyAllWindows()
            cam.release()
            return 2
        frame = teaching.prepare_frame(frame)
        vis = frame.copy()
        for i, (x, y) in enumerate(clicks):
            cv2.circle(vis, (int(x), int(y)), 6, (0, 0, 255), -1)
            cv2.putText(vis, str(i + 1), (int(x) + 8, int(y)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        if len(clicks) == 4:
            sorted_c = _order_corners(np.array(clicks, np.float32))
            cv2.polylines(vis, [np.round(sorted_c).astype(np.int32)], True,
                          (0, 255, 0), 2)
            # 稀疏网格预览(每 3 格画一点),确认四角解读正确再按 Enter
            try:
                grid = build_grid(frame, sorted_c, cfg).grid_pixels
                for r in range(0, 15, 3):
                    for c in range(0, 15, 3):
                        u, v = grid[r, c]
                        cv2.circle(vis, (int(round(u)), int(round(v))), 2,
                                   (255, 0, 255), -1)
            except Exception:
                pass
        if clicks:
            hint = (f"已点 {len(clicks)}/4,紫点为预期网格,对得上棋盘再 Enter,"
                    f"对不上按 r 重点")
        else:
            hint = "调整相机位置,对准后点击棋盘最外圈线的四个交点(顺序不限)"
        cv2.putText(vis, hint[:68], (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 200, 255), 2)
        cv2.imshow("gomoku-click", vis)
        key = cv2.waitKey(30) & 0xFF
        if key == 13:  # Enter
            if len(clicks) == 4:
                break
            print("还需要点满 4 个角点")
        elif key == ord("r"):
            clicks.clear()
            print("已清除,重新点")
        elif key in (ord("q"), 27):
            cv2.destroyAllWindows()
            cam.release()
            return 0
    cv2.destroyWindow("gomoku-click")
    corners = _order_corners(np.array(clicks, np.float32))
    print(f"已确认四角(TL/TR/BR/BL): {corners.tolist()}")
    print("示教模式运行中:自动检测可用时网格自动跟踪,否则用固定四角;")
    print("q/ESC 退出, t 重新示教, s 存快照")
    code = _live_loop(cam, VisionSystem(cfg, camera=cam, fixed_corners=corners),
                      label="示教模式")
    if code == 1:
        print("重新示教...")
        return run_camera_click(cfg, args)
    return code


def run_image_click(cfg, image_path: str) -> int:
    """在静态图片上点选棋盘四角,输出识别结果与标注图。

    用于自动检测失败的照片排查:点选顺序不限,点满显示预期网格
    预览,Enter 确认后按示教四角跑完整识别并保存标注图。
    """
    img = cv2.imread(image_path)
    if img is None:
        print(f"无法读取图片: {image_path}", file=sys.stderr)
        return 2
    shown = VisionSystem(cfg).prepare_frame(img)
    scale = min(1.0, 1280.0 / img.shape[1], 960.0 / img.shape[0])
    disp = cv2.resize(shown, None, fx=scale, fy=scale) if scale < 1.0 else shown

    clicks: list[tuple[float, float]] = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 4:
            clicks.append((float(x), float(y)))

    cv2.namedWindow("gomoku-click")
    cv2.setMouseCallback("gomoku-click", on_mouse)
    print("点选棋盘最外圈线的四个交点(顺序不限),Enter 确认, r 重来, q 退出")
    while True:
        vis = disp.copy()
        for i, (x, y) in enumerate(clicks):
            cv2.circle(vis, (int(x), int(y)), 6, (0, 0, 255), -1)
            cv2.putText(vis, str(i + 1), (int(x) + 8, int(y)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        if len(clicks) == 4:
            sorted_c = _order_corners(np.array(clicks, np.float32))
            cv2.polylines(vis, [np.round(sorted_c).astype(np.int32)], True,
                          (0, 255, 0), 2)
            try:
                grid = build_grid(disp, sorted_c, cfg).grid_pixels
                for r in range(0, 15, 3):
                    for c in range(0, 15, 3):
                        u, v = grid[r, c]
                        cv2.circle(vis, (int(round(u)), int(round(v))), 2,
                                   (255, 0, 255), -1)
            except Exception:
                pass
        hint = (f"已点 {len(clicks)}/4,紫点对得上棋盘再 Enter,否则 r 重来"
                if clicks else "点选棋盘最外圈线的四个交点(顺序不限)")
        cv2.putText(vis, hint[:64], (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 200, 255), 2)
        cv2.imshow("gomoku-click", vis)
        key = cv2.waitKey(30) & 0xFF
        if key == 13:
            if len(clicks) == 4:
                break
            print("还需要点满 4 个角点")
        elif key == ord("r"):
            clicks.clear()
        elif key in (ord("q"), 27):
            cv2.destroyAllWindows()
            return 0
    cv2.destroyAllWindows()
    corners = _order_corners(np.array(clicks, np.float32)) / scale

    obs = VisionSystem(cfg, fixed_corners=corners).observe(img)
    print(f"frame_id={obs.frame_id} stable={obs.stable} reason={obs.reason!r}")
    if obs.board is None:
        print("本次无可靠观测")
        return 1
    print(format_board(obs.board))
    out = str(Path(image_path).with_name(
        Path(image_path).stem + "_annotated.png"))
    annotate(shown, obs.geometry, obs.board, out)
    return 0


def _live_loop(cam, system: VisionSystem, label: str = "") -> int:
    """相机模式主循环:状态提示 + 标注预览 + s 快照 + t 重新示教。

    返回 0 = 正常退出;1 = 请求重新示教(仅示教模式使用)。
    """
    last_state = None
    last_board = None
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
            shown = system.prepare_frame(frame)
            vis = (_annotate_frame(shown, obs.geometry, obs.board)
                   if obs.geometry is not None and obs.board is not None
                   else shown.copy())
            text = f"[{label}] stable={obs.stable} {obs.reason}" if label \
                else f"stable={obs.stable} {obs.reason}"
            cv2.putText(vis, text[:80], (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 200, 255), 2)
            cv2.imshow("gomoku-vision", vis)
            key = cv2.waitKey(1)
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                _save_snapshot(frame, shown, obs)
            if key == ord("t") and label:
                cv2.destroyAllWindows()
                return 1
    except KeyboardInterrupt:
        pass
    finally:
        cam.release()
        cv2.destroyAllWindows()
    return 0


def _annotate_frame(frame, geometry, board):
    """在与交点同一像素域的画面上标注棋盘。"""
    vis = frame.copy()
    grid = np.asarray(geometry.grid_pixels)
    for r in range(grid.shape[0]):
        for c in range(grid.shape[1]):
            u, v = grid[r, c]
            pt = (int(round(u)), int(round(v)))
            cv2.circle(vis, pt, 2, (0, 0, 255), -1)
            if board[r][c] == BLACK:
                cv2.circle(vis, pt, 11, (30, 30, 30), 2)
            elif board[r][c] == WHITE:
                cv2.circle(vis, pt, 11, (255, 255, 255), 2)
                cv2.circle(vis, pt, 11, (0, 0, 0), 1)
    return vis


def _save_snapshot(frame, shown, obs) -> None:
    """分别保存未叠字的相机帧和本次识别结果。"""
    import time

    ts = time.strftime("%Y%m%d_%H%M%S")
    raw_path = f"cam_snapshot_{ts}.png"
    dbg_path = f"cam_debug_{ts}.png"
    debug = (_annotate_frame(shown, obs.geometry, obs.board)
             if obs.geometry is not None and obs.board is not None else shown.copy())
    cv2.putText(debug, f"stable={obs.stable} {obs.reason}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2)
    if cv2.imwrite(raw_path, frame) and cv2.imwrite(dbg_path, debug):
        print(f"已保存 {raw_path} / {dbg_path}")
    else:
        print("快照写入失败，请检查当前目录的写入权限", file=sys.stderr)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m vision", description="五子棋棋盘识别(A)")
    ap.add_argument("image", nargs="?", help="输入图片路径(--camera 模式可省略)")
    ap.add_argument("--config", default="config/vision.yaml", help="视觉配置 YAML")
    ap.add_argument("--save", default=None, help="保存标注结果图")
    ap.add_argument("--camera", action="store_true", help="实时相机模式")
    ap.add_argument("--camera-index", type=int, help="覆盖配置中的相机索引")
    ap.add_argument("--click", action="store_true",
                    help="手动示教模式:点选棋盘四角后运行识别")
    ap.add_argument("--click-image", default=None,
                    help="在静态图片上点选棋盘四角并输出识别结果")
    args = ap.parse_args(argv)

    cfg = load_vision_config(args.config)
    if args.camera_index is not None:
        cfg["camera"]["index"] = args.camera_index
    if args.click_image:
        return run_image_click(cfg, args.click_image)
    if args.click:
        return run_camera_click(cfg, args)
    if args.camera:
        return run_camera(cfg, args)
    if not args.image:
        ap.error("需要图片路径,或使用 --camera 进入相机模式")

    img = cv2.imread(args.image)
    if img is None:
        print(f"无法读取图片: {args.image}", file=sys.stderr)
        return 2

    system = VisionSystem(cfg)
    obs = system.observe(img)
    print(f"frame_id={obs.frame_id} stable={obs.stable} reason={obs.reason!r}")
    if obs.board is None:
        print("本次无可靠观测")
        return 1
    print(format_board(obs.board))
    if args.save:
        annotate(system.prepare_frame(img), obs.geometry, obs.board, args.save)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
