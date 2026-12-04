"""生成视觉测试样本(A 的开发工具):空盘、中局、透视变形中局。

以团队棋盘设计图 board_design.pdf(15x15, 31.4x32.6cm)渲染为底,
按已知几何在交叉点上放置黑白棋子,并输出带 ground truth 的 JSON。

用法(在仓库根目录):
    python tests/fixtures/vision/generate_fixtures.py [--dpi 100] [--pdf 路径]

依赖(requirements-dev.txt): pypdfium2, Pillow, numpy, opencv-python

棋盘设计图实测几何(pt,1pt=0.352778mm):
    页面 890.08 x 924.09 = 31.4 x 32.6 cm
    网格原点 (48.19, 45.35),格距 dx=56.69pt(2.0cm) dy=59.53pt(2.1cm)
    星位 (3,3) (3,11) (7,7) (11,3) (11,11)
棋子直径按 21.5mm 假设,实测尺寸不同时改 PIECE_DIAMETER_MM。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

# ---- 棋盘设计图几何(pt) ----
PAGE_W_PT, PAGE_H_PT = 890.0787, 924.0945
GRID_X0_PT, GRID_Y0_PT = 48.18898, 45.35437
DX_PT, DY_PT = 56.69, 59.53
N = 15
BOARD_RECT_PT = (GRID_X0_PT, GRID_Y0_PT,
                 GRID_X0_PT + 14 * DX_PT, GRID_Y0_PT + 14 * DY_PT)

PIECE_DIAMETER_MM = 21.5

# 中局局面(1 黑,-1 白):四角 + 四个星位 + 中心 2x2 密集 + 孤子
MIDGAME_PIECES = [
    (0, 0, 1), (0, 14, -1), (14, 14, 1), (14, 0, -1),      # 四角
    (3, 3, -1), (3, 11, 1), (11, 3, 1), (11, 11, -1),      # 星位
    (7, 7, 1), (7, 8, -1), (8, 8, 1), (8, 7, -1),          # 中心密集
    (5, 10, -1), (9, 2, 1),                                # 孤子
]


def render_board(pdf_path: Path, dpi: int) -> np.ndarray:
    """渲染设计图 PDF,返回 BGR uint8 图像。"""
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(str(pdf_path))
    img = pdf[0].render(scale=dpi / 72.0).to_pil()
    pdf.close()
    rgb = np.asarray(img.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def draw_piece(img: np.ndarray, r: int, c: int, color: int, scale: float) -> None:
    """在交叉点 (r,c) 画一枚棋子。color: 1 黑,-1 白。"""
    x = int(round((GRID_X0_PT + c * DX_PT) * scale))
    y = int(round((GRID_Y0_PT + r * DY_PT) * scale))
    radius = int(round(PIECE_DIAMETER_MM / 2 / 25.4 * scale * 72.0))
    if color == 1:
        cv2.circle(img, (x, y), radius, (30, 30, 30), -1)
    else:
        cv2.circle(img, (x, y), radius, (245, 245, 245), -1)
        cv2.circle(img, (x, y), radius, (90, 90, 90), 2)  # 白棋描边,模拟轮廓阴影


def grid_px(scale: float) -> np.ndarray:
    """15x15 交叉点像素坐标(未变形)。"""
    pts = np.empty((N, N, 2), np.float64)
    for r in range(N):
        for c in range(N):
            pts[r, c] = ((GRID_X0_PT + c * DX_PT) * scale,
                         (GRID_Y0_PT + r * DY_PT) * scale)
    return pts


def make_board(pieces: list[tuple[int, int, int]], dpi: int) -> np.ndarray:
    """由落子列表生成 15x15 矩阵(0 空 / 1 黑 / -1 白)。"""
    board = np.zeros((N, N), np.int8)
    for r, c, color in pieces:
        board[r, c] = color
    return board


def scene(pdf_path: Path, dpi: int, pieces: list[tuple[int, int, int]],
          warp_offsets=None) -> tuple[np.ndarray, dict]:
    """生成一个场景:渲染 + 放子 + 可选透视变形,返回 (图像, ground-truth)。"""
    scale = dpi / 72.0
    img = render_board(pdf_path, dpi)
    for r, c, color in pieces:
        draw_piece(img, r, c, color, scale)
    img = cv2.GaussianBlur(img, (3, 3), 0)  # 模拟相机成像
    noise = np.random.default_rng(0).normal(0, 3.0, img.shape)
    img = np.clip(img.astype(np.float64) + noise, 0, 255).astype(np.uint8)

    corners = np.array([[BOARD_RECT_PT[0], BOARD_RECT_PT[1]],
                        [BOARD_RECT_PT[2], BOARD_RECT_PT[1]],
                        [BOARD_RECT_PT[2], BOARD_RECT_PT[3]],
                        [BOARD_RECT_PT[0], BOARD_RECT_PT[3]]], np.float64) * scale
    grid = grid_px(scale)

    if warp_offsets is not None:
        src = corners.astype(np.float32)
        dst = src + np.asarray(warp_offsets, np.float32)
        homography = cv2.getPerspectiveTransform(src, dst)
        ih, iw = img.shape[:2]
        border = (115, 200, 244)  # 页面木色,模拟棋盘外的桌面
        img = cv2.warpPerspective(img, homography, (iw, ih), borderValue=border)
        # 同步变换 ground truth
        ones = np.ones((N, N, 1), np.float64)
        mapped = np.concatenate([grid, ones], axis=-1) @ homography.T
        grid = mapped[..., :2] / mapped[..., 2:3]
        corners = cv2.perspectiveTransform(
            corners.reshape(1, 4, 2).astype(np.float32), homography
        ).reshape(4, 2).astype(np.float64)

    gt = {
        "board": make_board(pieces, dpi).tolist(),
        "grid_px": grid.tolist(),
        "corners_px": corners.tolist(),  # TL, TR, BR, BL
        "board_rect_px": [BOARD_RECT_PT[0] * scale, BOARD_RECT_PT[1] * scale,
                          BOARD_RECT_PT[2] * scale, BOARD_RECT_PT[3] * scale],
        "dpi": dpi,
        "piece_radius_px": PIECE_DIAMETER_MM / 2 / 25.4 * dpi,
        "warped": warp_offsets is not None,
    }
    return img, gt


def save(name: str, outdir: Path, img: np.ndarray, gt: dict) -> None:
    cv2.imwrite(str(outdir / f"{name}.png"), img)
    with open(outdir / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(gt, f, indent=2, ensure_ascii=False)
    print(f"已生成 {name}.png / {name}.json")


def main() -> None:
    ap = argparse.ArgumentParser(description="生成视觉测试样本")
    ap.add_argument("--dpi", type=int, default=100)
    ap.add_argument("--pdf", default=None, help="棋盘设计图 PDF,默认取本目录 board_design.pdf")
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    pdf_path = Path(args.pdf) if args.pdf else here / "board_design.pdf"
    if not pdf_path.is_file():
        raise SystemExit(f"找不到棋盘设计图: {pdf_path}")

    save("empty_board", here,
         *scene(pdf_path, args.dpi, []))
    save("midgame_board", here,
         *scene(pdf_path, args.dpi, MIDGAME_PIECES))
    save("midgame_board_warped", here,
         *scene(pdf_path, args.dpi, MIDGAME_PIECES,
                warp_offsets=[(-25, -18), (30, -22), (18, 28), (-32, 24)]))


if __name__ == "__main__":
    main()
