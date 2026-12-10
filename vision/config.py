"""视觉配置加载(A)。config/vision.yaml 中的字段覆盖这里的默认值。

默认阈值基于团队棋盘设计图(木色 RGB(244,200,115),黑线黑子白子)
渲染的测试样本标定;真实相机下需用现场照片重新调参。
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "camera": {
        "index": 0,
        "width": 1280,
        "height": 720,
    },
    "calibration": {
        # 相机内参文件(由 camera_calibration.save_intrinsics 生成,不入库)
        "file": "config/camera_intrinsics.yaml",
        # BoardGeometry 携带的像素域标识:未去畸变为 "raw"
        "calibration_id": "raw",
        "undistort": True,  # 加载到内参时自动去畸变
    },
    "board": {
        "grid_size": [15, 15],
        # 透视矫正后棋盘每格像素(棋盘被矫正为 (14*cell) x (14*cell) 的正方形图)
        "canonical_cell_px": 30.0,
        # 棋盘暗色区域至少占画面面积的比例,小于则判定未找到棋盘
        "min_area_ratio": 0.05,
        # 二值化方式: "otsu" 自适应 或 "fixed" 固定阈值
        "threshold": "otsu",
        "fixed_threshold": 127,
        # 棋盘边框拟合质量上限(px),超过视为定位不可信
        "max_border_deviation_px": 3.0,
    },
    "piece": {
        # 交点中心采样圆半径(相对单格像素)
        "center_radius_cell": 0.42,
        # 饱和度判据:木色棋盘饱和度约 135,黑白棋子饱和度接近 0
        "min_sat_delta": 30.0,   # 背景饱和度 - 中心饱和度,超过视为有棋子
        "max_sat_piece": 80.0,   # 中心饱和度上限,低于才算棋子(排除木底/星位)
        # 亮度判据(HSV V):低于视为黑棋,高于视为白棋
        "black_max_v": 120.0,
        "white_min_v": 120.0,
    },
    "occlusion": {
        # 棋盘区内"疑似手部"像素占比上限,超过判定手部遮挡
        "skin_ratio_threshold": 0.05,
        # 与棋盘本色(四边形内颜色中位数)的 BGR 距离小于该值的像素
        # 不算手:木色棋盘在暗光下会落入肤色区间,必须排除
        "board_color_tolerance": 40.0,
        # 疑似手部色块的最小面积(占全图比例),散点噪声不算
        "min_blob_area_ratio": 0.005,
    },
    "stability": {
        # 相机模式下连续一致帧数达到该值才 stable
        "min_consistent_frames": 3,
        # 帧间平均灰度差上限,超过判定画面在动(运动/手未离开)
        "max_frame_diff_mean": 12.0,
    },
}


def load_vision_config(path: str | Path | None = None) -> dict[str, Any]:
    """加载视觉配置。path 不存在时只使用默认值。"""
    cfg = copy.deepcopy(DEFAULTS)
    if path and Path(path).is_file():
        with open(path, encoding="utf-8") as f:
            user_cfg = yaml.safe_load(f) or {}
        _merge(cfg, user_cfg)
    return cfg


def _merge(base: dict, override: dict) -> None:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
