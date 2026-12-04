"""视觉模块(A)。

主要接口(对 B):
    system = VisionSystem(load_vision_config("config/vision.yaml"))
    obs = system.observe()          # -> Observation

静态图片快速调用:
    obs = observe_image("path/to/image.png")
"""
from .board_detection import BoardGrid, BoardNotFoundError, build_grid, detect_board_corners
from .camera import Camera, CameraDisconnectedError, ImageSource
from .camera_calibration import (
    CameraIntrinsics,
    Undistorter,
    calibrate,
    collect_chessboard_frames,
    load_intrinsics,
    save_intrinsics,
)
from .config import load_vision_config
from .observation import VisionSystem, observe_image
from .piece_detection import PieceResult, classify_pieces

__all__ = [
    "BoardGrid",
    "BoardNotFoundError",
    "Camera",
    "CameraDisconnectedError",
    "CameraIntrinsics",
    "ImageSource",
    "PieceResult",
    "Undistorter",
    "VisionSystem",
    "build_grid",
    "calibrate",
    "classify_pieces",
    "collect_chessboard_frames",
    "detect_board_corners",
    "load_intrinsics",
    "load_vision_config",
    "observe_image",
    "save_intrinsics",
]
