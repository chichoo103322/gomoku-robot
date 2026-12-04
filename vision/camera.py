"""相机接入(A):图像采集、分辨率配置、相机断开检测。

分工规范采用 Eye-to-Hand:相机安装在独立支架上,不随机械臂运动。
这里只负责取图;是否去畸变由调用方(VisionSystem)决定。
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class CameraDisconnectedError(RuntimeError):
    """相机断开/取流失败。"""


class Camera:
    """OpenCV VideoCapture 封装。"""

    def __init__(self, index: int = 0, width: int | None = None,
                 height: int | None = None):
        self.index = index
        self.width = width
        self.height = height
        self._cap: cv2.VideoCapture | None = None

    def open(self) -> bool:
        self._cap = cv2.VideoCapture(self.index)
        if self._cap is None or not self._cap.isOpened():
            self._cap = None
            return False
        if self.width:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        if self.height:
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        return True

    @property
    def connected(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    def read(self) -> tuple[bool, np.ndarray | None]:
        """返回 (ok, frame)。断开/失败时返回 (False, None)。"""
        if self._cap is None:
            return False, None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return False, None
        return True, frame

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class ImageSource:
    """离线/测试用图像源:依次读入目录(或通配符)下的图片。"""

    def __init__(self, path: str | Path, loop: bool = False):
        self.path = Path(path)
        if self.path.is_dir():
            self._files = sorted(
                p for p in self.path.iterdir()
                if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
            )
        else:
            self._files = [self.path]
        self.loop = loop
        self._i = 0

    @property
    def connected(self) -> bool:
        return bool(self._files)

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self._files:
            return False, None
        frame = cv2.imread(str(self._files[self._i]))
        self._i += 1
        if self.loop:
            self._i %= len(self._files)
        if frame is None:
            return False, None
        return True, frame
