"""pytest 公共配置:把仓库根加入 sys.path,提供配置与样本加载 fixture。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FIXTURES = ROOT / "tests" / "fixtures" / "vision"

from vision.config import load_vision_config  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    return load_vision_config(ROOT / "config" / "vision.yaml")


@pytest.fixture
def load_fixture():
    def _load(name: str):
        img = cv2.imread(str(FIXTURES / f"{name}.png"))
        assert img is not None, (
            f"缺少测试样本 {name}.png —— 先运行 "
            f"python tests/fixtures/vision/generate_fixtures.py"
        )
        with open(FIXTURES / f"{name}.json", encoding="utf-8") as f:
            gt = json.load(f)
        return img, gt

    return _load


class FakeCamera:
    """测试用假相机:按顺序返回帧,之后模拟断开。"""

    def __init__(self, frames, fail_after=True):
        self.frames = list(frames)
        self.fail_after = fail_after
        self._i = 0

    def read(self):
        if self._i >= len(self.frames):
            return False, None
        frame = self.frames[self._i]
        self._i += 1
        return True, frame


@pytest.fixture
def fake_camera():
    return FakeCamera
