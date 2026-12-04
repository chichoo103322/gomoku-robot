"""B 的整合测试用模拟视觉：维护“物理棋盘”，observe() 返回观测。

注意：这是 B 为无硬件联调维护的替身，区别于 A 未来的真实 vision 实现。
支持 arm_unstable() 让接下来若干帧报不稳定，用于测试主控的等待/重试逻辑。
"""

from __future__ import annotations

from common.models import Observation
from game_ai.rules import apply_move, empty_board


class MockVision:
    def __init__(self, board=None, stable: bool = True):
        self.board = board if board is not None else empty_board()
        self.stable = stable
        self.frame_id = 0
        self._pending_unstable = 0

    def arm_unstable(self, n: int = 1):
        """使接下来 n 次 observe() 报告不稳定。"""
        self._pending_unstable = n

    def observe(self) -> Observation:
        self.frame_id += 1
        is_stable = self.stable
        if self._pending_unstable > 0:
            self._pending_unstable -= 1
            is_stable = False
        return Observation(
            board=[row[:] for row in self.board],
            geometry=None,
            stable=is_stable,
            frame_id=self.frame_id,
        )

    def simulate_human_move(self, move, player: int):
        """模拟真人把棋子放到物理棋盘上。"""
        self.board = apply_move(self.board, move, player)
