"""B 的整合测试用模拟视觉：维护“物理棋盘”，observe() 返回稳定观测。

注意：这是 B 为无硬件联调维护的替身，区别于 A 未来的真实 vision 实现。
"""

from __future__ import annotations

from common.models import Observation
from game_ai.rules import apply_move, empty_board


class MockVision:
    def __init__(self, board=None, stable: bool = True):
        self.board = board if board is not None else empty_board()
        self.stable = stable
        self.frame_id = 0

    def observe(self) -> Observation:
        self.frame_id += 1
        return Observation(
            board=[row[:] for row in self.board],
            geometry=None,
            stable=self.stable,
            frame_id=self.frame_id,
        )

    def simulate_human_move(self, move, player: int):
        """模拟真人把棋子放到物理棋盘上。"""
        self.board = apply_move(self.board, move, player)
