"""博弈搜索：带时间限制的迭代加深 Alpha-Beta 剪枝（Negamax）。

对外统一接口 choose_move(board, player) -> Move | None。
"""

from __future__ import annotations

import time

from common.models import EMPTY, Move
from .evaluation import evaluate
from .rules import apply_move, in_bounds, is_full, winner, winner_at

INF = 10 ** 9
WIN_SCORE = 10 ** 8  # 实际取胜的分数，介于评价分与 INF 之间

_DIRS = ((1, 0), (0, 1), (1, 1), (1, -1))


def _candidate_moves(board):
    """候选点：空棋盘取中心；否则取已有棋子周围距离<=2的空位。"""
    occupied = [(r, c) for r in range(15) for c in range(15) if board[r][c] != EMPTY]
    if not occupied:
        return [Move(7, 7)]
    cand = set()
    for r, c in occupied:
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if in_bounds(nr, nc) and board[nr][nc] == EMPTY:
                    cand.add((nr, nc))
    return [Move(r, c) for r, c in sorted(cand)]


def _find_immediate(board, player):
    """返回 player 一步取胜的落点；无则 None。"""
    for mv in _candidate_moves(board):
        b2 = apply_move(board, mv, player)
        if winner_at(b2, mv.row, mv.col) == player:
            return mv
    return None


def _order_key(board, mv: Move, player: int) -> int:
    """候选落点的快速评分：己方连子越长、跳连子越多、且能挡对手威胁的越先试。"""
    s = 0
    for dr, dc in _DIRS:
        for p, w in ((player, 5), (-player, 4)):
            cnt = 1  # 含落子本身
            jump = 0
            for sign in (1, -1):
                rr, cc = mv.row + dr * sign, mv.col + dc * sign
                k = 0
                while in_bounds(rr, cc) and board[rr][cc] == p:
                    k += 1
                    rr += dr * sign
                    cc += dc * sign
                cnt += k
                # 紧邻连子后若隔一个空位还有连子，计入跳连子
                if in_bounds(rr, cc) and board[rr][cc] == EMPTY:
                    rr2, cc2 = rr + dr * sign, cc + dc * sign
                    while in_bounds(rr2, cc2) and board[rr2][cc2] == p:
                        jump += 1
                        rr2 += dr * sign
                        cc2 += dc * sign
            s += (cnt + jump) * w
    s -= (abs(mv.row - 7) + abs(mv.col - 7)) // 2
    return s


class Engine:
    """可配置的五子棋引擎。"""

    def __init__(self, time_limit: float = 2.0, max_depth: int = 6):
        self.time_limit = time_limit
        self.max_depth = max_depth
        self._deadline = 0.0
        self.nodes = 0

    def choose_move(self, board, player: int) -> Move | None:
        if winner(board) != EMPTY or is_full(board):
            return None

        # 1) 直接取胜
        win = _find_immediate(board, player)
        if win is not None:
            return win
        # 2) 必须阻挡对手直接取胜
        block = _find_immediate(board, -player)
        if block is not None:
            return block

        # 3) 迭代加深
        self._deadline = time.monotonic() + self.time_limit
        self.nodes = 0
        best = None
        for depth in range(1, self.max_depth + 1):
            score, mv, completed = self._search_root(board, player, depth)
            if completed and mv is not None:
                best = mv
            if time.monotonic() >= self._deadline:
                break
            if score >= WIN_SCORE:
                break

        if best is None:
            cand = _candidate_moves(board)
            best = cand[0] if cand else None
        return best

    def _search_root(self, board, player, depth):
        alpha, beta = -INF, INF
        best_move, best_score, completed = None, -INF, True
        for mv in self._ordered(board, player):
            b2 = apply_move(board, mv, player)
            score = -self._negamax(b2, -player, mv, depth - 1, -beta, -alpha)
            if score > best_score:
                best_score, best_move = score, mv
            alpha = max(alpha, score)
            if time.monotonic() >= self._deadline:
                completed = False
                break
        return best_score, best_move, completed

    def _negamax(self, board, player, last, depth, alpha, beta):
        self.nodes += 1
        if last is not None and winner_at(board, last.row, last.col) != EMPTY:
            # 对手上一步已成五，从 player 视角为负，离根越近负得越多（越快结束越优）
            return -(WIN_SCORE + depth)
        if is_full(board):
            return 0
        if depth == 0 or time.monotonic() >= self._deadline:
            return evaluate(board, player)

        value = -INF
        for mv in self._ordered(board, player):
            b2 = apply_move(board, mv, player)
            score = -self._negamax(b2, -player, mv, depth - 1, -beta, -alpha)
            if score > value:
                value = score
            if value > alpha:
                alpha = value
            if alpha >= beta:
                break
        return value if value != -INF else evaluate(board, player)

    def _ordered(self, board, player):
        """启发式排序：能直接取胜的点优先，其余按威胁大小。"""
        moves = _candidate_moves(board)
        winners, rest = [], []
        for mv in moves:
            b2 = apply_move(board, mv, player)
            if winner_at(b2, mv.row, mv.col) == player:
                winners.append(mv)
            else:
                rest.append(mv)
        rest.sort(key=lambda mv: -_order_key(board, mv, player))
        return winners + rest


def choose_move(board, player: int, time_limit: float = 2.0, max_depth: int = 6) -> Move | None:
    """统一接口：choose_move(board, player) -> Move | None。"""
    engine = Engine(time_limit=time_limit, max_depth=max_depth)
    return engine.choose_move(board, player)
