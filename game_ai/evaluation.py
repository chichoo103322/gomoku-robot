"""棋型评估：基于连子数与两端开闭的启发式打分。

对每个方向的每条线段统计连续同色棋子长度与两端空位数量，映射为分数。
分值高低反映棋型强弱：成五 > 活四 > 冲四 > 活三 > 眠三 > 活二 > 眠二。

注：当前为第一版，仅识别“连续”棋型；跳四（如 X.XXX）等可后续增强。
"""

from __future__ import annotations

from common.models import EMPTY

SIZE = 15

FIVE = 10_000_000
LIVE_FOUR = 1_000_000
FOUR = 100_000
LIVE_THREE = 50_000
THREE = 5_000
LIVE_TWO = 1_000
TWO = 100


def _score_run(length: int, open_ends: int) -> int:
    """open_ends 为该连子两端空位的个数（0/1/2）。"""
    if length >= 5:
        return FIVE
    if length == 4:
        return LIVE_FOUR if open_ends == 2 else FOUR if open_ends == 1 else 0
    if length == 3:
        return LIVE_THREE if open_ends == 2 else THREE if open_ends == 1 else 0
    if length == 2:
        return LIVE_TWO if open_ends == 2 else TWO if open_ends == 1 else 0
    if length == 1:
        return 10 if open_ends == 2 else 1 if open_ends == 1 else 0
    return 0


def _build_lines():
    """预计算所有线段（行、列、两条对角线）的坐标索引。"""
    idxs = []
    for r in range(SIZE):
        idxs.append([(r, c) for c in range(SIZE)])            # 行
    for c in range(SIZE):
        idxs.append([(r, c) for r in range(SIZE)])            # 列
    for k in range(-SIZE + 1, SIZE):
        idxs.append([(r, c) for r in range(SIZE) for c in range(SIZE) if r - c == k])  # 主对角线
    for k in range(0, 2 * SIZE - 1):
        idxs.append([(r, c) for r in range(SIZE) for c in range(SIZE) if r + c == k])  # 副对角线
    return idxs


_LINES = _build_lines()


def _score_line(board, idxs, player: int) -> int:
    score = 0
    n = len(idxs)
    i = 0
    while i < n:
        r, c = idxs[i]
        if board[r][c] == player:
            j = i
            while j < n and board[idxs[j][0]][idxs[j][1]] == player:
                j += 1
            length = j - i
            left_empty = i > 0 and board[idxs[i - 1][0]][idxs[i - 1][1]] == EMPTY
            right_empty = j < n and board[idxs[j][0]][idxs[j][1]] == EMPTY
            score += _score_run(length, int(left_empty) + int(right_empty))
            i = j
        else:
            i += 1
    return score


def evaluate_player(board, player: int) -> int:
    """某一方的棋型总分。"""
    total = 0
    for idxs in _LINES:
        total += _score_line(board, idxs, player)
    return total


def evaluate(board, player: int) -> int:
    """从 player 视角评估：己方棋型分减去对手棋型分。"""
    return evaluate_player(board, player) - evaluate_player(board, -player)
