"""棋型评估：基于连子与两端开闭的启发式打分。

对每个方向的每条线段统计连续同色棋子长度与两端空位数量，并识别跳连子
（单空位连接两侧连子，如 XX_XX、X_XX），映射为棋型分值：
成五 > 活四 > 冲四 > 活三 > 眠三 > 活二 > 眠二。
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
    """连续连子打分。open_ends 为两端空位个数（0/1/2）。"""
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


def _score_jump(combined: int, open_ends: int) -> int:
    """跳连子打分。combined 为单空位两侧连子总数，落于该空位后成 combined+1 连。

    跳四（如 XX_XX、X_XXX）只有一个补点、可被堵，属于冲四而非成五；
    跳三（如 XX_X、X_XX）补点后可成活四。
    """
    if combined >= 4:
        return FOUR
    if combined == 3:
        return LIVE_THREE if open_ends == 2 else THREE if open_ends == 1 else 0
    if combined == 2:
        return LIVE_TWO if open_ends == 2 else TWO if open_ends == 1 else 0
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
    n = len(idxs)
    line = [board[r][c] for r, c in idxs]
    score = 0

    # 连续连子
    i = 0
    while i < n:
        if line[i] == player:
            j = i
            while j < n and line[j] == player:
                j += 1
            length = j - i
            left_empty = i > 0 and line[i - 1] == EMPTY
            right_empty = j < n and line[j] == EMPTY
            score += _score_run(length, int(left_empty) + int(right_empty))
            i = j
        else:
            i += 1

    # 跳连子：单空位两侧都是己方棋子
    for g in range(1, n - 1):
        if line[g] == EMPTY and line[g - 1] == player and line[g + 1] == player:
            a = g - 2
            while a >= 0 and line[a] == player:
                a -= 1
            left_len = (g - 1) - a
            left_open = a >= 0 and line[a] == EMPTY

            b = g + 2
            while b < n and line[b] == player:
                b += 1
            right_len = b - (g + 1)
            right_open = b < n and line[b] == EMPTY

            score += _score_jump(left_len + right_len, int(left_open) + int(right_open))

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
