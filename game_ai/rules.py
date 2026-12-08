"""五子棋规则：合法性、胜负、和棋判定。

第一版采用自由规则（无禁手），15x15 棋盘，任意方向连成五子即胜。
棋盘取值见 common.models：空=0，黑=1，白=-1。
"""

from __future__ import annotations

from common.models import BLACK, EMPTY, Move, WHITE

SIZE = 15

# 四个连线方向：水平、垂直、主对角线、副对角线
_DIRECTIONS = ((1, 0), (0, 1), (1, 1), (1, -1))


def empty_board():
    """返回一个 15x15 的空棋盘。"""
    return [[EMPTY] * SIZE for _ in range(SIZE)]


def in_bounds(row: int, col: int) -> bool:
    return 0 <= row < SIZE and 0 <= col < SIZE


def is_empty(board, row: int, col: int) -> bool:
    return in_bounds(row, col) and board[row][col] == EMPTY


def is_valid_move(board, move: Move) -> bool:
    return isinstance(move, Move) and is_empty(board, move.row, move.col)


def legal_moves(board):
    """生成所有空位。供规则测试与搜索外层使用。"""
    for r in range(SIZE):
        for c in range(SIZE):
            if board[r][c] == EMPTY:
                yield Move(r, c)


def apply_move(board, move: Move, player: int):
    """返回落子后的新棋盘（不修改原棋盘）。"""
    new = [row[:] for row in board]
    new[move.row][move.col] = player
    return new


def is_full(board) -> bool:
    return all(cell != EMPTY for row in board for cell in row)


def winner_at(board, row: int, col: int) -> int:
    """判断包含 (row, col) 的连线是否成五。返回获胜方，未成五返回 EMPTY。"""
    player = board[row][col]
    if player == EMPTY:
        return EMPTY
    for dr, dc in _DIRECTIONS:
        count = 1
        for sign in (1, -1):
            r, c = row + dr * sign, col + dc * sign
            while in_bounds(r, c) and board[r][c] == player:
                count += 1
                r += dr * sign
                c += dc * sign
        if count >= 5:
            return player
    return EMPTY


def winner(board) -> int:
    """扫描全盘，返回胜方（BLACK/WHITE），无胜方返回 EMPTY。"""
    for r in range(SIZE):
        for c in range(SIZE):
            if board[r][c] != EMPTY:
                w = winner_at(board, r, c)
                if w != EMPTY:
                    return w
    return EMPTY


def is_game_over(board) -> bool:
    return winner(board) != EMPTY or is_full(board)
