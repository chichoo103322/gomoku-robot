"""命令行界面：棋盘显示与人工输入（第一版）。"""

from __future__ import annotations

from common.models import BLACK, Move, WHITE
from game_ai.rules import in_bounds, is_empty


def render_board(board, last_move=None) -> str:
    """返回 15x15 棋盘的 ASCII 文本。X=黑，O=白，.=空。"""
    top = "     " + " ".join(f"{c:>2}" for c in range(15))
    lines = [top]
    for r in range(15):
        cells = []
        for c in range(15):
            v = board[r][c]
            if last_move and (last_move.row, last_move.col) == (r, c):
                ch = "X" if v == BLACK else "O" if v == WHITE else "."
                cell = f"[{ch}]"
            else:
                cell = " X " if v == BLACK else " O " if v == WHITE else " . "
            cells.append(cell)
        lines.append(f"{r:>3}  " + "".join(cells))
    return "\n".join(lines)


class ConsoleUI:
    """终端交互：渲染棋盘、读取落子、暂停确认。"""

    def __init__(self, input_fn=None):
        self.input_fn = input_fn or input

    def render(self, board, last_move=None):
        print(render_board(board, last_move))

    def message(self, msg: str):
        print(msg)

    def get_move(self, board, player: int) -> Move:
        self.render(board)
        name = "黑棋" if player == BLACK else "白棋"
        while True:
            raw = self.input_fn(f"请输入{name}落子坐标 (行 列，0-14): ").strip()
            parts = raw.split()
            if len(parts) != 2 or not all(p.lstrip("-").isdigit() for p in parts):
                print("格式错误，请输入两个 0-14 的整数，例如: 7 7")
                continue
            r, c = int(parts[0]), int(parts[1])
            if not in_bounds(r, c):
                print("越界，行列需在 0-14 之间")
                continue
            if not is_empty(board, r, c):
                print("该位置已有棋子")
                continue
            return Move(r, c)

    def ask_resume(self, reason: str) -> bool:
        ans = self.input_fn(f"{reason}\n是否恢复继续？(y/n): ").strip().lower()
        return ans in ("y", "yes")
