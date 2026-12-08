"""本地可视对弈，复用 game_ai 的规则与搜索。"""

from concurrent.futures import ThreadPoolExecutor
import sys
import tkinter as tk
from tkinter import ttk

from common.models import BLACK, BOARD_SIZE, EMPTY, Move, WHITE
from game_ai.rules import apply_move, empty_board, is_empty, is_full, winner_at
from game_ai.search import Engine

PAPER = "#f5f0e6"
INK = "#25362d"
MUTED = "#526258"
ACCENT = "#2d6549"
BOARD = "#e6bb77"
GRID = "#744c2c"
STAR_POINTS = ((3, 3), (3, 11), (7, 7), (11, 3), (11, 11))


class GomokuWindow:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("五子棋 · B 的博弈试玩")
        root.configure(bg=PAPER)
        root.geometry("990x780")
        root.minsize(650, 520)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.pending = None
        self.poll_job = None
        self.target = None
        self.keyboard_cell = Move(7, 7)

        header = tk.Frame(root, background=PAPER)
        header.pack(fill="x", padx=28, pady=(22, 14))
        self.label(header, "五子棋", 29, bold=True).pack(side="left")
        self.label(header, "你执黑先手  /  B 的程序执白", 13, color=MUTED).pack(
            side="left", padx=(20, 0), pady=(8, 0)
        )
        tk.Frame(root, background="#cfc7b7", height=1).pack(fill="x", padx=28)

        body = tk.Frame(root, background=PAPER)
        body.pack(fill="both", expand=True, padx=28, pady=(18, 22))

        sidebar = tk.Frame(body, background=PAPER, width=180)
        sidebar.pack(side="right", fill="y", padx=(26, 0))
        sidebar.pack_propagate(False)
        self.status = self.label(sidebar, "", 22, bold=True)
        self.status.pack(fill="x", pady=(16, 5))
        self.detail = self.label(sidebar, "", 13, color=MUTED, wraplength=175)
        self.detail.pack(fill="x")
        ttk.Button(sidebar, text="重新开局", command=self.reset).pack(anchor="w", pady=(20, 22))
        tk.Frame(sidebar, background="#cfc7b7", height=1).pack(fill="x", pady=(0, 13))
        self.last_label = self.label(sidebar, "", 13, color=MUTED, wraplength=175)
        self.last_label.pack(fill="x")
        self.label(sidebar, "方向键移动，回车落子", 11, color=MUTED).pack(
            side="bottom", anchor="w"
        )

        self.canvas = tk.Canvas(
            body, bg=PAPER, highlightthickness=1, highlightbackground=PAPER,
            highlightcolor=ACCENT, takefocus=True, cursor="crosshair",
        )
        self.canvas.pack(side="left", fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda event: self.draw())
        self.canvas.bind("<Motion>", self.preview)
        self.canvas.bind("<Leave>", self.clear_preview)
        self.canvas.bind("<Button-1>", self.click)
        for key, offsets in {"Left": (0, -1), "Right": (0, 1), "Up": (-1, 0), "Down": (1, 0)}.items():
            self.canvas.bind(f"<{key}>", lambda event, shift=offsets: self.move_focus(*shift))
        self.canvas.bind("<Return>", lambda event: self.play(self.keyboard_cell))
        self.canvas.bind("<space>", lambda event: self.play(self.keyboard_cell))
        self.reset()

    @staticmethod
    def label(parent, text, size, *, bold=False, color=INK, **kwargs):
        weight = "bold" if bold else "normal"
        return tk.Label(
            parent, text=text, font=("PingFang SC", size, weight), fg=color,
            bg=PAPER, anchor="w", justify="left", **kwargs,
        )

    def reset(self):
        if self.pending is not None:
            self.pending.cancel()
            self.pending = None
        if self.poll_job is not None:
            self.root.after_cancel(self.poll_job)
            self.poll_job = None
        self.board = empty_board()
        self.last_move = None
        self.target = None
        self.keyboard_cell = Move(7, 7)
        self.finished = False
        self.status.config(text="轮到你")
        self.detail.config(text="点击交叉点落子，连成五子即胜。")
        self.last_label.config(text="最近落子  —")
        self.canvas.focus_set()
        self.draw()

    def layout(self):
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()
        scale = max(0.01, min((canvas_width - 42) / 314, (canvas_height - 40) / 326))
        left = (canvas_width - 314 * scale) / 2 + 7
        top = (canvas_height - 326 * scale) / 2 + 7
        return left, top, scale

    def draw(self):
        canvas = self.canvas
        canvas.delete("all")
        left, top, scale = self.layout()
        x0, y0 = left + 17 * scale, top + 16 * scale
        x_step, y_step = 20 * scale, 21 * scale
        canvas.create_rectangle(left, top, left + 314 * scale, top + 326 * scale,
                                fill=BOARD, outline="#9f703e", width=1)
        for i in range(BOARD_SIZE):
            x, y = x0 + i * x_step, y0 + i * y_step
            boundary = 2 if i in (0, BOARD_SIZE - 1) else 1
            canvas.create_line(x0, y, x0 + 14 * x_step, y, fill=GRID, width=boundary)
            canvas.create_line(x, y0, x, y0 + 14 * y_step, fill=GRID, width=boundary)
            canvas.create_text(x, top - 10, text=i, fill=MUTED, font=("Menlo", 9))
            canvas.create_text(left - 12, y, text=i, fill=MUTED, font=("Menlo", 9))

        for row, col in STAR_POINTS:
            self.circle(x0 + col * x_step, y0 + row * y_step, 2.0 * scale, fill=GRID, outline="")

        for row, cells in enumerate(self.board):
            for col, color in enumerate(cells):
                if color == EMPTY:
                    continue
                x, y = x0 + col * x_step, y0 + row * y_step
                fill, outline = ("#202522", "#151815") if color == BLACK else ("#fff9e9", "#887967")
                self.circle(x, y, 8.3 * scale, fill=fill, outline=outline, width=1)
                if self.last_move == Move(row, col):
                    marker = "#f4be62" if color == BLACK else "#985218"
                    self.circle(x, y, 2.7 * scale, fill=marker, outline="")

        if self.target is not None and self.pending is None and not self.finished:
            row, col = self.target.row, self.target.col
            radius = 6.5 * scale
            x, y = x0 + col * x_step, y0 + row * y_step
            self.circle(x, y, radius, outline=ACCENT, width=2)

    def circle(self, x, y, radius, **style):
        self.canvas.create_oval(x - radius, y - radius, x + radius, y + radius, **style)

    def nearest(self, event):
        left, top, scale = self.layout()
        col = round((event.x - left - 17 * scale) / (20 * scale))
        row = round((event.y - top - 16 * scale) / (21 * scale))
        if 0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE:
            return Move(row, col)
        return None

    def preview(self, event):
        move = self.nearest(event)
        target = move if move and is_empty(self.board, move.row, move.col) else None
        if target != self.target:
            self.target = target
            self.draw()

    def clear_preview(self, event):
        self.target = None
        self.draw()

    def click(self, event):
        self.canvas.focus_set()
        move = self.nearest(event)
        if move is not None:
            self.keyboard_cell = move
            self.play(move)

    def move_focus(self, rows, cols):
        row = max(0, min(BOARD_SIZE - 1, self.keyboard_cell.row + rows))
        col = max(0, min(BOARD_SIZE - 1, self.keyboard_cell.col + cols))
        self.keyboard_cell = self.target = Move(row, col)
        self.draw()
        return "break"

    def play(self, move):
        if self.finished or self.pending is not None:
            return
        if not is_empty(self.board, move.row, move.col):
            self.detail.config(text="这个位置已有棋子，请选一个空点。")
            return
        if self.commit(move, BLACK):
            return

        self.status.config(text="白棋思考中")
        self.detail.config(text="B 的程序正在搜索下一手。")
        snapshot = [row[:] for row in self.board]
        self.pending = self.executor.submit(Engine().choose_move, snapshot, WHITE)
        self.poll_job = self.root.after(32, self.show_reply)

    def commit(self, move, color):
        self.board = apply_move(self.board, move, color)
        self.last_move = move
        self.target = None
        player = "黑棋" if color == BLACK else "白棋"
        self.last_label.config(text=f"最近落子  {player}\n第 {move.row} 行 · 第 {move.col} 列")
        self.draw()
        if winner_at(self.board, move.row, move.col) == color:
            self.finish("你赢了" if color == BLACK else "白棋获胜", f"{player}连成五子。")
        elif is_full(self.board):
            self.finish("平局", "棋盘已满。")
        return self.finished

    def show_reply(self):
        if not self.pending.done():
            self.poll_job = self.root.after(32, self.show_reply)
            return
        future, self.pending, self.poll_job = self.pending, None, None
        try:
            move = future.result()
        except Exception as error:
            print(f"博弈计算失败：{error}", file=sys.stderr)
            self.finish("计算失败", "点击重新开局再试。")
            return
        if move is None or not is_empty(self.board, move.row, move.col):
            self.finish("本局已停止", "引擎未返回合法落点，可以重新开局。")
            return
        if not self.commit(move, WHITE):
            self.status.config(text="轮到你")
            self.detail.config(text="点击空交叉点落子。")

    def finish(self, title, detail):
        self.finished = True
        self.status.config(text=title)
        self.detail.config(text=detail)

    def close(self):
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    GomokuWindow(root)
    root.mainloop()
