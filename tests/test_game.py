"""博弈算法单元测试：规则、评估、搜索。"""

from __future__ import annotations

from common.models import BLACK, EMPTY, Move, WHITE
from game_ai.evaluation import evaluate
from game_ai.rules import (
    apply_move,
    empty_board,
    is_full,
    is_valid_move,
    legal_moves,
    winner,
)
from game_ai.search import Engine, choose_move


def make_board(black=(), white=()):
    b = empty_board()
    for r, c in black:
        b = apply_move(b, Move(r, c), BLACK)
    for r, c in white:
        b = apply_move(b, Move(r, c), WHITE)
    return b


# ---- 规则 ----

def test_winner_horizontal():
    b = make_board(black=[(7, 3), (7, 4), (7, 5), (7, 6), (7, 7)])
    assert winner(b) == BLACK


def test_winner_vertical():
    b = make_board(white=[(3, 9), (4, 9), (5, 9), (6, 9), (7, 9)])
    assert winner(b) == WHITE


def test_winner_main_diagonal():
    b = make_board(black=[(3, 3), (4, 4), (5, 5), (6, 6), (7, 7)])
    assert winner(b) == BLACK


def test_winner_anti_diagonal():
    b = make_board(white=[(3, 7), (4, 6), (5, 5), (6, 4), (7, 3)])
    assert winner(b) == WHITE


def test_no_winner():
    b = make_board(black=[(7, 7), (8, 8)], white=[(7, 8), (8, 7)])
    assert winner(b) == EMPTY


def test_overline_counts_as_win():
    # 自由规则下超过五连也算胜
    b = make_board(black=[(7, 3), (7, 4), (7, 5), (7, 6), (7, 7), (7, 8)])
    assert winner(b) == BLACK


def test_is_valid_move():
    b = make_board(black=[(7, 7)])
    assert is_valid_move(b, Move(7, 8))
    assert not is_valid_move(b, Move(7, 7))
    assert not is_valid_move(b, Move(-1, 0))
    assert not is_valid_move(b, Move(15, 0))


def test_legal_moves_empty_board():
    assert len(list(legal_moves(empty_board()))) == 225


def test_apply_move_does_not_mutate():
    b = empty_board()
    b2 = apply_move(b, Move(7, 7), BLACK)
    assert b[7][7] == EMPTY
    assert b2[7][7] == BLACK


def test_is_full():
    b = empty_board()
    assert not is_full(b)
    full = [[WHITE if (r + c) % 2 else BLACK for c in range(15)] for r in range(15)]
    assert is_full(full)


# ---- 评估 ----

def test_evaluate_empty_is_zero():
    assert evaluate(empty_board(), BLACK) == 0


def test_evaluate_detects_live_four():
    b = make_board(black=[(7, 3), (7, 4), (7, 5), (7, 6)])
    assert evaluate(b, BLACK) >= 100_000


def test_evaluate_symmetric_opponents():
    # 双方对称局面，评估互为相反数
    b = make_board(black=[(7, 7)], white=[(7, 8)])
    assert evaluate(b, BLACK) == -evaluate(b, WHITE)


def test_evaluate_detects_jump_four():
    # X X _ X X：跳冲四，评估应识别为高分但非必胜
    b = make_board(black=[(7, 3), (7, 4), (7, 6), (7, 7)])
    assert evaluate(b, BLACK) >= 100_000


def test_evaluate_jump_four_is_rush_not_win():
    # 跳冲四（可被堵）不应被当成成五/活四的必胜量级
    b = make_board(black=[(7, 3), (7, 4), (7, 6), (7, 7)])
    assert evaluate(b, BLACK) < 1_000_000


def test_evaluate_detects_jump_three():
    # X X _ X：跳活三
    b = make_board(black=[(7, 4), (7, 5), (7, 7)])
    assert evaluate(b, BLACK) >= 1_000


# ---- 搜索 ----

def test_choose_move_takes_immediate_win():
    b = make_board(black=[(7, 3), (7, 4), (7, 5), (7, 6)])
    mv = choose_move(b, BLACK)
    assert mv in (Move(7, 2), Move(7, 7))
    assert winner(apply_move(b, mv, BLACK)) == BLACK


def test_choose_move_blocks_opponent_win():
    # 白棋有活四，黑棋必须先挡
    b = make_board(white=[(7, 3), (7, 4), (7, 5), (7, 6)])
    mv = choose_move(b, BLACK)
    assert mv in (Move(7, 2), Move(7, 7))


def test_choose_move_finds_jump_four_win():
    # X X _ X X：黑应下在空位 (7,5) 成五
    b = make_board(black=[(7, 3), (7, 4), (7, 6), (7, 7)])
    mv = choose_move(b, BLACK)
    assert mv == Move(7, 5)
    assert winner(apply_move(b, mv, BLACK)) == BLACK


def test_choose_move_blocks_open_three():
    # 白活三 _XXX_，黑应堵住一端，避免白做冲四
    b = make_board(white=[(7, 5), (7, 6), (7, 7)])
    mv = choose_move(b, BLACK, time_limit=1.0, max_depth=8)
    assert mv in (Move(7, 4), Move(7, 8))


def test_choose_move_empty_board_center():
    assert choose_move(empty_board(), BLACK) == Move(7, 7)


def test_choose_move_full_board_none():
    full = [[WHITE if (r + c) % 2 else BLACK for c in range(15)] for r in range(15)]
    assert choose_move(full, BLACK) is None


def test_choose_move_finished_board_none():
    b = make_board(black=[(7, 3), (7, 4), (7, 5), (7, 6), (7, 7)])
    assert choose_move(b, BLACK) is None


def test_choose_move_never_returns_occupied():
    b = make_board(
        black=[(7, 7), (7, 8), (8, 7)],
        white=[(6, 6), (6, 7), (6, 8)],
    )
    engine = Engine(time_limit=1.0, max_depth=4)
    mv = engine.choose_move(b, BLACK)
    assert mv is not None
    assert b[mv.row][mv.col] == EMPTY
