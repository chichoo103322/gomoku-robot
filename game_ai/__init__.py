"""B 的五子棋规则及搜索模块，实现 common.interfaces.GameEngine。"""

from .evaluation import evaluate, evaluate_player
from .rules import (
    apply_move,
    empty_board,
    in_bounds,
    is_empty,
    is_full,
    is_game_over,
    is_valid_move,
    legal_moves,
    winner,
    winner_at,
)
from .search import Engine, choose_move

__all__ = [
    "apply_move",
    "empty_board",
    "in_bounds",
    "is_empty",
    "is_full",
    "is_game_over",
    "is_valid_move",
    "legal_moves",
    "winner",
    "winner_at",
    "evaluate",
    "evaluate_player",
    "Engine",
    "choose_move",
]
