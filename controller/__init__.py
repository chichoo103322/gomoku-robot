"""对弈主控与状态机（B 负责）。"""

from .game_controller import GameConfig, GameController, load_config
from .state_machine import State, StateMachine

__all__ = ["GameConfig", "GameController", "load_config", "State", "StateMachine"]
