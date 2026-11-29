"""Common interface that every Connect Four agent implements.

Every agent (random, rule-based, minimax, standard MCTS, Gumbel MCTS) subclasses
`Agent` and implements `select_action(state)`. The evaluation code only ever
calls the methods defined here, so any agent that follows this interface can
be dropped into the round-robin tournament and head-to-head experiments.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Protocol

import numpy as np


class GameState(Protocol):
    """What agents can rely on from a game state.

    The concrete class lives in `environment.py` (Role 1). This protocol lists
    the operations agents use, so search code can be written against it before
    the environment is finished. Columns are numbered 0-6 and players 0 and 1.
    """

    @property
    def current_player(self) -> int:
        """The player (0 or 1) whose turn it is."""
        ...

    def legal_actions(self) -> list[int]:
        """Columns that are not full, in ascending order."""
        ...

    def apply_action(self, action: int) -> GameState:
        """Return a new state with `action` played. Must not modify `self`."""
        ...

    def is_terminal(self) -> bool:
        """True if the game is over (win or draw)."""
        ...

    def reward(self, player: int) -> float:
        """Final outcome for `player`: +1 win, 0 draw, -1 loss.

        Only meaningful when `is_terminal()` is True.
        """
        ...


class Agent(ABC):
    """Base class for all agents.

    Args:
        seed: Seed for this agent's random number generator. Use `self.rng` for
            all randomness (rollouts, tie-breaking, Gumbel noise) so that
            experiments are reproducible.
        name: Label used in tournament results. Defaults to the class name.
    """

    def __init__(self, seed: int | None = None, name: str | None = None) -> None:
        self.rng = np.random.default_rng(seed)
        self.name = name or type(self).__name__

    @abstractmethod
    def select_action(self, state: GameState) -> int:
        """Return the column (0-6) to play in `state`.

        Must return one of `state.legal_actions()` and must not modify `state`.
        """

    def reset(self) -> None:
        """Called before each new game. Override to clear per-game state,
        such as a reused search tree. Does nothing by default."""

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"
