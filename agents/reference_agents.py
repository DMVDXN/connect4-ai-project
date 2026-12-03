"""Random and heuristic reference agents for Connect Four.

These agents intentionally use the shared functions in :mod:`environment`
instead of maintaining a second implementation of Connect Four rules.  Both
agents subclass the common :class:`agents.base_agent.Agent` and implement
``select_action(state) -> int``, so the tournament code can run them like any
other agent.  Each agent also exposes ``choose_move(board, player)`` for
callers that work directly with raw NumPy boards (tests, rollouts).
"""

from __future__ import annotations

import numpy as np

from agents.base_agent import Agent, GameState
from environment import (
    COLS,
    apply_move,
    has_won,
    is_terminal,
    legal_moves,
    switch_player,
)


class RandomAgent(Agent):
    """Select a legal column uniformly at random.

    Args:
        seed: Optional seed for reproducible independent random streams.
        name: Optional label for tournament results.

    A NumPy ``Generator`` is kept on the agent so repeated calls advance the
    stream naturally, while two agents created with the same seed produce the
    same action sequence.
    """

    def __init__(self, seed: int | None = None, name: str | None = None):
        super().__init__(seed=seed, name=name)

    def select_action(self, state: GameState) -> int:
        """Return one legal action for the player to move in *state*."""

        return self.choose_move(state.board, state.current_player)

    def choose_move(self, board: np.ndarray, player: int) -> int:
        """Return one legal action chosen uniformly from a raw board."""

        moves = _available_actions(board, player)
        return int(self.rng.choice(moves))


class RuleBasedAgent(Agent):
    """Play immediate tactics first, then choose the most central column.

    Priority order:

    1. win immediately if a move creates four pieces;
    2. block the opponent's immediate winning move;
    3. choose the legal column closest to the center;
    4. break equal-distance ties toward the lower column index.

    This is a shallow heuristic, not a minimax search: it looks one move ahead
    for wins and blocks, then uses a positional preference.
    """

    def __init__(self, seed: int | None = None, name: str | None = None):
        super().__init__(seed=seed, name=name)

    def select_action(self, state: GameState) -> int:
        """Return the highest-priority legal action for the player to move."""

        return self.choose_move(state.board, state.current_player)

    def choose_move(self, board: np.ndarray, player: int) -> int:
        """Return the highest-priority legal action for *player*.

        Hypothetical boards are created with ``apply_move``.  Since that
        shared transition function copies its input, checking candidates never
        changes the board supplied by the caller.
        """

        moves = _available_actions(board, player)

        # Priority 1: finish a four-in-a-row if one move can do so.
        for column in moves:
            child = apply_move(board, column, player)
            if has_won(child, player):
                return column

        # Priority 2: prevent the opponent from finishing on their next move.
        opponent = switch_player(player)
        for column in moves:
            opponent_child = apply_move(board, column, opponent)
            if has_won(opponent_child, opponent):
                return column

        # Priority 3: center columns create more horizontal/diagonal options.
        center = COLS // 2
        return min(moves, key=lambda column: (abs(column - center), column))


def _available_actions(board: np.ndarray, player: int) -> list[int]:
    """Validate a decision state and return its legal actions.

    Keeping this small guard shared by both agents makes terminal-state
    behavior consistent: neither policy invents an action after a win or draw.
    """

    if is_terminal(board):
        raise ValueError("cannot select an action from a terminal board")

    # ``legal_moves`` also validates the board representation, and
    # ``apply_move``/``has_won`` validate the player when tactical checks run.
    moves = legal_moves(board)
    if not moves:  # Defensive: a full board is terminal, but keep the contract explicit.
        raise ValueError("cannot select an action when no legal moves remain")
    # Validate player even for a random agent, which otherwise would not use it.
    if player not in (-1, 1):
        raise ValueError(f"player must be 1 or -1, got {player!r}")
    return moves

