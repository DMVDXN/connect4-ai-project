"""Depth-limited minimax reference agent with alpha-beta pruning.

The search uses the shared Connect Four transition and terminal functions.  A
board is always evaluated from the root player's perspective: maximizing
nodes choose moves for that player, and minimizing nodes choose moves for the
opponent.
"""

from __future__ import annotations

import numpy as np

from agents.base_agent import Agent, GameState
from environment import (
    COLS,
    EMPTY,
    apply_move,
    is_terminal,
    legal_moves,
    switch_player,
    winner,
)


# Terminal scores are intentionally much larger than any nonterminal score.
WIN_SCORE = 1_000_000
CENTER_WEIGHT = 3
TWO_WEIGHT = 10
THREE_WEIGHT = 100


def _score_window(window: np.ndarray, player: int) -> int:
    """Score one four-cell window from *player*'s perspective.

    A window containing both players cannot become a four-in-a-row for either
    player, so it contributes zero.  Otherwise, two or three of the player's
    pieces receive positive weights when the remaining cells are available.
    The opponent's corresponding threats receive negative weights.
    """

    opponent = switch_player(player)
    player_count = int(np.count_nonzero(window == player))
    opponent_count = int(np.count_nonzero(window == opponent))
    empty_count = int(np.count_nonzero(window == EMPTY))

    if player_count and opponent_count:
        return 0
    if player_count == 3 and empty_count == 1:
        return THREE_WEIGHT
    if player_count == 2 and empty_count == 2:
        return TWO_WEIGHT
    if opponent_count == 3 and empty_count == 1:
        return -THREE_WEIGHT
    if opponent_count == 2 and empty_count == 2:
        return -TWO_WEIGHT
    return 0


def evaluate_board(board: np.ndarray, player: int) -> int:
    """Return a heuristic value for *board* from *player*'s perspective.

    Terminal outcomes take priority and return ``+WIN_SCORE`` for a win,
    ``-WIN_SCORE`` for a loss, and ``0`` for a draw.  For nonterminal boards,
    center pieces are worth ``CENTER_WEIGHT`` each, two-in-a-row windows with
    two empty cells are worth ``TWO_WEIGHT``, and three-in-a-row windows with
    one empty cell are worth ``THREE_WEIGHT``.  Opponent patterns subtract the
    corresponding value.
    """

    result = winner(board)
    if result == player:
        return WIN_SCORE
    if result == switch_player(player):
        return -WIN_SCORE
    if not legal_moves(board):
        return 0

    score = CENTER_WEIGHT * int(np.count_nonzero(board[:, COLS // 2] == player))

    # Horizontal windows.
    for row in range(board.shape[0]):
        for col in range(COLS - 3):
            score += _score_window(board[row, col : col + 4], player)

    # Vertical windows.
    for row in range(board.shape[0] - 3):
        for col in range(COLS):
            score += _score_window(board[row : row + 4, col], player)

    # Down-right diagonals.
    for row in range(board.shape[0] - 3):
        for col in range(COLS - 3):
            score += _score_window(
                np.array([board[row + i, col + i] for i in range(4)]), player
            )

    # Down-left diagonals.
    for row in range(board.shape[0] - 3):
        for col in range(3, COLS):
            score += _score_window(
                np.array([board[row + i, col - i] for i in range(4)]), player
            )

    return score


def center_first_moves(board: np.ndarray) -> list[int]:
    """Return legal columns ordered from the center outward.

    The deterministic tie-breaker prefers the lower column index, producing
    ``[3, 2, 4, 1, 5, 0, 6]`` on an empty board.
    """

    return sorted(legal_moves(board), key=lambda column: (abs(column - COLS // 2), column))


class MinimaxAgent(Agent):
    """Choose actions with depth-limited minimax and optional alpha-beta pruning.

    Args:
        depth: Number of plies to search.  One ply means one move by one
            player; the default is six plies, not six complete turns.
        use_alpha_beta: If true, prune branches whose value cannot affect the
            final decision.  Setting false gives a plain minimax baseline.
        seed: Passed to the common ``Agent`` base class.  The search itself is
            deterministic, so the seed does not change which move is chosen.
        name: Optional label for tournament results.

    Attributes:
        last_nodes_searched: Number of board positions visited by the most
            recent search, including the root.
        last_prunes: Number of recursive branches cut by alpha-beta bounds.
    """

    def __init__(
        self,
        depth: int = 6,
        use_alpha_beta: bool = True,
        seed: int | None = None,
        name: str | None = None,
    ):
        super().__init__(seed=seed, name=name)
        if not isinstance(depth, (int, np.integer)) or int(depth) < 1:
            raise ValueError("depth must be a positive integer")
        self.depth = int(depth)
        self.use_alpha_beta = use_alpha_beta
        self.last_nodes_searched = 0
        self.last_prunes = 0

    def select_action(self, state: GameState) -> int:
        """Return the best legal action for the player to move in *state*."""

        return self.choose_move(state.board, state.current_player)

    def choose_move(self, board: np.ndarray, player: int) -> int:
        """Return the best legal action for *player* on a raw board."""

        if is_terminal(board):
            raise ValueError("cannot select an action from a terminal board")

        moves = center_first_moves(board)
        if not moves:
            raise ValueError("cannot select an action when no legal moves remain")

        self.last_nodes_searched = 1
        self.last_prunes = 0
        best_action = moves[0]
        best_value = -np.inf
        alpha = -np.inf
        beta = np.inf

        # Root is always a maximizing node because values are from this
        # agent's perspective. Child nodes therefore minimize after switching.
        for column in moves:
            child = apply_move(board, column, player)
            value = self._minimax(
                child,
                self.depth - 1,
                switch_player(player),
                player,
                alpha,
                beta,
            )
            if value > best_value:
                best_value = value
                best_action = column
            if self.use_alpha_beta:
                alpha = max(alpha, best_value)

        return best_action

    def _minimax(
        self,
        board: np.ndarray,
        depth_remaining: int,
        player_to_move: int,
        root_player: int,
        alpha: float,
        beta: float,
    ) -> int:
        """Recursively return the backed-up value of a child position.

        ``depth_remaining == 0`` is the depth-limited base case.  Terminal
        positions are checked first so a real win/loss always outranks a
        heuristic leaf score, even if the depth limit is reached simultaneously.
        """

        self.last_nodes_searched += 1
        if is_terminal(board) or depth_remaining == 0:
            return evaluate_board(board, root_player)

        moves = center_first_moves(board)
        maximizing = player_to_move == root_player

        if maximizing:
            value = -np.inf
            for column in moves:
                child = apply_move(board, column, player_to_move)
                value = max(
                    value,
                    self._minimax(
                        child,
                        depth_remaining - 1,
                        switch_player(player_to_move),
                        root_player,
                        alpha,
                        beta,
                    ),
                )
                if self.use_alpha_beta:
                    alpha = max(alpha, value)
                    if alpha >= beta:
                        self.last_prunes += 1
                        break
            return int(value)

        value = np.inf
        for column in moves:
            child = apply_move(board, column, player_to_move)
            value = min(
                value,
                self._minimax(
                    child,
                    depth_remaining - 1,
                    switch_player(player_to_move),
                    root_player,
                    alpha,
                    beta,
                ),
            )
            if self.use_alpha_beta:
                beta = min(beta, value)
                if alpha >= beta:
                    self.last_prunes += 1
                    break
        return int(value)

