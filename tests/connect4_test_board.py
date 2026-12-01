"""
Stand-in Connect Four state for testing MCTS before Role 1's shared
GameState class exists.

Implements the GameState protocol from agents/base_agent.py:
  current_player (property), legal_actions(), apply_action(),
  is_terminal(), reward(player).

Conventions (matching the protocol):
  - Players are 0 and 1; player 0 moves first.
  - apply_action() returns a NEW state and never changes the original.
  - board[0] is the BOTTOM row; columns are 0..6.

Replace with Role 1's class once it exists; the tests should still pass.
"""

from __future__ import annotations

ROWS, COLS = 6, 7
EMPTY = -1  # cells hold a player id (0 or 1) or EMPTY


class Connect4State:
    def __init__(self) -> None:
        self.board = [[EMPTY] * COLS for _ in range(ROWS)]
        self._player = 0
        self._winner: int | None = None
        self.moves_played = 0

    @property
    def current_player(self) -> int:
        return self._player

    def legal_actions(self) -> list[int]:
        if self.is_terminal():
            return []
        return [c for c in range(COLS) if self.board[ROWS - 1][c] == EMPTY]

    def apply_action(self, action: int) -> "Connect4State":
        if action not in self.legal_actions():
            raise ValueError(f"Illegal action {action}\n{self}")
        new = self._copy()
        for r in range(ROWS):
            if new.board[r][action] == EMPTY:
                new.board[r][action] = new._player
                break
        new.moves_played += 1
        if new._makes_four(r, action):
            new._winner = new._player
        new._player = 1 - new._player
        return new

    def is_terminal(self) -> bool:
        return self._winner is not None or self.moves_played == ROWS * COLS

    def reward(self, player: int) -> float:
        if self._winner is None:
            return 0.0
        return 1.0 if self._winner == player else -1.0

    def winner(self) -> int | None:
        """Test helper only (not part of the protocol)."""
        return self._winner

    def _copy(self) -> "Connect4State":
        new = Connect4State.__new__(Connect4State)
        new.board = [row[:] for row in self.board]
        new._player = self._player
        new._winner = self._winner
        new.moves_played = self.moves_played
        return new

    def _makes_four(self, r: int, c: int) -> bool:
        p = self.board[r][c]
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            count = 1
            for sign in (1, -1):
                rr, cc = r + sign * dr, c + sign * dc
                while 0 <= rr < ROWS and 0 <= cc < COLS and self.board[rr][cc] == p:
                    count += 1
                    rr += sign * dr
                    cc += sign * dc
            if count >= 4:
                return True
        return False

    def __str__(self) -> str:
        symbols = {EMPTY: ".", 0: "X", 1: "O"}
        rows = [" ".join(symbols[v] for v in self.board[r]) for r in reversed(range(ROWS))]
        return "\n".join(rows) + "\n0 1 2 3 4 5 6"


def state_from_moves(moves) -> Connect4State:
    """Build a position by playing a list of columns from the empty board."""
    s = Connect4State()
    for m in moves:
        s = s.apply_action(m)
    return s
