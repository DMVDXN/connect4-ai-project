"""
Throwaway stand-in Connect Four board for testing MCTS.

Implements the GameState interface from mcts_skeleton.py:
  copy, legal_moves, play, is_terminal, winner, to_play.
Swap in Role 1's real implementation once it exists; your tests should
still pass if both follow the same interface.

Conventions:
  - Players are 1 and 2; player 1 moves first.
  - board[0] is the BOTTOM row; columns are 0..6.
  - winner() returns 1 or 2, or None (draw or game still going).
"""

ROWS, COLS = 6, 7


class Connect4State:
    def __init__(self):
        self.board = [[0] * COLS for _ in range(ROWS)]
        self.player = 1
        self._winner = None
        self.moves_played = 0

    def copy(self) -> "Connect4State":
        new = Connect4State.__new__(Connect4State)
        new.board = [row[:] for row in self.board]
        new.player = self.player
        new._winner = self._winner
        new.moves_played = self.moves_played
        return new

    def legal_moves(self):
        if self.is_terminal():
            return []
        return [c for c in range(COLS) if self.board[ROWS - 1][c] == 0]

    def play(self, move: int) -> None:
        if move not in self.legal_moves():
            raise ValueError(f"Illegal move {move}\n{self}")
        for r in range(ROWS):
            if self.board[r][move] == 0:
                self.board[r][move] = self.player
                break
        self.moves_played += 1
        if self._makes_four(r, move):
            self._winner = self.player
        self.player = 3 - self.player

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

    def is_terminal(self) -> bool:
        return self._winner is not None or self.moves_played == ROWS * COLS

    def winner(self):
        return self._winner

    def to_play(self) -> int:
        return self.player

    def __str__(self) -> str:
        symbols = {0: ".", 1: "X", 2: "O"}
        rows = [" ".join(symbols[v] for v in self.board[r]) for r in reversed(range(ROWS))]
        return "\n".join(rows) + "\n0 1 2 3 4 5 6"


def state_from_moves(moves) -> Connect4State:
    """Build a position by playing a list of columns from the empty board."""
    s = Connect4State()
    for m in moves:
        s.play(m)
    return s
