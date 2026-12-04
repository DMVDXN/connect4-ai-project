"""Fast, shared Connect Four state functions.

The board is stored top-to-bottom as a ``(6, 7)`` NumPy array.  Empty
cells are ``0``; Player 1 is ``1``; and Player 2 is ``-1``.  Actions are
column indices from ``0`` through ``6``.

The functions in this module are deliberately pure: applying an action
returns a copied board and never changes the board supplied by the caller.
That property is useful in MCTS, where many hypothetical child states are
created from the same parent state.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np


ROWS = 6
COLS = 7
BOARD_SHAPE = (ROWS, COLS)
EMPTY = 0
PLAYER_ONE = 1
PLAYER_TWO = -1
PLAYERS = (PLAYER_ONE, PLAYER_TWO)


def _validate_player(player: int) -> None:
    """Raise ``ValueError`` unless *player* is one of the two players."""

    if player not in PLAYERS:
        raise ValueError(f"player must be 1 or -1, got {player!r}")


def _validate_board(board: np.ndarray) -> None:
    """Validate the shape and cell alphabet of a board."""

    if not isinstance(board, np.ndarray):
        raise TypeError("board must be a NumPy array")
    if board.shape != BOARD_SHAPE:
        raise ValueError(f"board must have shape {BOARD_SHAPE}, got {board.shape}")
    if not np.isin(board, (EMPTY, *PLAYERS)).all():
        raise ValueError("board cells must be 0, 1, or -1")


def initial_board() -> np.ndarray:
    """Return a new empty 6-by-7 Connect Four board.

    Returns:
        A zero-filled ``int8`` array.  Each call creates independent storage.
    """

    return np.zeros(BOARD_SHAPE, dtype=np.int8)


def copy_board(board: np.ndarray) -> np.ndarray:
    """Return an independent, compact copy of *board* without changing it."""

    _validate_board(board)
    return np.array(board, dtype=np.int8, copy=True)


def legal_moves(board: np.ndarray) -> list[int]:
    """Return playable column actions in ascending column order.

    A column is legal precisely when its top cell is empty; gravity ensures
    that a non-full column then has at least one available landing cell.
    """

    _validate_board(board)
    return np.flatnonzero(board[0] == EMPTY).tolist()


def apply_move(board: np.ndarray, column: int, player: int) -> np.ndarray:
    """Drop *player*'s piece in *column* and return the resulting board.

    Rows are stored top-to-bottom, so the landing position is the last empty
    cell in the selected column.  The input board is copied before mutation.

    Raises:
        ValueError: If the player, column, or move is invalid.
    """

    _validate_board(board)
    _validate_player(player)
    if not isinstance(column, (int, np.integer)) or not 0 <= int(column) < COLS:
        raise ValueError(f"column must be an integer from 0 to {COLS - 1}")

    column = int(column)
    empty_rows = np.flatnonzero(board[:, column] == EMPTY)
    if empty_rows.size == 0:
        raise ValueError(f"column {column} is full")

    child = copy_board(board)
    child[empty_rows[-1], column] = player
    return child


def switch_player(player: int) -> int:
    """Return the other player: ``1`` becomes ``-1`` and vice versa."""

    _validate_player(player)
    return -player


def has_won(board: np.ndarray, player: int) -> bool:
    """Return whether *player* has four contiguous pieces in any direction."""

    _validate_board(board)
    _validate_player(player)

    # Checking only starts of four-cell windows avoids allocating many slices.
    for row in reversed(range(ROWS)):
        for col in range(COLS):
            if board[row, col] != player:
                continue
            for row_step, col_step in ((0, 1), (1, 0), (1, 1), (1, -1)):
                end_row = row + 3 * row_step
                end_col = col + 3 * col_step
                if not (0 <= end_row < ROWS and 0 <= end_col < COLS):
                    continue
                if all(
                    board[row + i * row_step, col + i * col_step] == player
                    for i in range(1, 4)
                ):
                    return True
    return False


def winner(board: np.ndarray) -> int:
    """Return the winning player, or ``0`` when there is no winner."""

    _validate_board(board)
    if has_won(board, PLAYER_ONE):
        return PLAYER_ONE
    if has_won(board, PLAYER_TWO):
        return PLAYER_TWO
    return EMPTY


def is_draw(board: np.ndarray) -> bool:
    """Return whether the board is full and has no winner."""

    _validate_board(board)
    return winner(board) == EMPTY and not legal_moves(board)


def is_terminal(board: np.ndarray) -> bool:
    """Return whether play has ended through a win or a draw."""

    _validate_board(board)
    return winner(board) != EMPTY or not legal_moves(board)


def reward(board: np.ndarray, perspective_player: int) -> int:
    """Return the terminal outcome from *perspective_player*'s viewpoint.

    The result is ``1`` for a win, ``-1`` for a loss, and ``0`` for a draw
    or a non-terminal position.  This is the scalar payoff MCTS can back up
    while remembering whose perspective its value estimate uses.
    """

    _validate_player(perspective_player)
    result = winner(board)
    if result == perspective_player:
        return 1
    if result == switch_player(perspective_player):
        return -1
    return 0


def legal_move_mask(board: np.ndarray) -> np.ndarray:
    """Return a length-7 ``int8`` mask with 1 for legal columns."""

    _validate_board(board)
    return (board[0] == EMPTY).astype(np.int8, copy=True)


def to_pettingzoo_observation(board: np.ndarray, player: int) -> dict[str, np.ndarray]:
    """Convert a shared board to PettingZoo's perspective-based observation.

    PettingZoo's two observation planes are ``current player`` and
    ``opponent``.  Thus the same absolute board has different planes when
    observed by Player 1 versus Player 2.
    """

    _validate_board(board)
    _validate_player(player)
    observation = np.stack(
        (board == player, board == switch_player(player)), axis=-1
    ).astype(np.int8)
    return {"observation": observation, "action_mask": legal_move_mask(board)}


def from_pettingzoo_observation(
    observation: Mapping[str, np.ndarray] | np.ndarray, player: int
) -> np.ndarray:
    """Convert a PettingZoo observation (or its planes) to a shared board.

    *observation* may be the full PettingZoo mapping or only its ``(6, 7, 2)``
    observation array.  Plane 0 is interpreted as the observing player and
    plane 1 as the opponent.  The action mask is ignored because it is
    derivable from the board and is checked separately by callers if needed.
    """

    _validate_player(player)
    if isinstance(observation, Mapping):
        try:
            planes = observation["observation"]
        except KeyError as exc:
            raise ValueError("PettingZoo mapping needs an 'observation' key") from exc
    else:
        planes = observation

    planes = np.asarray(planes)
    if planes.shape != (*BOARD_SHAPE, 2):
        raise ValueError(f"observation planes must have shape {(ROWS, COLS, 2)}")
    if not np.isin(planes, (0, 1, False, True)).all():
        raise ValueError("PettingZoo observation planes must be binary")
    if np.any(np.asarray(planes[..., 0], dtype=bool) & np.asarray(planes[..., 1], dtype=bool)):
        raise ValueError("a cell cannot belong to both observation planes")

    return np.where(
        np.asarray(planes[..., 0], dtype=bool),
        player,
        np.where(np.asarray(planes[..., 1], dtype=bool), switch_player(player), EMPTY),
    ).astype(np.int8)


# Small aliases make the intent clear at call sites and preserve common naming.
check_win = has_won
check_winner = winner


class Connect4State:
    """Gameplay state built on the shared board functions.

    This class adapts the functional API above to the ``GameState`` protocol
    used by the MCTS agents. It keeps the canonical representation: an
    ``int8`` NumPy board with empty cells ``0`` and players ``1``/``-1``.
    ``apply_action`` returns a new state, so search branches never mutate one
    another or the state held by the caller.
    """

    def __init__(
        self,
        board: np.ndarray | None = None,
        current_player: int = PLAYER_ONE,
        moves_played: int | None = None,
    ) -> None:
        """Create a state from a board, defaulting to a fresh starting state.

        Args:
            board: Optional canonical ``(6, 7)`` board. It is copied.
            current_player: Player whose turn it is, either ``1`` or ``-1``.
            moves_played: Optional move count. If omitted, occupied cells are
                counted. Normal gameplay should use the default.
        """

        self.board = initial_board() if board is None else copy_board(board)
        _validate_player(current_player)
        if moves_played is None:
            moves_played = int(np.count_nonzero(self.board))
        if not 0 <= moves_played <= ROWS * COLS:
            raise ValueError("moves_played must be between 0 and 42")
        self._player = current_player
        self.moves_played = int(moves_played)
        self._winner = winner(self.board)

    @property
    def current_player(self) -> int:
        """Return the player to move using the shared ``1``/``-1`` encoding."""

        return self._player

    def legal_actions(self) -> list[int]:
        """Return legal column actions, or an empty list after game end."""

        if self.is_terminal():
            return []
        return legal_moves(self.board)

    def apply_action(self, action: int) -> "Connect4State":
        """Return a child state after the current player drops in *action*."""

        if action not in self.legal_actions():
            raise ValueError(f"illegal action {action}\n{self}")

        child_board = apply_move(self.board, action, self._player)
        return Connect4State(
            child_board,
            current_player=switch_player(self._player),
            moves_played=self.moves_played + 1,
        )

    def is_terminal(self) -> bool:
        """Return whether this state contains a win or the board is full."""

        return self._winner != EMPTY or self.moves_played == ROWS * COLS

    def reward(self, player: int) -> float:
        """Return ``+1``, ``-1``, or ``0`` for *player* at this state."""

        return float(reward(self.board, player))

    def winner(self) -> int:
        """Return the winning player, or ``0`` when there is no winner."""

        return self._winner

    def __str__(self) -> str:
        """Render the board with the physical bottom row shown first."""

        symbols = {EMPTY: ".", PLAYER_ONE: "X", PLAYER_TWO: "O"}
        rows = [
            " ".join(symbols[int(cell)] for cell in self.board[row])
            for row in reversed(range(ROWS))
        ]
        return "\n".join(rows) + "\n0 1 2 3 4 5 6"


def state_from_moves(moves: list[int] | tuple[int, ...]) -> Connect4State:
    """Build a state by applying alternating column actions.

    The first move belongs to Player 1. This helper is convenient for tests,
    examples, and deterministic experiment setup.
    """

    state = Connect4State()
    for action in moves:
        state = state.apply_action(action)
    return state

