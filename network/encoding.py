"""Board encoding for the policy/value network (Role 1, shared interface #3).

The network always sees the board from the point of view of the player to
move, so one set of weights can play either side:

    plane 0: 1.0 where the player to move has a piece, else 0.0
    plane 1: 1.0 where the opponent has a piece, else 0.0
    plane 2: all 1.0 (a constant plane, so convolutions can tell real empty
             cells apart from the zero padding outside the board)

Row 0 is the top of the board, matching ``environment.py``. Whose turn it is
can still be recovered from the piece counts, so nothing about move parity is
lost by switching to the mover's perspective.

The legal-move mask is the shared ``legal_move_mask`` from ``environment.py``:
a length-7 array that is 1 for columns that are not full (converted to bool
here for PyTorch).
"""

from __future__ import annotations

import numpy as np

from environment import COLS, ROWS, legal_move_mask

# Three 6x7 "images" stacked together: (planes, rows, columns).
NUM_PLANES = 3
INPUT_SHAPE = (NUM_PLANES, ROWS, COLS)


def encode_board(board: np.ndarray, player: int) -> np.ndarray:
    """Return a ``(3, 6, 7)`` float32 array from ``player``'s point of view.

    Args:
        board: Canonical ``(6, 7)`` board with cells ``0``, ``1`` and ``-1``.
        player: The player to move, ``1`` or ``-1``.
    """

    # Catch mistakes early: only the two real players and a 6x7 board are valid.
    if player not in (1, -1):
        raise ValueError(f"player must be 1 or -1, got {player!r}")
    board = np.asarray(board)
    if board.shape != (ROWS, COLS):
        raise ValueError(f"board must have shape {(ROWS, COLS)}, got {board.shape}")

    # Start with an empty (3, 6, 7) array of floats; PyTorch works in float32.
    planes = np.empty(INPUT_SHAPE, dtype=np.float32)

    # Plane 0: 1 wherever the player to move has a piece. "board == player"
    # gives True/False per cell, which NumPy stores as 1.0/0.0 here.
    planes[0] = board == player

    # Plane 1: 1 wherever the opponent has a piece. The opponent is always
    # -player because players are 1 and -1.
    planes[1] = board == -player

    # Plane 2: all ones. Convolutions pad the edges with zeros, so this plane
    # is how the network can tell "empty cell on the board" from "off the board".
    planes[2] = 1.0
    return planes


def encode_state(state) -> np.ndarray:
    """Encode a ``Connect4State`` (or any state with ``board``/``current_player``)."""

    # A state already knows whose turn it is, so we just pass both pieces along.
    return encode_board(state.board, state.current_player)


def encode_states(states) -> np.ndarray:
    """Stack several states into an ``(N, 3, 6, 7)`` batch."""

    # Encode each state, then stack them so the network can process them all
    # at once (one "batch"), which is much faster than one at a time.
    return np.stack([encode_state(state) for state in states])


def state_mask(state) -> np.ndarray:
    """Legal-move mask (length 7, bool) for a state."""

    # The shared environment returns 1/0; PyTorch's masking needs True/False.
    return legal_move_mask(state.board).astype(bool)


def mask_from_planes(planes: np.ndarray) -> np.ndarray:
    """Recover the legal-move mask from encoded planes.

    A column is legal when its top cell is empty in both piece planes. Works
    on a single ``(3, 6, 7)`` encoding or a batch ``(N, 3, 6, 7)``.
    """

    planes = np.asarray(planes)

    # Take the top row (row 0) of the two piece planes. The "..." keeps any
    # leading batch dimension, so this works for one position or many.
    top_row = planes[..., 0:2, 0, :]  # shape (..., 2, 7)

    # If neither player has a piece in a column's top cell, that column still
    # has room, so it is a legal move.
    return top_row.sum(axis=-2) == 0


def mirror_planes(planes: np.ndarray) -> np.ndarray:
    """Flip encoded planes left-to-right (Connect Four is mirror-symmetric)."""

    # "::-1" on the last axis reverses the columns (column 0 <-> column 6).
    # ascontiguousarray makes a clean copy that PyTorch can read directly.
    return np.ascontiguousarray(np.asarray(planes)[..., ::-1])


def mirror_policy(policy: np.ndarray) -> np.ndarray:
    """Flip a length-7 policy to match ``mirror_planes`` (column c -> 6 - c)."""

    # The move probabilities have to be flipped the same way as the board,
    # otherwise "play column 0" would point at the wrong side after mirroring.
    return np.ascontiguousarray(np.asarray(policy)[..., ::-1])
