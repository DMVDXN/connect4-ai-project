"""Shared opening positions for evaluation.

Every tournament and head-to-head experiment starts its games from the same
set of openings so that results are comparable across agents and budgets.
An opening is a short sequence of random legal moves played from the empty
board. Openings are generated from a fixed seed, so every teammate gets the
same list.
"""

from __future__ import annotations

import numpy as np

from environment import Connect4State, state_from_moves

NUM_OPENINGS = 25
MOVES_PER_OPENING = 4
DEFAULT_SEED = 557

Opening = tuple[int, ...]


def generate_openings(
    num_openings: int = NUM_OPENINGS,
    moves_per_opening: int = MOVES_PER_OPENING,
    seed: int = DEFAULT_SEED,
) -> list[Opening]:
    """Return `num_openings` distinct openings of random legal moves.

    Each opening is a tuple of column indices played alternately from the
    empty board, starting with player 1. Duplicates and positions that are
    already over are skipped, so every opening is a distinct, playable state.
    The result depends only on the arguments.
    """
    if num_openings < 1:
        raise ValueError("num_openings must be positive")
    if moves_per_opening < 0:
        raise ValueError("moves_per_opening must be non-negative")

    rng = np.random.default_rng(seed)
    openings: list[Opening] = []
    seen: set[Opening] = set()
    attempts = 0
    max_attempts = num_openings * 1000

    while len(openings) < num_openings:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError(
                f"could only find {len(openings)} distinct openings of "
                f"{moves_per_opening} moves"
            )

        state = Connect4State()
        moves: list[int] = []
        for _ in range(moves_per_opening):
            if state.is_terminal():
                break
            action = int(rng.choice(state.legal_actions()))
            moves.append(action)
            state = state.apply_action(action)

        opening = tuple(moves)
        if state.is_terminal() or opening in seen:
            continue
        seen.add(opening)
        openings.append(opening)

    return openings


def opening_state(opening: Opening) -> Connect4State:
    """Return the game state reached by playing `opening` from the empty board."""
    return state_from_moves(list(opening))
