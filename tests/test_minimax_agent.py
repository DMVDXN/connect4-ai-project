import numpy as np
import pytest

from agents.minimax_agent import (
    WIN_SCORE,
    MinimaxAgent,
    center_first_moves,
    evaluate_board,
)
from agents.base_agent import Agent
from environment import Connect4State, apply_move, initial_board, legal_moves


def state_for(board, player):
    """Wrap a raw board as the GameState the tournament passes to agents."""
    return Connect4State(board, current_player=player)


def play(moves):
    """Build a board from explicit (column, player) moves."""
    board = initial_board()
    for column, player in moves:
        board = apply_move(board, column, player)
    return board


def test_minimax_selects_immediate_winning_move():
    board = play([(0, 1), (6, -1), (1, 1), (6, -1), (2, 1)])

    agent = MinimaxAgent(depth=2)
    assert agent.select_action(state_for(board, 1)) == 3


def test_minimax_blocks_immediate_loss():
    board = play([(0, -1), (6, 1), (1, -1), (6, 1), (2, -1)])

    assert MinimaxAgent(depth=2).select_action(state_for(board, 1)) == 3


def test_minimax_actions_are_legal_and_center_ordering_is_used():
    board = initial_board()
    agent = MinimaxAgent(depth=1)

    action = agent.select_action(state_for(board, 1))

    assert action in legal_moves(board)
    assert center_first_moves(board) == [3, 2, 4, 1, 5, 0, 6]
    assert agent.last_nodes_searched == 8  # root plus seven one-ply children


def test_terminal_scores_override_heuristic_scores():
    winning_board = play(
        [(0, 1), (6, -1), (1, 1), (6, -1), (2, 1), (5, -1), (3, 1)]
    )

    assert evaluate_board(winning_board, 1) == WIN_SCORE
    assert evaluate_board(winning_board, -1) == -WIN_SCORE


def test_minimax_rejects_terminal_board():
    board = play([(0, 1), (1, -1), (0, 1), (1, -1), (0, 1), (1, -1), (0, 1)])

    with pytest.raises(ValueError, match="terminal"):
        MinimaxAgent().select_action(state_for(board, 1))


def test_depth_is_configurable_and_depth_six_is_default():
    assert MinimaxAgent().depth == 6
    assert MinimaxAgent(depth=3).depth == 3
    with pytest.raises(ValueError):
        MinimaxAgent(depth=0)


def test_alpha_beta_search_visits_no_more_nodes_and_prunes():
    board = play([(3, 1), (2, -1), (3, 1), (4, -1)])
    plain = MinimaxAgent(depth=4, use_alpha_beta=False)
    pruned = MinimaxAgent(depth=4, use_alpha_beta=True)

    plain.select_action(state_for(board, 1))
    pruned.select_action(state_for(board, 1))

    assert pruned.last_nodes_searched <= plain.last_nodes_searched
    assert pruned.last_prunes > 0


def test_minimax_does_not_modify_input_board():
    board = play([(3, 1), (2, -1)])
    original = board.copy()

    MinimaxAgent(depth=2).select_action(state_for(board, 1))

    np.testing.assert_array_equal(board, original)

