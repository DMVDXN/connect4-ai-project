import numpy as np
import pytest

from agents.reference_agents import RandomAgent, RuleBasedAgent
from environment import apply_move, initial_board, legal_moves


def play(moves):
    """Build a board from explicit (column, player) moves."""
    board = initial_board()
    for column, player in moves:
        board = apply_move(board, column, player)
    return board


def test_random_agent_selects_only_legal_moves():
    board = initial_board()
    for player in (1, -1, 1, -1, 1, -1):
        board = apply_move(board, 0, player)

    agent = RandomAgent(seed=7)
    selected = {agent.select_action(board, 1) for _ in range(100)}

    assert selected <= set(legal_moves(board))
    assert 0 not in selected


def test_random_agent_seed_is_reproducible():
    board = initial_board()
    first = RandomAgent(seed=557)
    second = RandomAgent(seed=557)

    first_actions = [first.select_action(board, 1) for _ in range(12)]
    second_actions = [second.select_action(board, 1) for _ in range(12)]

    assert first_actions == second_actions


def test_rule_agent_takes_immediate_winning_move():
    # Player 1 has three horizontal pieces in columns 0, 1, and 2.
    board = play([(0, 1), (6, -1), (1, 1), (6, -1), (2, 1)])

    assert RuleBasedAgent().select_action(board, 1) == 3


def test_rule_agent_blocks_opponent_immediate_win():
    # Player -1 threatens column 3; Player 1 has no immediate win first.
    board = play([(0, -1), (6, 1), (1, -1), (6, 1), (2, -1)])

    assert RuleBasedAgent().select_action(board, 1) == 3


def test_rule_agent_prefers_center_then_nearest_columns():
    agent = RuleBasedAgent()
    assert agent.select_action(initial_board(), 1) == 3

    board = initial_board()
    for player in (1, -1, 1, -1, 1, -1):
        board = apply_move(board, 3, player)
    assert agent.select_action(board, 1) == 2


@pytest.mark.parametrize("agent", [RandomAgent(seed=1), RuleBasedAgent()])
def test_both_agents_reject_terminal_boards(agent):
    board = play([(0, 1), (1, -1), (0, 1), (1, -1), (0, 1), (1, -1), (0, 1)])

    with pytest.raises(ValueError, match="terminal"):
        agent.select_action(board, 1)


def test_both_agents_leave_input_board_unchanged():
    board = play([(3, 1), (2, -1)])
    original = board.copy()

    RandomAgent(seed=1).select_action(board, 1)
    RuleBasedAgent().select_action(board, 1)

    np.testing.assert_array_equal(board, original)

