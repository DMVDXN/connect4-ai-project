import numpy as np
import pytest

from agents.reference_agents import RandomAgent, RuleBasedAgent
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


def test_random_agent_selects_only_legal_moves():
    board = initial_board()
    for player in (1, -1, 1, -1, 1, -1):
        board = apply_move(board, 0, player)

    agent = RandomAgent(seed=7)
    selected = {agent.select_action(state_for(board, 1)) for _ in range(100)}

    assert selected <= set(legal_moves(board))
    assert 0 not in selected


def test_random_agent_seed_is_reproducible():
    board = initial_board()
    first = RandomAgent(seed=557)
    second = RandomAgent(seed=557)

    first_actions = [first.select_action(state_for(board, 1)) for _ in range(12)]
    second_actions = [second.select_action(state_for(board, 1)) for _ in range(12)]

    assert first_actions == second_actions


def test_rule_agent_takes_immediate_winning_move():
    # Player 1 has three horizontal pieces in columns 0, 1, and 2.
    board = play([(0, 1), (6, -1), (1, 1), (6, -1), (2, 1)])

    assert RuleBasedAgent().select_action(state_for(board, 1)) == 3


def test_rule_agent_blocks_opponent_immediate_win():
    # Player -1 threatens column 3; Player 1 has no immediate win first.
    board = play([(0, -1), (6, 1), (1, -1), (6, 1), (2, -1)])

    assert RuleBasedAgent().select_action(state_for(board, 1)) == 3


def test_rule_agent_prefers_center_then_nearest_columns():
    agent = RuleBasedAgent()
    assert agent.select_action(state_for(initial_board(), 1)) == 3

    board = initial_board()
    for player in (1, -1, 1, -1, 1, -1):
        board = apply_move(board, 3, player)
    assert agent.select_action(state_for(board, 1)) == 2


@pytest.mark.parametrize("agent", [RandomAgent(seed=1), RuleBasedAgent()])
def test_both_agents_reject_terminal_boards(agent):
    board = play([(0, 1), (1, -1), (0, 1), (1, -1), (0, 1), (1, -1), (0, 1)])

    with pytest.raises(ValueError, match="terminal"):
        agent.select_action(state_for(board, 1))


def test_both_agents_leave_input_board_unchanged():
    board = play([(3, 1), (2, -1)])
    original = board.copy()

    RandomAgent(seed=1).select_action(state_for(board, 1))
    RuleBasedAgent().select_action(state_for(board, 1))

    np.testing.assert_array_equal(board, original)



# ---------------------------------------------------------------------------
# Common agent interface (agents/base_agent.py)
# ---------------------------------------------------------------------------
from agents.minimax_agent import MinimaxAgent  # noqa: E402
from environment import state_from_moves  # noqa: E402


ALL_REFERENCE_AGENTS = [
    lambda: RandomAgent(seed=3),
    lambda: RuleBasedAgent(),
    lambda: MinimaxAgent(depth=2),
]


@pytest.mark.parametrize("make_agent", ALL_REFERENCE_AGENTS)
def test_reference_agents_implement_common_interface(make_agent):
    agent = make_agent()

    assert isinstance(agent, Agent)
    assert agent.name == type(agent).__name__
    agent.reset()  # inherited no-op; must not raise


@pytest.mark.parametrize("make_agent", ALL_REFERENCE_AGENTS)
def test_select_action_reads_player_from_state_and_leaves_it_unchanged(make_agent):
    # Player -1 to move: Player 1 threatens column 3, -1 has no immediate win.
    state = state_from_moves([0, 6, 1, 6, 2])
    before = state.board.copy()

    action = make_agent().select_action(state)

    assert action in state.legal_actions()
    np.testing.assert_array_equal(state.board, before)
    assert state.current_player == -1


def test_rule_agent_blocks_using_state_current_player():
    state = state_from_moves([0, 6, 1, 6, 2])  # -1 to move must block column 3
    assert RuleBasedAgent().select_action(state) == 3


def test_custom_names_are_kept():
    assert MinimaxAgent(depth=3, name="Minimax-d3").name == "Minimax-d3"
    assert RandomAgent(seed=0, name="Random").name == "Random"


def test_reference_agents_play_full_games_through_the_interface():
    """Run games the way the tournament will: only select_action(state)."""
    pairs = [
        (RandomAgent(seed=1), RuleBasedAgent()),
        (RuleBasedAgent(), MinimaxAgent(depth=2)),
        (MinimaxAgent(depth=2), RandomAgent(seed=2)),
    ]
    for first, second in pairs:
        state = state_from_moves([])
        players = {1: first, -1: second}
        while not state.is_terminal():
            action = players[state.current_player].select_action(state)
            assert action in state.legal_actions()
            state = state.apply_action(action)
        assert state.reward(1) in (-1, 0, 1)
