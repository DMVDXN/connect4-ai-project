"""
Tests for StandardMCTSAgent. Put this file in tests/ and run:
    python -m pytest tests/test_mcts_agent.py -v
"""

from agents.base_agent import Agent
from agents.standard_mcts import StandardMCTSAgent
from environment import Connect4State, state_from_moves


def test_is_a_team_agent():
    agent = StandardMCTSAgent(num_simulations=8, seed=0)
    assert isinstance(agent, Agent)


def test_default_name_includes_budget():
    assert StandardMCTSAgent(num_simulations=128, seed=0).name == "UCT-128"
    assert StandardMCTSAgent(num_simulations=8, seed=0, name="mine").name == "mine"


def test_returns_a_legal_move_without_changing_the_state():
    state = state_from_moves([3, 3, 2])
    before = state.board.copy()
    move = StandardMCTSAgent(num_simulations=16, seed=0).select_action(state)
    assert move in state.legal_actions()
    assert (state.board == before).all()


def test_takes_immediate_win():
    state = state_from_moves([0, 0, 1, 1, 2, 6])
    assert StandardMCTSAgent(num_simulations=200, seed=0).select_action(state) == 3


def test_same_seed_same_moves():
    state = Connect4State()
    a = StandardMCTSAgent(num_simulations=16, seed=5)
    b = StandardMCTSAgent(num_simulations=16, seed=5)
    moves_a = [a.select_action(state) for _ in range(5)]
    moves_b = [b.select_action(state) for _ in range(5)]
    assert moves_a == moves_b


def test_plays_a_full_game_against_itself():
    state = Connect4State()
    players = {1: StandardMCTSAgent(16, seed=1), -1: StandardMCTSAgent(16, seed=2)}
    while not state.is_terminal():
        state = state.apply_action(players[state.current_player].select_action(state))
    assert state.is_terminal()
