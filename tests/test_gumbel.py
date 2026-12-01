import numpy as np
import pytest

from agents.gumbel_mcts import (
    sample_gumbel_actions,
    get_num_candidates,
    sequential_halving
)
from agents.gumbel_mcts import GumbelMCTSAgent


# Test Gumbel sampling

def test_candidate_count():
    rng = np.random.default_rng(42)

    candidates, scores = sample_gumbel_actions(
        list(range(7)), 4, rng
    )

    assert len(candidates) == 4
    assert len(scores) == 7


def test_no_duplicate_candidates():
    candidates, _ = sample_gumbel_actions(
        list(range(7)), 7
    )

    assert len(candidates) == len(set(candidates))


def test_only_legal_actions():
    legal_actions = [0, 2, 4, 6]

    candidates, _ = sample_gumbel_actions(
        legal_actions, 3
    )

    assert all(a in legal_actions for a in candidates)


def test_fewer_legal_actions():
    candidates, _ = sample_gumbel_actions(
        [1, 3], 7
    )

    assert len(candidates) == 2


def test_reproducibility():
    rng1 = np.random.default_rng(42)
    rng2 = np.random.default_rng(42)

    result1 = sample_gumbel_actions(
        list(range(7)), 4, rng1
    )

    result2 = sample_gumbel_actions(
        list(range(7)), 4, rng2
    )

    assert result1 == result2


def test_no_legal_actions():
    candidates, scores = sample_gumbel_actions([], 4)

    assert candidates == []
    assert scores == {}


# Test budget-aware candidate selection

@pytest.mark.parametrize("budget, expected", [
    (2, 2),
    (4, 4),
    (8, 7),
    (16, 7),
    (32, 7),
    (64, 7),
    (128, 7),
    (256, 7)
])
def test_candidate_budget(budget, expected):
    assert get_num_candidates(
        list(range(7)), budget
    ) == expected


# Test sequential halving

@pytest.mark.parametrize("budget", [
    2, 4, 8, 16, 32, 64, 128, 256
])
def test_sequential_halving(budget):
    rng = np.random.default_rng(42)
    legal_actions = list(range(7))

    k = get_num_candidates(legal_actions, budget)

    candidates, scores = sample_gumbel_actions(
        legal_actions, k, rng
    )

    calls = []

    def mock_simulate(action):
        calls.append(action)
        return 1.0 if action == 4 else -1.0

    best_action, visits, rewards = sequential_halving(
        candidates,
        scores,
        budget,
        mock_simulate
    )

    assert best_action == 4
    assert best_action in candidates
    assert sum(visits.values()) == budget
    assert len(calls) == budget
    assert all(v >= 1 for v in visits.values())


def test_single_candidate():
    best_action, visits, rewards = sequential_halving(
        [3],
        {3: 0.0},
        16,
        lambda action: 1.0
    )

    assert best_action == 3
    assert visits[3] == 16
    assert rewards[3] == 16.0


def test_empty_candidates():
    best_action, visits, rewards = sequential_halving(
        [],
        {},
        16,
        lambda action: 0.0
    )

    assert best_action is None
    assert visits == {}
    assert rewards == {}

    # Test Gumbel MCTS agent

@pytest.mark.parametrize("budget", [
    2, 4, 8, 16, 32, 64, 128, 256
])
def test_agent_search(budget):

    agent = GumbelMCTSAgent(
        simulation_budget=budget,
        seed=42
    )

    legal_actions = list(range(7))

    def mock_simulate(action):
        return 1.0 if action == 4 else -1.0

    action = agent.search(
        legal_actions,
        mock_simulate
    )

    assert action == 4
    assert action in legal_actions
    assert sum(agent.last_visits.values()) == budget


def test_agent_single_legal_action():

    agent = GumbelMCTSAgent(seed=42)

    action = agent.search(
        [3],
        lambda action: 1.0
    )

    assert action == 3


def test_agent_no_legal_actions():

    agent = GumbelMCTSAgent(seed=42)

    action = agent.search(
        [],
        lambda action: 0.0
    )

    assert action is None


def test_agent_invalid_budget():

    with pytest.raises(ValueError):
        GumbelMCTSAgent(simulation_budget=0)


def test_agent_invalid_max_candidates():

    with pytest.raises(ValueError):
        GumbelMCTSAgent(max_candidates=0)


def test_agent_reproducibility():

    agent1 = GumbelMCTSAgent(seed=42)
    agent2 = GumbelMCTSAgent(seed=42)

    legal_actions = list(range(7))

    def mock_simulate(action):
        return 1.0 if action == 4 else -1.0

    action1 = agent1.search(legal_actions, mock_simulate)
    action2 = agent2.search(legal_actions, mock_simulate)

    assert action1 == action2
    assert agent1.last_candidates == agent2.last_candidates
    assert agent1.last_visits == agent2.last_visits