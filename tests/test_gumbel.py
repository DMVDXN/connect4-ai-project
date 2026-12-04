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

def test_learned_priors():
    rng = np.random.default_rng(42)

    priors = {
        0: 0.001,
        1: 0.998,
        2: 0.001
    }

    candidates, scores = sample_gumbel_actions(
        [0, 1, 2], 1, rng, priors=priors
    )

    assert candidates == [1]


def test_priors_only_use_legal_actions():
    priors = {
        0: 0.1,
        1: 0.8,
        2: 0.1
    }

    candidates, scores = sample_gumbel_actions(
        [0, 2], 2, priors=priors
    )

    assert set(candidates) == {0, 2}
    assert set(scores) == {0, 2}


def test_zero_probability_action():
    priors = {0: 0.0, 1: 1.0}

    candidates, _ = sample_gumbel_actions(
        [0, 1], 2, priors=priors
    )

    assert candidates == [1]


def test_invalid_priors():
    with pytest.raises(ValueError):
        sample_gumbel_actions(
            [0, 1], 2,
            priors={0: -0.5, 1: 1.5}
        )


def test_uniform_priors_compatibility():
    rng1 = np.random.default_rng(42)
    rng2 = np.random.default_rng(42)

    priors = {a: 1 / 7 for a in range(7)}

    result1 = sample_gumbel_actions(
        list(range(7)), 4, rng1
    )

    result2 = sample_gumbel_actions(
        list(range(7)), 4, rng2, priors=priors
    )

    assert result1[0] == result2[0]

    np.testing.assert_allclose(
        list(result1[1].values()),
        list(result2[1].values())
    )

from agents.gumbel_mcts import transform_q_value


def test_q_value_transformation():
    assert transform_q_value(0.5, 10) == 30.0


def test_negative_q_value():
    assert transform_q_value(-0.5, 10) == -30.0


def test_zero_q_value():
    assert transform_q_value(0.0, 10) == 0.0


def test_q_value_increases_with_visits():
    assert transform_q_value(0.5, 20) > \
           transform_q_value(0.5, 10)


def test_custom_q_value_scaling():
    assert transform_q_value(
        0.5, 10, c_visit=20, c_scale=0.5
    ) == 7.5
def test_rewards_can_overcome_gumbel_scores():

    candidates = [0, 1]

    scores = {
        0: 3.0,
        1: 0.0
    }

    def simulate(action):
        return 1.0 if action == 1 else -1.0

    best_action, visits, rewards = sequential_halving(
        candidates, scores, 2, simulate
    )

    assert best_action == 1
    assert visits == {0: 1, 1: 1}


def test_equal_visits_first_round():

    calls = []

    def simulate(action):
        calls.append(action)
        return 0.0

    sequential_halving(
        [0, 1, 2, 3],
        {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0},
        16,
        simulate
    )

    assert calls[:8] == [0, 1, 2, 3] * 2


def test_insufficient_simulation_budget():

    with pytest.raises(ValueError):
        sequential_halving(
            [0, 1, 2],
            {0: 0.0, 1: 0.0, 2: 0.0},
            2,
            lambda action: 0.0
        )


@pytest.mark.parametrize("budget", [7, 9, 11, 15, 31])
def test_uneven_simulation_budgets(budget):

    candidates = list(range(7))
    scores = {a: 0.0 for a in candidates}

    best_action, visits, rewards = sequential_halving(
        candidates,
        scores,
        budget,
        lambda action: 0.5
    )

    assert sum(visits.values()) == budget
    assert all(v >= 1 for v in visits.values())
    assert best_action in candidates

from agents.base_agent import Agent
from environment import Connect4State, state_from_moves


def test_gumbel_is_team_agent():
    agent = GumbelMCTSAgent(seed=42)

    assert isinstance(agent, Agent)


def test_gumbel_selects_legal_action():
    state = Connect4State()
    agent = GumbelMCTSAgent(
        simulation_budget=16,
        seed=42
    )

    action = agent.select_action(state)

    assert action in state.legal_actions()


def test_gumbel_does_not_modify_state():
    state = state_from_moves([3, 2, 4])
    before = state.board.copy()

    agent = GumbelMCTSAgent(
        simulation_budget=16,
        seed=42
    )

    agent.select_action(state)

    np.testing.assert_array_equal(state.board, before)


@pytest.mark.parametrize("budget", [
    2, 4, 8, 16, 32, 64, 128, 256
])
def test_gumbel_actual_simulation_budget(budget):
    agent = GumbelMCTSAgent(
        simulation_budget=budget,
        seed=42
    )

    agent.select_action(Connect4State())

    assert sum(agent.last_visits.values()) == budget

    assert agent.last_root.visit_count == budget

    assert sum(
        child.visit_count
        for child in agent.last_root.children.values()
    ) == budget


def test_gumbel_terminal_state():
    state = state_from_moves(
        [0, 6, 1, 6, 2, 6, 3]
    )

    agent = GumbelMCTSAgent(seed=42)

    with pytest.raises(ValueError):
        agent.select_action(state)


def test_gumbel_visit_distribution():
    agent = GumbelMCTSAgent(
        simulation_budget=16,
        seed=42
    )

    agent.select_action(Connect4State())

    assert sum(
        agent.last_distribution.values()
    ) == pytest.approx(1.0)

from agents.reference_agents import RandomAgent
from agents.standard_mcts import StandardMCTSAgent


def test_gumbel_immediate_win():
    state = state_from_moves([0, 6, 1, 6, 2, 5])

    agent = GumbelMCTSAgent(
        simulation_budget=128,
        seed=42
    )

    assert agent.select_action(state) == 3


def test_gumbel_reproducible_gameplay():
    state = state_from_moves([3, 2, 4])

    agent1 = GumbelMCTSAgent(
        simulation_budget=32,
        seed=42
    )

    agent2 = GumbelMCTSAgent(
        simulation_budget=32,
        seed=42
    )

    assert agent1.select_action(state) == \
           agent2.select_action(state)

    assert agent1.last_visits == agent2.last_visits

    assert agent1.last_rewards == agent2.last_rewards


@pytest.mark.parametrize("opponent", [
    RandomAgent(seed=42),
    StandardMCTSAgent(num_simulations=16, seed=42)
])
def test_gumbel_complete_game(opponent):

    state = Connect4State()

    gumbel = GumbelMCTSAgent(
        simulation_budget=16,
        seed=42
    )

    agents = {
        1: gumbel,
        -1: opponent
    }

    moves = 0

    while not state.is_terminal():

        agent = agents[state.current_player]
        action = agent.select_action(state)

        assert action in state.legal_actions()

        state = state.apply_action(action)
        moves += 1

        assert moves <= 42

    assert state.is_terminal()
    assert state.reward(1) in [-1, 0, 1]


def test_gumbel_reset():
    agent = GumbelMCTSAgent(
        simulation_budget=16,
        seed=42
    )

    agent.select_action(Connect4State())
    agent.reset()

    assert agent.last_candidates == []
    assert agent.last_visits == {}
    assert agent.last_rewards == {}
    assert agent.last_root is None
    assert agent.last_distribution is None

def make_test_network(seed=42):
    torch = pytest.importorskip("torch")

    from network.model import (
        NetworkConfig,
        PolicyValueNet
    )

    torch.manual_seed(seed)

    config = NetworkConfig(
        channels=16,
        num_blocks=1,
        value_hidden=16
    )

    return PolicyValueNet(config)

@pytest.mark.parametrize("budget", [
    2, 4, 8, 16, 32, 64, 128, 256
])
def test_gumbel_network_budget(budget):

    net = make_test_network()

    from network.model import make_network_evaluator

    agent = GumbelMCTSAgent(
        simulation_budget=budget,
        seed=42,
        evaluator_factory=lambda seed:
            make_network_evaluator(net)
    )

    state = Connect4State()
    action = agent.select_action(state)

    assert action in state.legal_actions()
    assert sum(agent.last_visits.values()) == budget
    assert agent.last_root.visit_count == budget

    assert sum(
        agent.last_distribution.values()
    ) == pytest.approx(1.0)


def test_gumbel_uses_network_priors():

    net = make_test_network()

    from network.model import make_network_evaluator

    state = Connect4State()
    expected_priors, _ = make_network_evaluator(net)(state)

    agent = GumbelMCTSAgent(
        simulation_budget=16,
        seed=42,
        evaluator_factory=lambda seed:
            make_network_evaluator(net)
    )

    agent.select_action(state)

    for action, child in agent.last_root.children.items():
        assert child.prior == pytest.approx(
            expected_priors[action]
        )


def test_gumbel_network_illegal_actions():

    net = make_test_network()

    from network.model import make_network_evaluator

    state = state_from_moves([3, 3, 3, 3, 3, 3])

    agent = GumbelMCTSAgent(
        simulation_budget=16,
        seed=42,
        evaluator_factory=lambda seed:
            make_network_evaluator(net)
    )

    action = agent.select_action(state)

    assert action != 3
    assert 3 not in agent.last_candidates
    assert 3 not in agent.last_distribution


def test_gumbel_network_reproducibility():

    net = make_test_network()

    from network.model import make_network_evaluator

    def factory(seed):
        return make_network_evaluator(net)

    agent1 = GumbelMCTSAgent(
        simulation_budget=16,
        seed=42,
        evaluator_factory=factory
    )

    agent2 = GumbelMCTSAgent(
        simulation_budget=16,
        seed=42,
        evaluator_factory=factory
    )

    state = Connect4State()

    assert agent1.select_action(state) == \
           agent2.select_action(state)

    assert agent1.last_visits == agent2.last_visits

    assert agent1.last_rewards == pytest.approx(
        agent2.last_rewards
    )


def test_gumbel_network_complete_game():

    net = make_test_network()

    from network.model import make_network_evaluator

    gumbel = GumbelMCTSAgent(
        simulation_budget=8,
        seed=42,
        evaluator_factory=lambda seed:
            make_network_evaluator(net)
    )

    opponent = RandomAgent(seed=42)

    agents = {1: gumbel, -1: opponent}
    state = Connect4State()
    moves = 0

    while not state.is_terminal():

        agent = agents[state.current_player]
        action = agent.select_action(state)

        assert action in state.legal_actions()

        state = state.apply_action(action)
        moves += 1

        assert moves <= 42

    assert state.reward(1) in [-1, 0, 1]
def test_final_simulation_can_change_winner():
    candidates = [0, 1]

    action_scores = {
        0: 0.1,
        1: 0.0
    }

    rewards = {
        0: iter([1, -1, -1]),
        1: iter([0, 0])
    }

    def simulate(action):
        return next(rewards[action])

    best_action, visits, total_rewards = sequential_halving(
        candidates,
        action_scores,
        5,
        simulate
    )

    assert best_action == 1
    assert sum(visits.values()) == 5