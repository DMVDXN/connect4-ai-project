"""
Tests for Role 2 MCTS (agents/standard_mcts.py).

Run from the project folder:
    python -m pytest tests/test_mcts.py -v

Uses the stand-in state in tests/connect4_test_board.py, which follows the
GameState protocol in agents/base_agent.py, until Role 1's shared class exists.
Players are 0 and 1; player 0 moves first.
"""

import math
import random

from connect4_test_board import Connect4State, state_from_moves
from agents.standard_mcts import (
    MCTS,
    Node,
    make_random_rollout_evaluator,
    puct_score,
    uct_score,
)


def make_mcts(num_simulations: int, seed: int = 0) -> MCTS:
    return MCTS(
        num_simulations=num_simulations,
        evaluator=make_random_rollout_evaluator(random.Random(seed)),
        seed=seed,
    )


def mcts_move(state, num_simulations: int, seed: int = 0) -> int:
    search = make_mcts(num_simulations, seed)
    root = search.run(state)
    return search.best_move(root)


# ---------------------------------------------------------------------------
# 1. Unit checks (no full games needed)
# ---------------------------------------------------------------------------
def test_backup_signs():
    """Path root -> a -> b. Value +1 means the player to move at b's position
    wins. b stores the perspective of the player who moved INTO b, so it gets
    -1; a gets +1; root gets -1. Every node gets one visit."""
    root, a, b = Node(), Node(), Node()
    make_mcts(1)._backup([root, a, b], 1.0)
    assert [n.visit_count for n in (root, a, b)] == [1, 1, 1]
    assert (root.value_sum, a.value_sum, b.value_sum) == (-1.0, 1.0, -1.0), \
        f"got root={root.value_sum}, a={a.value_sum}, b={b.value_sum}"


def test_uct_unvisited_is_preferred():
    parent, child = Node(), Node(parent=None)
    parent.visit_count = 10
    assert uct_score(parent, child) == math.inf


def test_uct_formula():
    parent, child = Node(), Node()
    parent.visit_count = 10
    child.visit_count = 4
    child.value_sum = 2.0  # Q = 0.5
    expected = 0.5 + math.sqrt(2) * math.sqrt(math.log(10) / 4)
    assert abs(uct_score(parent, child) - expected) < 1e-9


def test_puct_prefers_higher_prior():
    """With no visits yet, PUCT should rank the child with the higher prior first."""
    parent = Node()
    high, low = Node(prior=0.7), Node(prior=0.1)
    assert puct_score(parent, high) > puct_score(parent, low)


def test_visit_distribution():
    """Probabilities sum to 1, and best_move's choice has the highest probability."""
    s = state_from_moves([3, 3, 2])
    search = make_mcts(100)
    root = search.run(s)

    dist = search.visit_distribution(root)
    best = search.best_move(root)

    assert abs(sum(dist.values()) - 1.0) < 1e-9, f"sums to {sum(dist.values())}"
    assert dist[best] == max(dist.values()), f"best_move {best} not most likely: {dist}"
    assert set(dist) == set(s.legal_actions())


# ---------------------------------------------------------------------------
# 2. Tactical positions
# ---------------------------------------------------------------------------
def test_takes_immediate_win():
    # X has three in a row on the bottom (cols 0, 1, 2); X to move; col 3 wins.
    s = state_from_moves([0, 0, 1, 1, 2, 6])
    assert s.current_player == 0
    move = mcts_move(s, num_simulations=200)
    assert move == 3, f"expected 3, got {move}\n{s}"


def test_blocks_immediate_threat():
    # X threatens col 3 on the bottom row; O to move must block.
    s = state_from_moves([0, 6, 1, 6, 2])
    assert s.current_player == 1
    move = mcts_move(s, num_simulations=400)
    assert move == 3, f"expected 3, got {move}\n{s}"


# ---------------------------------------------------------------------------
# 3. Full games
# ---------------------------------------------------------------------------
def play_game(agent_x, agent_o, rng: random.Random):
    """Agents are functions (state, rng) -> move. Returns winner (0, 1, or None)."""
    s = Connect4State()
    while not s.is_terminal():
        agent = agent_x if s.current_player == 0 else agent_o
        s = s.apply_action(agent(s, rng))
    return s.winner()


def random_agent(state, rng):
    return rng.choice(state.legal_actions())


def make_mcts_agent(num_simulations):
    def agent(state, rng):
        return mcts_move(state, num_simulations, seed=rng.randrange(10**9))
    return agent


def test_beats_random(num_games: int = 20, num_simulations: int = 100):
    rng = random.Random(123)
    mcts_agent = make_mcts_agent(num_simulations)
    wins = 0
    for g in range(num_games):
        if g % 2 == 0:  # alternate who goes first
            wins += play_game(mcts_agent, random_agent, rng) == 0
        else:
            wins += play_game(random_agent, mcts_agent, rng) == 1
    print(f"  MCTS({num_simulations}) vs random: {wins}/{num_games} wins")
    assert wins >= int(0.9 * num_games)


def test_more_simulations_helps(num_games: int = 20, low: int = 4, high: int = 256):
    """Not a strict guarantee, but high should clearly beat low."""
    rng = random.Random(456)
    strong, weak = make_mcts_agent(high), make_mcts_agent(low)
    strong_wins = 0
    for g in range(num_games):
        if g % 2 == 0:
            strong_wins += play_game(strong, weak, rng) == 0
        else:
            strong_wins += play_game(weak, strong, rng) == 1
    print(f"  MCTS({high}) vs MCTS({low}): {strong_wins}/{num_games} wins")
    assert strong_wins > num_games // 2


if __name__ == "__main__":
    tests = [
        test_backup_signs,
        test_uct_unvisited_is_preferred,
        test_uct_formula,
        test_puct_prefers_higher_prior,
        test_visit_distribution,
        test_takes_immediate_win,
        test_blocks_immediate_threat,
        test_beats_random,
        test_more_simulations_helps,  # slowest; comment out while iterating
    ]
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except NotImplementedError:
            print(f"TODO  {t.__name__} (a function it uses is not filled in yet)")
        except AssertionError as e:
            print(f"FAIL  {t.__name__}: {e}")
