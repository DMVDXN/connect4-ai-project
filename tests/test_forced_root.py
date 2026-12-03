"""
Tests for MCTS.new_root and MCTS.simulate_root_action (the Gumbel hook).
Put this file in tests/ and run:
    python -m pytest tests/test_forced_root.py -v
"""

import random

from environment import state_from_moves
from agents.standard_mcts import MCTS, make_random_rollout_evaluator


def make(seed: int = 0) -> MCTS:
    return MCTS(0, make_random_rollout_evaluator(random.Random(seed)), seed=seed)


def test_new_root_is_expanded():
    s = state_from_moves([3, 3, 2])
    root = make().new_root(s)
    assert set(root.children) == set(s.legal_actions())


def test_forced_winning_move_returns_plus_one():
    # Player to move has three in a row on the bottom; column 3 wins at once.
    s = state_from_moves([0, 0, 1, 1, 2, 6])
    m = make()
    root = m.new_root(s)
    assert m.simulate_root_action(root, s, 3) == 1.0


def test_only_the_forced_branch_is_visited():
    s = state_from_moves([3, 3, 2])
    m = make()
    root = m.new_root(s)
    before = {a: c.visit_count for a, c in root.children.items()}
    m.simulate_root_action(root, s, 4)
    for a, c in root.children.items():
        assert c.visit_count == before[a] + (1 if a == 4 else 0)
    assert root.visit_count == 1


def test_returned_values_match_child_statistics():
    # Returned values are in the root player's perspective, the same one
    # stored in root.children[action], so they must add up to its value_sum.
    s = state_from_moves([3, 3, 2])
    m = make(seed=3)
    root = m.new_root(s)
    total = sum(m.simulate_root_action(root, s, 5) for _ in range(30))
    assert abs(total - root.children[5].value_sum) < 1e-9


def test_forced_simulations_identify_the_winning_move():
    s = state_from_moves([0, 0, 1, 1, 2, 6])
    m = make(seed=1)
    root = m.new_root(s)
    averages = {
        a: sum(m.simulate_root_action(root, s, a) for _ in range(20)) / 20
        for a in s.legal_actions()
    }
    assert max(averages, key=averages.get) == 3
