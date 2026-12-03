"""
Tests for agents/self_play.py. Put this file in tests/ and run:
    python -m pytest tests/test_self_play.py -v
"""

import random

from environment import COLS, state_from_moves
from agents.self_play import (
    choose_self_play_move,
    generate_self_play_data,
    play_self_play_game,
    visit_policy_vector,
)
from agents.standard_mcts import MCTS, make_random_rollout_evaluator


def make_search(seed: int) -> MCTS:
    # Small budget keeps the tests fast; real self-play will use more.
    return MCTS(16, make_random_rollout_evaluator(random.Random(seed)), seed=seed)


# --- visit_policy_vector ----------------------------------------------------
def test_policy_vector_fills_missing_columns_with_zero():
    vec = visit_policy_vector({0: 0.25, 3: 0.75})
    assert vec == [0.25, 0.0, 0.0, 0.75, 0.0, 0.0, 0.0]


def test_policy_vector_length_and_sum():
    vec = visit_policy_vector({c: 1 / 7 for c in range(7)})
    assert len(vec) == COLS
    assert abs(sum(vec) - 1.0) < 1e-9


# --- choose_self_play_move --------------------------------------------------
def test_late_game_plays_most_likely_move():
    dist = {1: 0.2, 4: 0.7, 6: 0.1}
    rng = random.Random(0)
    assert all(choose_self_play_move(dist, 30, 10, rng) == 4 for _ in range(20))


def test_early_game_samples_in_proportion():
    dist = {2: 0.8, 5: 0.2}
    rng = random.Random(0)
    picks = [choose_self_play_move(dist, 0, 10, rng) for _ in range(2000)]
    assert set(picks) <= {2, 5}
    share = picks.count(2) / len(picks)
    assert 0.75 < share < 0.85


# --- play_self_play_game ----------------------------------------------------
def test_game_produces_one_example_per_move():
    examples = play_self_play_game(make_search, random.Random(1))
    assert 7 <= len(examples) <= 42  # a game lasts at least 7 moves
    for a, b in zip(examples, examples[1:]):
        assert b.state.moves_played == a.state.moves_played + 1
    assert not examples[-1].state.is_terminal()


def test_examples_are_well_formed():
    examples = play_self_play_game(make_search, random.Random(2))
    for i, ex in enumerate(examples):
        assert ex.player == ex.state.current_player
        assert ex.player == (1 if i % 2 == 0 else -1)
        assert len(ex.policy) == COLS
        assert abs(sum(ex.policy) - 1.0) < 1e-9
        legal = set(ex.state.legal_actions())
        assert all(p == 0.0 for c, p in enumerate(ex.policy) if c not in legal)
        assert ex.value in (-1.0, 0.0, 1.0)


def test_values_have_correct_signs():
    # Consecutive positions belong to opposite players, so their values must
    # be opposite (both 0 for a draw). The last example belongs to the player
    # who made the final move, so its value is +1 (win) or 0 (draw), never -1.
    examples = play_self_play_game(make_search, random.Random(3))
    for a, b in zip(examples, examples[1:]):
        assert a.value == -b.value
    assert examples[-1].value in (1.0, 0.0)


def test_starting_from_a_given_position():
    start = state_from_moves([3, 3, 4])
    examples = play_self_play_game(make_search, random.Random(4), initial_state=start)
    assert (examples[0].state.board == start.board).all()
    assert examples[0].player == start.current_player


# --- generate_self_play_data ------------------------------------------------
def test_generate_is_reproducible():
    a = generate_self_play_data(make_search, num_games=2, seed=7)
    b = generate_self_play_data(make_search, num_games=2, seed=7)
    assert len(a) == len(b)
    assert [ex.value for ex in a] == [ex.value for ex in b]
    assert [ex.policy for ex in a] == [ex.policy for ex in b]


def test_generate_keeps_every_game():
    # Each game has at least 7 moves, so 3 games must give at least 21
    # examples. Catches a loop that overwrites instead of extending.
    data = generate_self_play_data(make_search, num_games=3, seed=11)
    assert len(data) >= 21
    starts = sum(1 for ex in data if ex.state.moves_played == 0)
    assert starts == 3
