"""
Tests for make_search_factory and PUCT self-play. Put this file in tests/ and run:
    python -m pytest tests/test_puct_self_play.py -v

The first tests use a fake "network" evaluator and run without PyTorch. The
last test runs the whole pipeline with Landon's real network: PUCT self-play
-> training -> checkpoint, the loop the training runs will repeat.
"""

import pytest

from agents.self_play import generate_self_play_data, make_search_factory
from agents.standard_mcts import MCTS, puct_score, uct_score
from environment import COLS, Connect4State


def favour_column(column: int):
    """A fake network: strongly prefers one column, always predicts a draw."""

    def factory(seed):
        def evaluate(state):
            legal = state.legal_actions()
            if not legal:
                return {}, float(state.reward(state.current_player))
            weights = {c: (10.0 if c == column else 1.0) for c in legal}
            total = sum(weights.values())
            return {c: w / total for c, w in weights.items()}, 0.0
        return evaluate

    return factory


def test_factory_builds_searches_with_the_settings():
    make_search = make_search_factory(32, select_score=puct_score,
                                      evaluator_factory=favour_column(2))
    search = make_search(7)
    assert isinstance(search, MCTS)
    assert search.num_simulations == 32
    assert search.select_score is puct_score


def test_default_is_uct_with_rollouts():
    search = make_search_factory(16)(0)
    assert search.select_score is uct_score
    root = search.run(Connect4State())
    assert sum(c.visit_count for c in root.children.values()) == 16


def test_each_search_gets_its_own_evaluator_seed():
    seeds = []

    def factory(seed):
        seeds.append(seed)
        return favour_column(3)(seed)

    make_search = make_search_factory(8, select_score=puct_score, evaluator_factory=factory)
    make_search(11)
    make_search(12)
    assert seeds == [11, 12]


def test_puct_self_play_produces_valid_examples():
    make_search = make_search_factory(16, select_score=puct_score,
                                      evaluator_factory=favour_column(3))
    examples = generate_self_play_data(make_search, num_games=2, seed=0)
    assert len(examples) >= 14
    for ex in examples:
        assert len(ex.policy) == COLS
        assert abs(sum(ex.policy) - 1.0) < 1e-9
        assert ex.value in (-1.0, 0.0, 1.0)


def test_full_pipeline_with_real_network(tmp_path):
    pytest.importorskip("torch")
    from network.model import PolicyValueNet, make_network_evaluator
    from network.training import (
        load_checkpoint, make_optimizer, save_checkpoint, train_on_examples,
    )

    net = PolicyValueNet()
    make_search = make_search_factory(
        8, select_score=puct_score,
        evaluator_factory=lambda seed: make_network_evaluator(net),
    )
    examples = generate_self_play_data(make_search, num_games=2, seed=0)

    history = train_on_examples(net, make_optimizer(net), examples, epochs=1, seed=0)
    assert all(v == v and v < float("inf") for v in history[0].values())  # finite

    path = tmp_path / "test.pt"
    save_checkpoint(path, net, seed=0)
    loaded, payload = load_checkpoint(path)
    assert payload["seed"] == 0
