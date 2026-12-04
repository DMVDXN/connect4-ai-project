"""
Tests for the puct option in play.py. Put this file in tests/ and run:
    python -m pytest tests/test_play_puct.py -v
"""

import pytest

from environment import Connect4State
from play import AGENT_CHOICES, agent_move, make_agent


def test_puct_is_a_choice():
    assert "puct" in AGENT_CHOICES


def test_puct_without_checkpoint_raises():
    with pytest.raises(ValueError):
        make_agent("puct", 16, seed=0)


def test_puct_agent_from_checkpoint(tmp_path):
    pytest.importorskip("torch")
    from network.model import PolicyValueNet
    from network.training import save_checkpoint

    path = tmp_path / "untrained.pt"
    save_checkpoint(path, PolicyValueNet(), seed=0)

    agent = make_agent("puct", 16, seed=0, checkpoint=str(path))
    assert agent.name == "PUCT-16"

    state = Connect4State()
    move, distribution = agent_move(agent, state)
    assert move in state.legal_actions()
    assert distribution is not None  # --show-thinking works for PUCT too


def test_other_agents_unchanged():
    assert make_agent("uct", 16, seed=0).name == "UCT-16"
    assert make_agent("minimax", 16, seed=0, depth=3).depth == 3
