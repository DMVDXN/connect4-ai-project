"""
Tests for play.py (the live demo). Put this file in tests/ and run:
    python -m pytest tests/test_play.py -v

Typed input is simulated with a list of answers, so no keyboard is needed.
These tests also check the small `last_distribution` addition to
StandardMCTSAgent that powers --show-thinking.
"""

import pytest

from agents.base_agent import Agent
from agents.standard_mcts import StandardMCTSAgent
from environment import Connect4State, state_from_moves
from play import agent_move, ask_human_move, format_thinking, make_agent, play_game


def scripted(answers):
    """Return an input function that replies with the given answers in order."""
    it = iter(answers)
    return lambda prompt="": next(it)


def collect():
    """Return (print function, list of everything it printed)."""
    lines = []
    return (lambda *args: lines.append(" ".join(str(a) for a in args))), lines


class LowestColumnAgent(Agent):
    """A trivial agent with no thinking display, to check other agents work."""

    def select_action(self, state):
        return state.legal_actions()[0]


# --- make_agent -------------------------------------------------------------
def test_make_agent_uct():
    agent = make_agent("uct", 64, seed=0)
    assert isinstance(agent, StandardMCTSAgent)
    assert agent.num_simulations == 64


def test_make_agent_unknown_kind_raises():
    with pytest.raises(ValueError):
        make_agent("not-an-agent", 64, seed=0)


# --- human input ------------------------------------------------------------
def test_human_legal_move_accepted():
    p, _ = collect()
    assert ask_human_move(Connect4State(), scripted(["3"]), p) == 3


def test_human_bad_input_asks_again():
    p, lines = collect()
    move = ask_human_move(Connect4State(), scripted(["hello", "9", "-1", "4"]), p)
    assert move == 4
    assert len(lines) >= 3  # one message per rejected answer


def test_human_full_column_rejected():
    full = state_from_moves([0, 0, 0, 0, 0, 0])
    p, _ = collect()
    assert ask_human_move(full, scripted(["0", "1"]), p) == 1


# --- agent move and thinking ------------------------------------------------
def test_mcts_agent_saves_its_distribution():
    agent = StandardMCTSAgent(num_simulations=200, seed=0)
    move, dist = agent_move(agent, state_from_moves([0, 0, 1, 1, 2, 6]))
    assert move == 3
    assert dist is not None
    assert abs(sum(dist.values()) - 1.0) < 1e-9


def test_agent_without_thinking_still_works():
    move, dist = agent_move(LowestColumnAgent(seed=0), Connect4State())
    assert move == 0
    assert dist is None


def test_format_thinking_lists_columns_in_order():
    text = format_thinking({4: 0.25, 0: 0.5, 2: 0.25})
    assert text.index("0") < text.index("2") < text.index("4")
    assert "50%" in text and "25%" in text


# --- full games -------------------------------------------------------------
def answers_trying_every_column():
    # Tries 0, 1, ..., 6 over and over; illegal tries are rejected, so the
    # scripted "human" always ends up playing the lowest legal column.
    return [str(c) for _ in range(42) for c in range(7)]


def test_full_game_with_thinking_finishes_and_reports_result():
    p, lines = collect()
    agent = StandardMCTSAgent(num_simulations=32, seed=1)
    final = play_game(agent, human_first=True, show_thinking=True,
                      input_fn=scripted(answers_trying_every_column()), print_fn=p)
    assert final.is_terminal()
    text = " ".join(lines).lower()
    assert "win" in text or "lose" in text or "draw" in text
    assert "%" in text  # the thinking display was printed


def test_full_game_against_an_agent_without_thinking():
    p, _ = collect()
    final = play_game(LowestColumnAgent(seed=0), human_first=False, show_thinking=True,
                      input_fn=scripted(answers_trying_every_column()), print_fn=p)
    assert final.is_terminal()
