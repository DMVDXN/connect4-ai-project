"""Tests for the terminal demo (no real keyboard input)."""

from __future__ import annotations

import pytest

import demo
from environment import Connect4State, state_from_moves


def test_render_labels_columns_one_to_seven_and_puts_bottom_row_last():
    text = demo.render(state_from_moves([3]), last_move=3)
    lines = text.splitlines()
    assert lines[-1].split() == [str(c) for c in range(1, 8)]
    # Bottom board row: the last move shows in lowercase in column 4.
    assert lines[-3].replace(" ", "") == "|...x...|"


def test_winning_cells_finds_vertical_four():
    state = state_from_moves([0, 1, 0, 1, 0, 1, 0])
    assert demo.winning_cells(state.board) == {(2, 0), (3, 0), (4, 0), (5, 0)}  # row 5 is the bottom
    assert demo.winning_cells(Connect4State().board) == set()


def test_parse_column():
    state = Connect4State()
    assert demo.parse_column("1", state) == 0
    assert demo.parse_column(" 7 ", state) == 6
    for bad in ("0", "8", "x", "", "-1"):
        assert demo.parse_column(bad, state) is None
    full = state_from_moves([0, 0, 0, 0, 0, 0])
    assert demo.parse_column("1", full) is None


@pytest.mark.parametrize("kind", ["random", "rule", "minimax", "mcts", "gumbel"])
def test_make_agent(kind):
    agent = demo.make_agent(kind, budget=4, depth=2, seed=0)
    assert agent.select_action(Connect4State()) in range(7)


def test_make_agent_rejects_unknown():
    with pytest.raises(ValueError):
        demo.make_agent("gumbel-ultra")


def test_human_retries_until_valid_move(capsys):
    answers = iter(["9", "abc", "4"])
    choose = demo.human_player(read=lambda _: next(answers))
    assert choose(Connect4State()) == 3
    assert capsys.readouterr().out.count("Try again") == 2


def test_human_can_quit():
    choose = demo.human_player(read=lambda _: "q")
    with pytest.raises(KeyboardInterrupt):
        choose(Connect4State())


def test_full_game_between_human_script_and_agent(capsys):
    # The scripted "human" stacks column 1; random agent plays column 7 only.
    class Col7(demo.Agent):
        def select_action(self, state):
            return 6

    human = demo.human_player(read=lambda _: "1")
    winner = demo.play({1: ("You", human), -1: ("Bot", demo.agent_player(Col7(name="Bot")))},
                       clear=False)
    assert winner == 1
    assert "You wins!" in capsys.readouterr().out
