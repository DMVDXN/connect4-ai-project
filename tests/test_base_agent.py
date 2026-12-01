"""Checks for the common agent interface, using a stand-in game state."""

from __future__ import annotations

import pytest

from agents.base_agent import Agent


class FakeState:
    """Minimal object that satisfies the GameState protocol."""

    def __init__(self, legal: list[int]) -> None:
        self._legal = legal

    @property
    def current_player(self) -> int:
        return 0

    def legal_actions(self) -> list[int]:
        return list(self._legal)

    def apply_action(self, action: int) -> FakeState:
        return FakeState([a for a in self._legal if a != action])

    def is_terminal(self) -> bool:
        return not self._legal

    def reward(self, player: int) -> float:
        return 0.0


class FirstLegalAgent(Agent):
    def select_action(self, state):
        return state.legal_actions()[0]


class RandomLegalAgent(Agent):
    def select_action(self, state):
        return int(self.rng.choice(state.legal_actions()))


def test_agent_is_abstract():
    with pytest.raises(TypeError):
        Agent()


def test_subclass_returns_legal_action():
    state = FakeState([2, 4, 6])
    assert FirstLegalAgent().select_action(state) == 2


def test_name_defaults_to_class_name():
    assert FirstLegalAgent().name == "FirstLegalAgent"
    assert FirstLegalAgent(name="first").name == "first"


def test_seed_makes_choices_reproducible():
    state = FakeState(list(range(7)))
    a = RandomLegalAgent(seed=123)
    b = RandomLegalAgent(seed=123)
    assert [a.select_action(state) for _ in range(20)] == [
        b.select_action(state) for _ in range(20)
    ]


def test_reset_is_optional():
    FirstLegalAgent().reset()
