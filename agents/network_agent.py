"""Agent that plays the network's policy directly, with no search (Role 1).

Useful as a quick sanity check of a checkpoint: a trained network should beat
``RandomAgent`` on its own, before any MCTS is added on top.
"""

from __future__ import annotations

from agents.base_agent import Agent, GameState


class NetworkPolicyAgent(Agent):
    """Pick the highest-probability legal column (or sample, if ``sample``)."""

    def __init__(self, net, sample: bool = False, seed=None, name=None):
        # The base Agent class sets up self.rng (seeded randomness) and self.name.
        super().__init__(seed=seed, name=name)
        self.net = net
        # sample=False: always play the network's favourite move (deterministic).
        # sample=True: pick moves at random in proportion to their probability,
        # which gives more varied games.
        self.sample = sample

    def select_action(self, state: GameState) -> int:
        # There is no move to make once the game has ended.
        if state.is_terminal():
            raise ValueError("cannot select an action from a terminal state")
        # Ask the network for move probabilities (we ignore the value here).
        policy, _ = self.net.predict(state)
        if self.sample:
            # Random pick weighted by probability. Full columns have probability
            # 0, so they can never be chosen. Dividing by the sum guards against
            # tiny rounding errors.
            return int(self.rng.choice(len(policy), p=policy / policy.sum()))
        legal = state.legal_actions()
        # Pick the legal column with the highest probability. If two columns
        # tie, "-a" makes the lower-numbered column win, so the choice is
        # always the same for the same position.
        return int(max(legal, key=lambda a: (policy[a], -a)))
