import random
import numpy as np

from agents.base_agent import Agent, GameState

from agents.standard_mcts import (
    MCTS,
    uct_score,
    puct_score,
    make_random_rollout_evaluator
)

def sample_gumbel_actions(legal_actions, num_candidates,
                          rng=None, priors=None):
    # Initialize random number generator
    if rng is None:
        rng = np.random.default_rng()

    num_actions = len(legal_actions)

    if num_actions == 0:
        return [], {}

    # Assign uniform or learned policy probabilities
    if priors is None:
        probabilities = np.full(
            num_actions, 1.0 / num_actions
        )
    else:
        probabilities = np.array(
            [priors[action] for action in legal_actions],
            dtype=float
        )

        # Validate policy probabilities
        if not np.all(np.isfinite(probabilities)):
            raise ValueError("Priors must be finite")

        if np.any(probabilities < 0):
            raise ValueError("Priors cannot be negative")

        if probabilities.sum() <= 0:
            raise ValueError("Priors must have positive mass")

        # Normalize probabilities
        probabilities /= probabilities.sum()

    # Convert probabilities to log probabilities
    logits = np.full(num_actions, -np.inf)
    positive = probabilities > 0
    logits[positive] = np.log(probabilities[positive])

    # Sample Gumbel noise
    gumbels = rng.gumbel(size=num_actions)

    # Calculate action scores
    scores = logits + gumbels

    # Limit candidates to actions with positive probability
    k = max(0, min(num_candidates, int(positive.sum())))

    # Select actions with the highest scores
    indices = np.argsort(scores)[::-1][:k]

    candidates = [legal_actions[i] for i in indices]

    action_scores = {
        action: scores[i]
        for i, action in enumerate(legal_actions)
    }

    return candidates, action_scores

def get_num_candidates(legal_actions, simulation_budget,
                       max_candidates=7):

    return max(0, min(
        len(legal_actions),
        simulation_budget,
        max_candidates
    ))
def transform_q_value(q_value, max_visits,
                      c_visit=50, c_scale=1.0):
    return (c_visit + max_visits) * c_scale * q_value

def sequential_halving(candidates, action_scores,
                       simulation_budget, simulate,
                       c_visit=50, c_scale=1.0):

    remaining = list(candidates)
    budget_left = simulation_budget

    if not remaining:
        return None, {}, {}

    if simulation_budget < len(remaining):
        raise ValueError("Not enough simulations for candidates")

    visits = {action: 0 for action in candidates}
    total_rewards = {action: 0.0 for action in candidates}

    def ranking_score(action):
        q_value = 0.0

        if visits[action] > 0:
            q_value = total_rewards[action] / visits[action]

        max_visits = max(visits.values())

        return action_scores[action] + transform_q_value(
            q_value, max_visits, c_visit, c_scale
        )

    while len(remaining) > 1:

        num_actions = len(remaining)

    # Keep both finalists until the simulation
    # budget is exhausted
        if num_actions == 2:
            break


        # Stop halving if another complete round is impossible
        if budget_left < num_actions:
            break

        rounds_left = int(np.ceil(np.log2(num_actions)))

        simulations_per_action = max(
            1, budget_left // (num_actions * rounds_left)
        )

        # Give every remaining action equal simulations
        for _ in range(simulations_per_action):
            for action in remaining:
                reward = simulate(action)

                visits[action] += 1
                total_rewards[action] += reward
                budget_left -= 1

        # Rank candidates using transformed Q-values
        remaining.sort(key=ranking_score, reverse=True)

        # Keep the stronger half
        num_survivors = (num_actions + 1) // 2
        remaining = remaining[:num_survivors]

    # Allocate any remaining simulations to survivors
    while budget_left > 0:
        action = min(
            remaining,
            key=lambda a: (visits[a], -ranking_score(a))
        )

        reward = simulate(action)

        visits[action] += 1
        total_rewards[action] += reward
        budget_left -= 1

    # Select the final action after all simulations
    best_action = max(remaining, key=ranking_score)

    return best_action, visits, total_rewards

class GumbelMCTSAgent(Agent):

    def __init__(
        self,
        simulation_budget=128,
        max_candidates=7,
        seed=None,
        name=None,
        evaluator_factory=None,
        c_visit=50,
        c_scale=1.0
    ):

        if simulation_budget < 1:
            raise ValueError("Simulation budget must be positive")

        if max_candidates < 1:
            raise ValueError("Max candidates must be positive")

        super().__init__(
            seed=seed,
            name=name or f"Gumbel-{simulation_budget}"
        )

        self.simulation_budget = simulation_budget
        self.num_simulations = simulation_budget
        self.max_candidates = max_candidates

        self.evaluator_factory = evaluator_factory
        self.c_visit = c_visit
        self.c_scale = c_scale

        self.last_candidates = []
        self.last_visits = {}
        self.last_rewards = {}
        self.last_distribution = None
        self.last_root = None

    def search(self, legal_actions, simulate, priors=None):

        if len(legal_actions) == 0:
            self.last_candidates = []
            self.last_visits = {}
            self.last_rewards = {}
            return None

        k = get_num_candidates(
            legal_actions,
            self.simulation_budget,
            self.max_candidates
        )

        candidates, scores = sample_gumbel_actions(
            legal_actions,
            k,
            self.rng,
            priors=priors
        )

        best_action, visits, rewards = sequential_halving(
            candidates,
            scores,
            self.simulation_budget,
            simulate,
            c_visit=self.c_visit,
            c_scale=self.c_scale
        )

        self.last_candidates = candidates
        self.last_visits = visits
        self.last_rewards = rewards

        return best_action

    def select_action(self, state: GameState) -> int:

        if state.is_terminal():
            raise ValueError(
                "Cannot select an action from a terminal state"
            )

        move_seed = int(self.rng.integers(10**9))

        # Choose the evaluator and below-root selection rule
        if self.evaluator_factory is None:
            evaluator = make_random_rollout_evaluator(
                random.Random(move_seed)
            )
            select_score = uct_score
        else:
            evaluator = self.evaluator_factory(move_seed)
            select_score = puct_score

        # Initialize the shared MCTS
        mcts = MCTS(
            num_simulations=self.simulation_budget,
            evaluator=evaluator,
            select_score=select_score,
            seed=move_seed
        )

        root = mcts.new_root(state)

        # Extract policy priors from the root
        priors = {
            action: child.prior
            for action, child in root.children.items()
        }

        # Run one simulation through a specified root action
        def simulate(action):
            return mcts.simulate_root_action(
                root, state, action
            )

        # Perform Gumbel root search
        best_action = self.search(
            state.legal_actions(),
            simulate,
            priors=priors
        )

        self.last_root = root
        self.last_distribution = mcts.visit_distribution(root)

        return int(best_action)

    def reset(self):
        self.last_candidates = []
        self.last_visits = {}
        self.last_rewards = {}
        self.last_distribution = None
        self.last_root = None