import numpy as np


def sample_gumbel_actions(legal_actions, num_candidates, rng=None):
    # Initialize random number generator
    if rng is None:
        rng = np.random.default_rng()

    num_actions = len(legal_actions)

    if num_actions == 0:
        return [], {}

    # Assign uniform policy probabilities
    priors = np.full(num_actions, 1.0 / num_actions)

    # Convert probabilities to log probabilities
    logits = np.log(priors)

    # Sample Gumbel noise
    gumbels = rng.gumbel(size=num_actions)

    # Calculate action scores
    scores = logits + gumbels

    # Limit candidates to available legal actions
    k = max(0, min(num_candidates, num_actions))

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

def sequential_halving(candidates, action_scores,
                       simulation_budget, simulate):

    remaining = list(candidates)
    budget_left = simulation_budget

    if not remaining:
        return None, {}, {}

    # Track simulation counts and total rewards
    visits = {action: 0 for action in candidates}
    total_rewards = {action: 0.0 for action in candidates}

    # Calculate the ranking score for an action
    def ranking_score(action):
        q_value = 0.0

        if visits[action] > 0:
            q_value = total_rewards[action] / visits[action]

        return action_scores[action] + q_value

    while len(remaining) > 1 and budget_left > 0:

        num_actions = len(remaining)

        rounds_left = int(np.ceil(np.log2(num_actions)))

        # Allocate simulations for this round
        simulations_per_action = max(
            1, budget_left // (num_actions * rounds_left)
        )

        # Evaluate each remaining action
        for _ in range(simulations_per_action):
            for action in remaining:

                if budget_left == 0:
                    break

                reward = simulate(action)

                visits[action] += 1
                total_rewards[action] += reward
                budget_left -= 1

        # Rank actions using Gumbel scores and Q-values
        remaining.sort(key=ranking_score, reverse=True)

        # Keep the better half
        num_survivors = (len(remaining) + 1) // 2
        remaining = remaining[:num_survivors]

    # Select the highest-ranked remaining action
    best_action = max(remaining, key=ranking_score)

    # Use any remaining simulations
    while budget_left > 0:
        reward = simulate(best_action)

        visits[best_action] += 1
        total_rewards[best_action] += reward
        budget_left -= 1

    return best_action, visits, total_rewards

class GumbelMCTSAgent:

    def __init__(self, simulation_budget=128,
                 max_candidates=7, seed=None):

        if simulation_budget < 1:
            raise ValueError("Simulation budget must be positive")

        if max_candidates < 1:
            raise ValueError("Max candidates must be positive")

        self.simulation_budget = simulation_budget
        self.max_candidates = max_candidates
        self.rng = np.random.default_rng(seed)

        # Store information about the most recent search
        self.last_candidates = []
        self.last_visits = {}
        self.last_rewards = {}

    def search(self, legal_actions, simulate):

        if len(legal_actions) == 0:
            self.last_candidates = []
            self.last_visits = {}
            self.last_rewards = {}
            return None

        # Determine how many candidates to explore
        k = get_num_candidates(
            legal_actions,
            self.simulation_budget,
            self.max_candidates
        )

        # Sample initial candidates
        candidates, scores = sample_gumbel_actions(
            legal_actions,
            k,
            self.rng
        )

        # Perform sequential halving
        best_action, visits, rewards = sequential_halving(
            candidates,
            scores,
            self.simulation_budget,
            simulate
        )

        # Save search statistics
        self.last_candidates = candidates
        self.last_visits = visits
        self.last_rewards = rewards

        return best_action