"""

Standard MCTS (UCT/PUCT) and shared search components for the Connect Four project

"""

import math
import random
from typing import Callable, Dict, List, Optional, Tuple
from agents.base_agent import Agent, GameState

# An evaluator takes a state and returns (priors, value):
#   priors: dict move -> probability over legal moves
#   value:  float in [-1, 1] from the perspective of state.current_player
Evaluator = Callable[[GameState], Tuple[Dict[int, float], float]]


class Node:
    def __init__(self, prior: float = 1.0, parent: Optional["Node"] = None):
        self.prior = prior                  # uniform for UCT; network policy for PUCT
        self.parent = parent
        self.children: Dict[int, "Node"] = {}
        self.visit_count = 0
        self.value_sum = 0.0                # perspective: player who moved INTO this node

    def is_expanded(self) -> bool:
        return len(self.children) > 0

    #What is returned for an unvisited node
    def q(self) -> float:
        return self.value_sum / self.visit_count if self.visit_count > 0 else 0.0


# ---------------------------------------------------------------------------
# Selection rules (below the root). Signature: (parent, child) -> score.
# ---------------------------------------------------------------------------
def uct_score(parent: Node, child: Node, c: float = math.sqrt(2)) -> float:
    q = child.q()                             # Q(child)
    n = child.visit_count                     # N(child)
    N = parent.visit_count                    # N(parent)

    if n == 0:
        return float("inf")                  # unvisited children need special handling (e.g. return +inf)

    return q + c * math.sqrt(math.log(N) / n) # Q(child) + c * sqrt(ln N(parent) / N(child))

def puct_score(parent: Node, child: Node, c_puct: float = 1.5) -> float:
    q = child.q()                             # Q(child)
    n = child.visit_count                     # N(child)
    N = parent.visit_count                    # N(parent)
    p = child.prior                           # P(child)

    return q + c_puct * p * math.sqrt(max(N, 1)) / (1 + n) # Q(child) + c_puct * P(child) * sqrt(N(parent)) / (1 + N(child))

def random_argmax(scores: Dict[int, float], rng: random.Random) -> int:
    # Return a key with the highest score, breaking ties randomly with rng.
    
    if scores == {}:
        raise ValueError("Scores is empty")                                           # If scores is empty, raise a ValueError (there is nothing to choose).

    max_score = max(scores.values())                                                  # Find the highest score among the dictionary's values.
    best_keys = [key for key, score in scores.items() if score == max_score]          # Collect every key whose score equals that highest score.
    return rng.choice(best_keys)     
# ---------------------------------------------------------------------------
# Leaf evaluators.
# ---------------------------------------------------------------------------
def make_random_rollout_evaluator(rng: random.Random) -> Evaluator:
    def evaluate(state: GameState) -> Tuple[Dict[int, float], float]:
        # 1. priors = uniform over state.legal_moves()
        legal_moves = state.legal_actions()
        priors = {m: 1 / len(legal_moves) for m in legal_moves} if legal_moves else {}        # Safety check for return an empty priors dictionary when there are no legal moves

        # 2. remember who is to move at the START (perspective player)
        perspective_player = state.current_player

        # 3. on a COPY, play rng.choice(legal moves) until terminal
        rollout_state = state

        while not rollout_state.is_terminal():
            rollout_state = rollout_state.apply_action(rng.choice(rollout_state.legal_actions()))

        # 4. value = +1 if perspective player won, -1 if lost, 0 if draw
        # terminal: value from perspective of state.to_play() (who would move next)
        value = float(rollout_state.reward(perspective_player))
        return priors, value
    return evaluate
# ---------------------------------------------------------------------------
# The search itself.
# ---------------------------------------------------------------------------
class MCTS:
    def __init__(
        self,
        num_simulations: int,
        evaluator: Evaluator,
        select_score: Callable[[Node, Node], float] = uct_score,
        root_selector: Optional[Callable[[Node], int]] = None,  # hook for Role 3 (Gumbel)
        seed: int = 0,
    ):
        self.num_simulations = num_simulations
        self.evaluator = evaluator
        self.select_score = select_score
        self.root_selector = root_selector
        self.rng = random.Random(seed)

    def run(self, root_state: GameState) -> Node:
        root = self.new_root(root_state)
        # self.num_simulations times calling self._simulate on a COPY of root_state.
        for _ in range(self.num_simulations):
            self._simulate(root, root_state)
        return root

    def new_root(self, root_state: GameState) -> Node:
        node = Node()
        self._expand(node, root_state)
        return node

    def simulate_root_action(self, root: Node, root_state: GameState, action: int) -> float:
        # one simulation forced through `action` at the root
                                                 
        state = root_state.apply_action(action)                                                # Apply `action` to root_state, move to root.children[action]
        
        action_node = root.children[action]
        node = action_node
        path = [root, node]                                                                    # start the path as [root, that child].

        # 1. SELECT: walk down from root while node is expanded and state not terminal.
        while not state.is_terminal() and node.is_expanded():                                  # At the root, use self.root_selector(root) if it is set; otherwise
            move = max(
              node.children,
              key=lambda move: self.select_score(node, node.children[move]),             # pick the child maximizing self.select_score(node, child).
            )

            state = state.apply_action(move)                                                 # Apply chosen move to `state`

            node = node.children[move]
            path.append(node)                                                                # keep a path of nodes.

        # 2. EVALUATE:
        if state.is_terminal():                                                                # terminal: value from perspective of state.to_play() (who would move next)
            value = float(state.reward(state.current_player))
        else:
            value = self._expand(node, state)

        # 3. BACKUP: self._backup(path, value)
        before = root.children[action].value_sum
        self._backup(path, value)

        # 4. Return the value from the ROOT player's perspective.
        after = action_node.value_sum
        return after - before

    def _simulate(self, root: Node, state: GameState) -> None:
        node = root
        path = [node]

        # 1. SELECT: walk down from root while node is expanded and state not terminal.
        while not state.is_terminal() and node.is_expanded():
              if node is root and self.root_selector is not None:                              # At the root, use self.root_selector(root) if it is set; otherwise
                  move = self.root_selector(root)
              else:
                move = max(
                    node.children,
                    key=lambda move: self.select_score(node, node.children[move]),             # pick the child maximizing self.select_score(node, child).
                )

              state = state.apply_action(move)                                                 # Apply chosen move to `state`

              node = node.children[move]
              path.append(node)                                                                # keep a path of nodes.

        # 2. EVALUATE:
        if state.is_terminal():                           # terminal: value from perspective of state.to_play() (who would move next)
            value = float(state.reward(state.current_player))
        else:
            value = self._expand(node, state)

        # 3. BACKUP: self._backup(path, value)
        self._backup(path, value)

    def _expand(self, node: Node, state: GameState) -> float:
        # Call self.evaluator(state)
        priors, value = self.evaluator(state)

        # Create one child per legal move with its prior and parent
        for move in state.legal_actions():
          node.children[move] = Node(
            prior = priors.get(move, 0.0),
            parent = node
          )

        # With its prior; return the value.
        return value

    def _backup(self, path: List[Node], value: float) -> None:                          #recording results in alternating pattern
        value = -value                              # start with -value for the leaf

        for node in reversed(path):                 # leaf node's value_sum uses the OPPOSITE perspective
          node.value_sum += value                   # flip the sign at each step up.
          value = -value
          node.visit_count += 1                     # Increment visit_count on every node in the path.

    def best_move(self, root: Node) -> int:
        if not root.children:
          raise ValueError("Root has no children.")                                                  # handles a root with no children

        max_visits = max(child.visit_count for child in root.children.values())                    # find the highest visit count among the root's children
        best_moves = [
            move for move, child in root.children.items()
            if child.visit_count == max_visits                                                     # keep the children with that count
        ]

        max_q = max(root.children[move].q() for move in best_moves)                                # keep the ones with the highest Q
        best_moves = [
            move for move in best_moves
            if root.children[move].q() == max_q
        ]

        return self.rng.choice(best_moves)                                                                         # use self.rng.choice to pick among whatever remains

    def visit_distribution(self, root: Node) -> Dict[int, float]:
        if not root.children:
          raise ValueError("Root has no children.")

        visit_counts = [child.visit_count for child in root.children.values()]                                     # visit counts normalized to probabilities.
        total_visits = sum(visit_counts)

        if total_visits == 0:
          return {move: 1.0 / len(root.children) for move in root.children.keys()}                                 # Guard against a total of zero

        return {move: count / total_visits for move, count in zip(root.children.keys(), visit_counts)}             # Normalize visit counts to probabilities

class StandardMCTSAgent(Agent):
    """Standard MCTS (UCT + random rollouts by default) as a tournament agent."""

    def __init__(
        self,
        num_simulations: int,
        seed: int | None = None,
        name: str | None = None,
        select_score: Callable[[Node, Node], float] = uct_score,
        evaluator_factory: Optional[Callable[[int], Evaluator]] = None,
    ):
        if select_score is puct_score:
            super().__init__(seed=seed, name=name or f"PUCT-{num_simulations}")
        else:
            super().__init__(seed=seed, name=name or f"UCT-{num_simulations}")                                        # call the base class so self.rng and self.name get set up:

        self.num_simulations = num_simulations                                                                    # store num_simulations and select_score on self
        self.select_score = select_score
        self.last_distribution = None
        self.evaluator_factory = evaluator_factory

    def select_action(self, state: GameState) -> int:
        
        move_seed = int(self.rng.integers(10**9))                                                                 # Generate a reproducible seed for this move.    

        if self.evaluator_factory is not None:
            evaluator = self.evaluator_factory(move_seed)
        else:
            evaluator = make_random_rollout_evaluator(random.Random(move_seed))
        
        #build a fresh MCTS
        search = MCTS(
          num_simulations = self.num_simulations,
          evaluator = evaluator,
          select_score = self.select_score,
          seed = move_seed,
        )


        # run the search on `state` and return search.best_move(root).
        root = search.run(state)
        self.last_distribution = search.visit_distribution(root)
        return search.best_move(root)
