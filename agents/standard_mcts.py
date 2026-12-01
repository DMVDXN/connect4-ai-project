"""

Standard MCTS (UCT/PUCT) and shared search components for the Connect Four project

"""

import math
import random
from typing import Callable, Dict, List, Optional, Protocol, Tuple


# ---------------------------------------------------------------------------
# Game-state interface
# ---------------------------------------------------------------------------
class GameState(Protocol):
    def copy(self) -> "GameState": ...
    def legal_moves(self) -> List[int]: ...      # columns 0..6
    def play(self, move: int) -> None: ...        # mutates in place
    def is_terminal(self) -> bool: ...
    def winner(self) -> Optional[int]: ...        # player id, or None for draw/ongoing
    def to_play(self) -> int: ...                 # player id whose turn it is


# An evaluator takes a state and returns (priors, value):
#   priors: dict move -> probability over legal moves
#   value:  float in [-1, 1] from the perspective of state.to_play()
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

# ---------------------------------------------------------------------------
# Leaf evaluators.
# ---------------------------------------------------------------------------
def make_random_rollout_evaluator(rng: random.Random) -> Evaluator:
    def evaluate(state: GameState) -> Tuple[Dict[int, float], float]:
        # 1. priors = uniform over state.legal_moves()
        legal_moves = state.legal_moves()
        priors = {m: 1 / len(legal_moves) for m in legal_moves} if legal_moves else {}        # Safety check for return an empty priors dictionary when there are no legal moves

        # 2. remember who is to move at the START (perspective player)
        perspective_player = state.to_play()

        # 3. on a COPY, play rng.choice(legal moves) until terminal
        state_copy = state.copy()

        while not state_copy.is_terminal():
            state_copy.play(rng.choice(state_copy.legal_moves()))

        # 4. value = +1 if perspective player won, -1 if lost, 0 if draw
        winner = state_copy.winner()

        if winner == perspective_player:
            value = 1.0                                # Win
        elif winner is None or winner == 0:
            value = 0.0                                # Draw
        else:
            value = -1.0                               # Loss

        return priors, value                           # Return Priors & W/L/D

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
        root = Node()
        # expand the root once (call self._expand), then loop
        self._expand(root, root_state)
        # self.num_simulations times calling self._simulate on a COPY of root_state.
        for _ in range(self.num_simulations):
            self._simulate(root, root_state.copy())
        return root

    def _simulate(self, root: Node, state: GameState) -> None:
        node = root
        path = [node]

        # 1. SELECT: walk down from root while node is expanded and state not terminal.
        while not state.is_terminal() and node.is_expanded():
              if node is root and self.root_selector is not None:                           # At the root, use self.root_selector(root) if it is set; otherwise
                  move = self.root_selector(root)
              else:
                move = max(
                    node.children,
                    key=lambda move: self.select_score(node, node.children[move]),             # pick the child maximizing self.select_score(node, child).
                )

              state.play(move)                                                              # Apply chosen move to `state`

              node = node.children[move]
              path.append(node)                                                             # keep a path of nodes.

        # 2. EVALUATE:
        if state.is_terminal():                           # terminal: value from perspective of state.to_play() (who would move next)
            winner = state.winner()
            if winner == state.to_play():                 # Win
                value = 1.0
            elif winner is None or winner == 0:           # Draw
                value = 0.0
            else:                                         # Loss
                value = -1.0
        else:
          value = self._expand(node,state)        # otherwise: value(W/L/D) = self._expand(leaf, state)

        # 3. BACKUP: self._backup(path, value)
        self._backup(path, value)

    def _expand(self, node: Node, state: GameState) -> float:
        # Call self.evaluator(state)
        priors, value = self.evaluator(state)

        # Create one child per legal move with its prior and parent
        for move in state.legal_moves():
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
