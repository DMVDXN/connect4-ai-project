"""

Plays full games with MCTS on both sides and records one training example
per move. make_search_factory builds the search for UCT (random rollouts)
or PUCT (with a network evaluator).

Self-play samples moves in proportion to visit counts for the first 16 moves (8 per player), then plays the most-visited move.

TrainingExample fields:
  state   the position before the move (a Connect4State)
  player  the player to move in that position (1 or -1)
  policy  7 floats, one per column, summing to 1 (0.0 for full columns)
  value   final result from `player`'s perspective: +1 win, -1 loss, 0 draw
  
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Dict, List

from environment import COLS, Connect4State
from agents.standard_mcts import (
    MCTS, Evaluator, make_random_rollout_evaluator, random_argmax, uct_score,
)

@dataclass
class TrainingExample:
    state: Connect4State
    player: int
    policy: List[float]
    value: float


def visit_policy_vector(distribution: Dict[int, float], num_actions: int = COLS) -> List[float]:
    # turn {column: probability} into a list of length num_actions.
    length = num_actions
    policy = [0.0] * length
    for column, probability in distribution.items():
        policy[column] = probability
    # Columns missing from the dictionary (full columns) get 0.0.
    return policy

def choose_self_play_move(
    distribution: Dict[int, float],
    move_number: int,
    exploration_moves: int,
    rng: random.Random,
) -> int:
    # pick the move to actually play.
    if move_number < exploration_moves:
        return rng.choices(list(distribution.keys()), weights=list(distribution.values()))[0]
    else:
        return random_argmax(distribution, rng)

def play_self_play_game(
    make_search: Callable[[int], MCTS],
    rng: random.Random,
    exploration_moves: int = 16,
    initial_state: Connect4State | None = None,
) -> List[TrainingExample]:

    # make_search(seed) returns a fresh MCTS. Build a new one each move with
    # seed = rng.randrange(10**9), so runs are reproducible from `rng`

    if initial_state is None:                                                             # state = initial_state, or Connect4State() if it is None.
        state = Connect4State()
    else:
        state = initial_state

    history = []
    move_number = 0

    while not state.is_terminal():                                                        # While the game is not over:
        search = make_search(rng.randrange(10**9))                                        # search = make_search(...); root = search.run(state)
        root = search.run(state)

        distribution = search.visit_distribution(root)                                    # distribution = search.visit_distribution(root)

        history.append((
          state,                                                                           # record (state, player to move, visit_policy_vector(distribution))
          state.current_player,
          visit_policy_vector(distribution),
        ))

        move = choose_self_play_move(distribution, move_number, exploration_moves, rng)   # move = choose_self_play_move(distribution, move_number, ...)

        state = state.apply_action(move)                                                  # state = state.apply_action(move)
        move_number += 1

    examples = []
    for saved_state, player, policy in history:
        examples.append(TrainingExample(saved_state, player = player, policy = policy, value = float(state.reward(player))))

    return examples

def generate_self_play_data(
    make_search: Callable[[int], MCTS],
    num_games: int,
    seed: int = 0,
    exploration_moves: int = 16,
) -> List[TrainingExample]:
    # play num_games games with one random.Random(seed) and return all their examples in a single list.
    rng = random.Random(seed)
    examples = []

    for _ in range(num_games):
        examples.extend(play_self_play_game(make_search = make_search, rng = rng, exploration_moves = exploration_moves))

    return examples

def make_search_factory(
    num_simulations: int,
    select_score: Callable = uct_score,
    evaluator_factory: Callable[[int], Evaluator] | None = None,
) -> Callable[[int], MCTS]:
    # define an inner function make_search        
    def make_search(seed: int) -> MCTS:   
        if evaluator_factory is not None:                                                  # pick the evaluator
            evaluator = evaluator_factory(seed)
        else:
            evaluator = make_random_rollout_evaluator(random.Random(seed))

        return MCTS(
            num_simulations = num_simulations, 
            evaluator = evaluator, 
            select_score = select_score, 
            seed = seed
        )

    return make_search
