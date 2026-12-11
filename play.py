"""
Live demo: a human plays Connect Four against any team agent.

"""

from __future__ import annotations

import argparse
import time
from typing import Callable, Dict, Optional

from environment import Connect4State
from agents.base_agent import Agent
from agents.standard_mcts import StandardMCTSAgent, puct_score
from agents.minimax_agent import MinimaxAgent
from agents.reference_agents import RandomAgent, RuleBasedAgent

# ---------------------------------------------------------------------------
# Choosing the opponent
# ---------------------------------------------------------------------------
AGENT_CHOICES = ["uct", "puct", "gumbel", "gumbel-net", "minimax", "rule", "random"]


def make_agent(kind: str, num_simulations: int, seed: Optional[int], depth: int = 6, checkpoint: Optional[str] = None) -> Agent:
    # return the agent named by `kind`.
    agent = None
    if kind == "uct":
        agent = StandardMCTSAgent(num_simulations=num_simulations, seed=seed)
    elif kind == "puct":
        if checkpoint is None:
            raise ValueError("--checkpoint is required for the puct agent")

        from network.model import make_network_evaluator 
        from network.training import load_checkpoint

        net, _ = load_checkpoint(checkpoint)
        return StandardMCTSAgent(
            num_simulations=num_simulations,
            seed=seed,
            select_score=puct_score,
            evaluator_factory=lambda move_seed: make_network_evaluator(net)
        )
    elif kind == "gumbel":
        from agents.gumbel_mcts import GumbelMCTSAgent
        return GumbelMCTSAgent(simulation_budget=num_simulations, seed=seed)
    elif kind == "gumbel-net":
        if checkpoint is None:
            raise ValueError("--checkpoint is required for the gumbel-net agent")
        from agents.gumbel_mcts import GumbelMCTSAgent
        from network.model import make_network_evaluator
        from network.training import load_checkpoint
        net, _ = load_checkpoint(checkpoint)
        return GumbelMCTSAgent(
            simulation_budget=num_simulations,
            seed=seed,
            evaluator_factory=lambda move_seed: make_network_evaluator(net),
        )
    elif kind == "minimax":
        agent = MinimaxAgent(depth=depth, seed=seed, name=f"Minimax-d{depth}")
    elif kind == "rule":
        return RuleBasedAgent(seed=seed, name="Rule-based")
    elif kind == "random":
        return RandomAgent(seed=seed, name="Random")
    else:
        raise ValueError(f"Unknown agent kind: {kind}")

    return agent

# ---------------------------------------------------------------------------
# Human input
# ---------------------------------------------------------------------------
def ask_human_move(
    state: Connect4State,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[[str], None] = print,
) -> int:

    while True:
      text = input_fn("Your move (0-6): ")                                         # ask for input

      try:
        move = int(text)
      except ValueError:
        print_fn("Please enter a whole number.")                                   # check input for whole number
        continue

      if move not in state.legal_actions():                                        # column is not in state.legal_actions()
        print_fn(f"Invalid Move. Legal columns:{state.legal_actions()}")           # say which columns are legal and ask again
        continue

      return move

# ---------------------------------------------------------------------------
# Agent move
# ---------------------------------------------------------------------------
def agent_move(agent: Agent, state: Connect4State) -> tuple[int, Optional[Dict[int, float]]]:
    # ask the agent for its move, and fetch its thinking
    move = agent.select_action(state)
    distribution = getattr(agent, "last_distribution", None)
    return move, distribution

def format_thinking(distribution: Dict[int, float]) -> str:
    # turn the visit distribution into one readable line, e.g.

    columns = sorted(distribution.keys())

    formatted = [
        f"col {column}: {distribution[column]:.0%}"
        for column in columns
    ]

    return "  ".join(formatted)


# ---------------------------------------------------------------------------
# The game
# ---------------------------------------------------------------------------
def play_game(
    agent: Agent,
    human_first: bool = True,
    show_thinking: bool = False,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[[str], None] = print,
     display=None,
) -> Connect4State:
    # play game against `agent` and return the final state.
    state = Connect4State()
    human_player = 1 if human_first else -1

    while not state.is_terminal():
      (print_fn(str(state)))

      if state.current_player == human_player:
        move = ask_human_move(state, input_fn, print_fn)
      else:
        start_time = time.perf_counter()
        move, distribution = agent_move(agent, state)
        elapsed_time = time.perf_counter() - start_time

        print_fn(
          f"{agent.name} chose column {move} "
          f"Time taken: {elapsed_time:.3f}seconds"
        )

        if show_thinking and distribution is not None:
          print_fn(format_thinking(distribution))

      state = state.apply_action(move)
      if display is not None:
        display.show_move(move)
    
    print_fn(str(state))

    reward = state.reward(human_player)

    if reward == 1:
      print_fn("You win!")
    elif reward == -1:
      print_fn("You lose :(")
    else:
      print_fn("It's a draw!")

    return state

def main() -> None:
    parser = argparse.ArgumentParser(description="Play Connect Four against a team agent.")
    parser.add_argument("--agent", choices=AGENT_CHOICES, default="uct", help="which agent to play")
    parser.add_argument("--second", action="store_true", help="let the agent move first")
    parser.add_argument("--simulations", type=int, default=256, help="agent search budget per move")
    parser.add_argument("--show-thinking", action="store_true", help="print the agent's visit distribution")
    parser.add_argument("--seed", type=int, default=None, help="seed for a reproducible agent")
    parser.add_argument("--depth", type=int, default=6, help="search depth for the minimax agent")
    parser.add_argument("--checkpoint", default=None, help="saved network file for the puct agent")
    parser.add_argument("--board", action="store_true", help=" also show the game in PettingZoo's window")

    args = parser.parse_args()
    if args.agent in ("puct", "gumbel-net") and args.checkpoint is None:
        parser.error("--checkpoint is required for network agents")

    agent = make_agent(args.agent, args.simulations, args.seed, args.depth, args.checkpoint)
    print(f"Connect Four vs. {agent.name}. Columns are numbered 0-6. Ctrl+C to quit.\n")
    try:
        while True:
            display = None
            if args.board:
                from pettingzoo_board import PettingZooBoard
                display = PettingZooBoard()
            play_game(agent, human_first=not args.second,
                show_thinking=args.show_thinking, display=display)
            if display is not None:
                input("Press Enter to close the board window...")
                display.close()
            if input("\nPlay again? (y/n): ").strip().lower() != "y":
                break
    except (KeyboardInterrupt, EOFError):
        print("\nThanks for playing!")

if __name__ == "__main__":
    main()
