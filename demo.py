"""Play Connect Four against any agent in the terminal.

    python demo.py                         # menu: pick an opponent
    python demo.py --agent minimax --depth 6
    python demo.py --agent mcts --budget 256 --first agent
    python demo.py --watch minimax mcts    # two agents play each other

Columns are numbered 1-7 on screen. Type q to quit.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Callable

from agents.base_agent import Agent
from environment import COLS, ROWS, Connect4State

# --- display -----------------------------------------------------------------

USE_COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None
if USE_COLOR and os.name == "nt":
    os.system("")  # turns on ANSI colors in the Windows console

RESET, BOLD, DIM = "\033[0m", "\033[1m", "\033[2m"
PIECE_COLOR = {1: "\033[91m", -1: "\033[93m"}  # red, yellow
PIECE_CHAR = {1: "X", -1: "O"}


def _paint(text: str, *codes: str) -> str:
    return "".join(codes) + text + RESET if USE_COLOR else text


def winning_cells(board) -> set[tuple[int, int]]:
    """Cells of the first four-in-a-row found, or an empty set."""
    for r in range(ROWS):
        for c in range(COLS):
            player = int(board[r, c])
            if player == 0:
                continue
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                cells = [(r + i * dr, c + i * dc) for i in range(4)]
                if all(0 <= rr < ROWS and 0 <= cc < COLS and board[rr, cc] == player
                       for rr, cc in cells):
                    return set(cells)
    return set()


def render(state: Connect4State, last_move: int | None = None) -> str:
    """The board as it looks standing up, columns labelled 1-7.

    The shared board array is stored top-to-bottom (row 0 is the top).

    The last piece played is shown in lowercase and the winning four are
    highlighted, so both stay visible without color.
    """
    board = state.board
    winners = winning_cells(board)
    last_cell = None
    if last_move is not None:
        filled = [r for r in range(ROWS) if board[r, last_move] != 0]
        if filled:
            last_cell = (min(filled), last_move)  # topmost piece = latest

    lines = []
    for r in range(ROWS):
        cells = []
        for c in range(COLS):
            player = int(board[r, c])
            if player == 0:
                cells.append(_paint(".", DIM))
                continue
            char = PIECE_CHAR[player]
            if (r, c) == last_cell and (r, c) not in winners:
                char = char.lower()
            codes = [PIECE_COLOR[player]]
            if (r, c) in winners:
                codes.append(BOLD + "\033[7m")  # reversed colors mark the winning four
            cells.append(_paint(char, *codes))
        lines.append("| " + " ".join(cells) + " |")
    lines.append("+" + "-" * (COLS * 2 + 1) + "+")
    lines.append("  " + " ".join(str(c + 1) for c in range(COLS)))
    return "\n".join(lines)


# --- agents --------------------------------------------------------------------

def make_agent(kind: str, budget: int = 128, depth: int = 6, seed: int | None = None) -> Agent:
    """Build an agent by short name: random, rule, minimax, mcts or gumbel."""
    kind = kind.lower()
    if kind == "random":
        from agents.reference_agents import RandomAgent
        return RandomAgent(seed=seed, name="Random")
    if kind in ("rule", "rules", "rulebased"):
        from agents.reference_agents import RuleBasedAgent
        return RuleBasedAgent(seed=seed, name="Rule-based")
    if kind == "minimax":
        from agents.minimax_agent import MinimaxAgent
        return MinimaxAgent(depth=depth, seed=seed, name=f"Minimax (depth {depth})")
    if kind in ("mcts", "uct"):
        from agents.standard_mcts import StandardMCTSAgent
        return StandardMCTSAgent(budget, seed=seed, name=f"MCTS ({budget} sims)")
    if kind == "gumbel":
        from agents.gumbel_mcts import GumbelMCTSAgent
        return GumbelMCTSAgent(budget, seed=seed, name=f"Gumbel MCTS ({budget} sims)")
    raise ValueError(f"unknown agent {kind!r}; choose random, rule, minimax, mcts or gumbel")


AGENT_MENU = [
    ("random", "Random - plays any legal move"),
    ("rule", "Rule-based - takes wins, blocks threats"),
    ("minimax", "Minimax - looks ahead with alpha-beta pruning"),
    ("mcts", "Standard MCTS - UCT with random rollouts"),
    ("gumbel", "Gumbel MCTS - Gumbel sampling and sequential halving at the root"),
]


# --- game loop -----------------------------------------------------------------

def parse_column(text: str, state: Connect4State) -> int | None:
    """Turn the player's input (1-7) into a column index, or None if invalid."""
    text = text.strip()
    if not text.isdigit():
        return None
    column = int(text) - 1
    return column if column in state.legal_actions() else None


Player = Callable[[Connect4State], int]


def human_player(read: Callable[[str], str] = input) -> Player:
    def choose(state: Connect4State) -> int:
        open_cols = ", ".join(str(c + 1) for c in state.legal_actions())
        while True:
            text = read(f"Your move ({open_cols}, q to quit): ")
            if text.strip().lower() in ("q", "quit", "exit"):
                raise KeyboardInterrupt
            column = parse_column(text, state)
            if column is not None:
                return column
            print("  That column is full or not on the board. Try again.")
    return choose


def agent_player(agent: Agent, delay: float = 0.0) -> Player:
    def choose(state: Connect4State) -> int:
        print(f"{agent.name} is thinking...", end="", flush=True)
        start = time.perf_counter()
        action = agent.select_action(state)
        elapsed = time.perf_counter() - start
        if elapsed < delay:
            time.sleep(delay - elapsed)
        print(f" plays column {action + 1} ({elapsed:.2f}s)")
        return action
    return choose


def play(players: dict[int, tuple[str, Player]], clear: bool = True) -> int:
    """Play one game. `players` maps 1 / -1 to (label, move function).

    Returns the winning player (1 or -1), or 0 for a draw.
    """
    state = Connect4State()
    last_move = None
    while True:
        if clear and USE_COLOR:
            print("\033[2J\033[H", end="")
        print()
        for p in (1, -1):
            print(f"  {_paint(PIECE_CHAR[p], PIECE_COLOR[p], BOLD)} = {players[p][0]}")
        print()
        print(render(state, last_move))
        print()
        if state.is_terminal():
            break
        label, choose = players[state.current_player]
        last_move = choose(state)
        state = state.apply_action(last_move)

    winner = state.winner()
    if winner:
        print(_paint(f"{players[winner][0]} wins!", BOLD))
    else:
        print(_paint("Draw - the board is full.", BOLD))
    return winner


def pick_from_menu(read: Callable[[str], str] = input) -> str:
    print("\nChoose your opponent:")
    for i, (_, description) in enumerate(AGENT_MENU, 1):
        print(f"  {i}. {description}")
    while True:
        text = read("Opponent (1-4): ").strip()
        if text.isdigit() and 1 <= int(text) <= len(AGENT_MENU):
            return AGENT_MENU[int(text) - 1][0]
        print("  Enter a number from 1 to 4.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Play Connect Four against an agent.")
    parser.add_argument("--agent", help="random, rule, minimax, mcts or gumbel (menu if omitted)")
    parser.add_argument("--first", choices=["human", "agent", "ask"], default="ask",
                        help="who moves first")
    parser.add_argument("--budget", type=int, default=128, help="MCTS simulations per move")
    parser.add_argument("--depth", type=int, default=6, help="minimax search depth")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--watch", nargs=2, metavar=("AGENT1", "AGENT2"),
                        help="watch two agents play each other instead")
    parser.add_argument("--delay", type=float, default=0.6,
                        help="minimum seconds per agent move, so games are watchable")
    args = parser.parse_args(argv)

    try:
        if args.watch:
            a, b = (make_agent(k, args.budget, args.depth, args.seed) for k in args.watch)
            if a.name == b.name:
                a.name, b.name = f"{a.name} #1", f"{b.name} #2"
            play({1: (a.name, agent_player(a, args.delay)),
                  -1: (b.name, agent_player(b, args.delay))})
            return

        kind = args.agent or pick_from_menu()
        agent = make_agent(kind, args.budget, args.depth, args.seed)
        while True:
            first = args.first
            if first == "ask":
                answer = input("Do you want to go first? [Y/n]: ").strip().lower()
                first = "agent" if answer.startswith("n") else "human"
            you = ("You", human_player())
            them = (agent.name, agent_player(agent, args.delay))
            players = {1: you, -1: them} if first == "human" else {1: them, -1: you}
            agent.reset()
            play(players)
            if not input("\nPlay again? [y/N]: ").strip().lower().startswith("y"):
                break
    except (KeyboardInterrupt, EOFError):
        print("\nBye!")


if __name__ == "__main__":
    main()
