"""Game runner and round-robin tournament.

Agents play from each shared opening twice, once on each side, so both agents
move first equally often. Every game is recorded as one row, and the rows can
be summarized into win/draw/loss counts or written to CSV.

Run the default tournament from the repo root:

    python -m evaluation.evaluate --out results/round_robin.csv
"""

from __future__ import annotations

import argparse
import csv
import itertools
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from agents.base_agent import Agent
from evaluation.openings import Opening, generate_openings, opening_state


@dataclass(frozen=True)
class GameRecord:
    """The outcome of one game.

    `first` moves first from the opening position and `second` replies.
    `winner` is the winning agent's name, or "" for a draw.
    """

    opening_id: int
    opening: str
    first: str
    second: str
    winner: str
    num_moves: int
    seconds: float

    @property
    def is_draw(self) -> bool:
        return self.winner == ""

    def score_for(self, name: str) -> float:
        """1 for a win, 0.5 for a draw, 0 for a loss, from `name`'s side."""
        if name not in (self.first, self.second):
            raise ValueError(f"{name!r} did not play in this game")
        if self.is_draw:
            return 0.5
        return 1.0 if self.winner == name else 0.0


def play_game(
    first: Agent,
    second: Agent,
    opening: Opening = (),
    opening_id: int = -1,
) -> GameRecord:
    """Play one game from `opening`, with `first` to move next.

    Raises ValueError if an agent returns an illegal move, since that is a bug
    in the agent rather than a game result.
    """
    state = opening_state(opening)
    first.reset()
    second.reset()
    # Map whichever player is to move after the opening to `first`.
    players = {state.current_player: first, -state.current_player: second}

    start = time.perf_counter()
    moves = 0
    while not state.is_terminal():
        agent = players[state.current_player]
        action = agent.select_action(state)
        if action not in state.legal_actions():
            raise ValueError(
                f"{agent.name} chose illegal action {action!r} in\n{state}"
            )
        state = state.apply_action(int(action))
        moves += 1
    elapsed = time.perf_counter() - start

    winning_player = state.winner()
    winner = players[winning_player].name if winning_player != 0 else ""
    return GameRecord(
        opening_id=opening_id,
        opening="".join(str(c) for c in opening),
        first=first.name,
        second=second.name,
        winner=winner,
        num_moves=moves,
        seconds=round(elapsed, 4),
    )


def play_match(
    agent_a: Agent,
    agent_b: Agent,
    openings: Sequence[Opening],
    progress: Callable[[GameRecord], None] | None = None,
) -> list[GameRecord]:
    """Play every opening twice between two agents, swapping sides."""
    if agent_a.name == agent_b.name:
        raise ValueError(f"both agents are named {agent_a.name!r}; names must differ")
    records = []
    for opening_id, opening in enumerate(openings):
        for first, second in ((agent_a, agent_b), (agent_b, agent_a)):
            record = play_game(first, second, opening, opening_id)
            records.append(record)
            if progress:
                progress(record)
    return records


def round_robin(
    agents: Sequence[Agent],
    openings: Sequence[Opening],
    progress: Callable[[GameRecord], None] | None = None,
) -> list[GameRecord]:
    """Play every unique pair of agents with `play_match`."""
    names = [agent.name for agent in agents]
    duplicates = {n for n in names if names.count(n) > 1}
    if duplicates:
        raise ValueError(f"agent names must be unique, got duplicates: {sorted(duplicates)}")

    records = []
    for agent_a, agent_b in itertools.combinations(agents, 2):
        records.extend(play_match(agent_a, agent_b, openings, progress))
    return records


def tally(records: Sequence[GameRecord]) -> dict[str, dict[str, int]]:
    """Total wins, draws, losses and games for each agent."""
    totals: dict[str, dict[str, int]] = {}
    for record in records:
        for name in (record.first, record.second):
            row = totals.setdefault(name, {"wins": 0, "draws": 0, "losses": 0, "games": 0})
            row["games"] += 1
            if record.is_draw:
                row["draws"] += 1
            elif record.winner == name:
                row["wins"] += 1
            else:
                row["losses"] += 1
    return totals


def pairwise_tally(records: Sequence[GameRecord]) -> dict[tuple[str, str], dict[str, int]]:
    """Wins, draws, losses and games for each (agent, opponent) pair."""
    totals: dict[tuple[str, str], dict[str, int]] = {}
    for record in records:
        for name, opponent in ((record.first, record.second), (record.second, record.first)):
            row = totals.setdefault(
                (name, opponent), {"wins": 0, "draws": 0, "losses": 0, "games": 0}
            )
            row["games"] += 1
            if record.is_draw:
                row["draws"] += 1
            elif record.winner == name:
                row["wins"] += 1
            else:
                row["losses"] += 1
    return totals


def save_csv(records: Sequence[GameRecord], path: str | Path) -> Path:
    """Write one row per game to `path`, creating parent folders."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[field.name for field in fields(GameRecord)])
        writer.writeheader()
        for record in records:
            writer.writerow(asdict(record))
    return path


def load_csv(path: str | Path) -> list[GameRecord]:
    """Read records written by `save_csv`."""
    with Path(path).open(newline="") as f:
        return [
            GameRecord(
                opening_id=int(row["opening_id"]),
                opening=row["opening"],
                first=row["first"],
                second=row["second"],
                winner=row["winner"],
                num_moves=int(row["num_moves"]),
                seconds=float(row["seconds"]),
            )
            for row in csv.DictReader(f)
        ]


def default_agents(
    budget: int = 128, depth: int = 6, seed: int = 0, checkpoint: str | None = None
) -> list[Agent]:
    """Every agent in the tournament.

    The network-guided agents (Gumbel+net, PUCT+net, plain policy) are only
    included when a trained `checkpoint` is given.
    """
    from agents.gumbel_mcts import GumbelMCTSAgent
    from agents.minimax_agent import MinimaxAgent
    from agents.reference_agents import RandomAgent, RuleBasedAgent
    from agents.standard_mcts import StandardMCTSAgent

    agents: list[Agent] = [
        RandomAgent(seed=seed, name="Random"),
        RuleBasedAgent(seed=seed + 1, name="RuleBased"),
        MinimaxAgent(depth=depth, seed=seed + 2, name=f"Minimax-d{depth}"),
        StandardMCTSAgent(num_simulations=budget, seed=seed + 3, name=f"UCT-{budget}"),
        GumbelMCTSAgent(simulation_budget=budget, seed=seed + 4, name=f"Gumbel-{budget}"),
    ]
    if checkpoint is not None:
        agents += network_agents(checkpoint, budget, seed + 5)
    return agents


def network_agents(checkpoint: str, budget: int = 128, seed: int = 0) -> list[Agent]:
    """Agents guided by a trained policy/value network. Needs torch."""
    from agents.gumbel_mcts import GumbelMCTSAgent
    from agents.network_agent import NetworkPolicyAgent
    from agents.standard_mcts import StandardMCTSAgent, puct_score
    from network.model import make_network_evaluator
    from network.training import load_checkpoint

    net, _ = load_checkpoint(checkpoint)
    factory = lambda _seed: make_network_evaluator(net)
    return [
        NetworkPolicyAgent(net, seed=seed, name="Policy"),
        StandardMCTSAgent(num_simulations=budget, select_score=puct_score,
                          evaluator_factory=factory, seed=seed + 1, name=f"PUCT-net-{budget}"),
        GumbelMCTSAgent(simulation_budget=budget, evaluator_factory=factory,
                        seed=seed + 2, name=f"Gumbel-net-{budget}"),
    ]


def print_summary(records: Sequence[GameRecord]) -> None:
    print(f"\n{'agent':<16}{'W':>6}{'D':>6}{'L':>6}{'games':>8}{'score':>8}")
    rows = sorted(
        tally(records).items(),
        key=lambda item: -(item[1]["wins"] + 0.5 * item[1]["draws"]) / item[1]["games"],
    )
    for name, row in rows:
        score = (row["wins"] + 0.5 * row["draws"]) / row["games"]
        print(
            f"{name:<16}{row['wins']:>6}{row['draws']:>6}{row['losses']:>6}"
            f"{row['games']:>8}{score:>8.3f}"
        )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the round-robin tournament.")
    parser.add_argument("--openings", type=int, default=25, help="number of openings")
    parser.add_argument("--opening-seed", type=int, default=None, help="seed for openings")
    parser.add_argument("--budget", type=int, default=128, help="MCTS simulations per move")
    parser.add_argument("--depth", type=int, default=6, help="minimax search depth")
    parser.add_argument("--seed", type=int, default=0, help="base seed for agents")
    parser.add_argument("--out", default="results/round_robin.csv", help="CSV output path")
    parser.add_argument("--checkpoint", default=None,
                        help="trained network checkpoint; adds the network-guided agents")
    args = parser.parse_args(argv)

    opening_kwargs = {"num_openings": args.openings}
    if args.opening_seed is not None:
        opening_kwargs["seed"] = args.opening_seed
    openings = generate_openings(**opening_kwargs)
    agents = default_agents(args.budget, args.depth, args.seed, args.checkpoint)

    total = len(agents) * (len(agents) - 1) // 2 * len(openings) * 2
    done = 0

    def progress(record: GameRecord) -> None:
        nonlocal done
        done += 1
        result = record.winner or "draw"
        print(f"[{done}/{total}] {record.first} vs {record.second} "
              f"(opening {record.opening_id}): {result}", flush=True)

    records = round_robin(agents, openings, progress)
    path = save_csv(records, args.out)
    print_summary(records)
    print(f"\nWrote {len(records)} games to {path}")


if __name__ == "__main__":
    main()
