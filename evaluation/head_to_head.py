"""Head-to-head comparisons across simulation budgets.

For each budget, two agents built at that budget play every shared opening
from both sides. The main experiment is Gumbel MCTS against standard MCTS,
with and without the network. From the repo root:

    python -m evaluation.head_to_head --out results/gumbel_vs_uct.csv
    python -m evaluation.head_to_head --checkpoint ckpt.pt --out results/gumbel_vs_puct_net.csv

Without a checkpoint, Gumbel plays standard MCTS (UCT, random rollouts). With
one, both sides use the same frozen network and PUCT below the root.
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Callable, Sequence
from dataclasses import asdict, fields
from pathlib import Path

from agents.base_agent import Agent
from evaluation.evaluate import GameRecord, play_match
from evaluation.openings import Opening, generate_openings

BUDGETS = (2, 4, 8, 16, 32, 64, 128, 256)

# budget -> (name of agent A at that budget, games played at that budget)
Sweep = dict[int, tuple[str, list[GameRecord]]]


def budget_sweep(
    make_a: Callable[[int], Agent],
    make_b: Callable[[int], Agent],
    openings: Sequence[Opening],
    budgets: Sequence[int] = BUDGETS,
    progress: Callable[[int, GameRecord], None] | None = None,
) -> Sweep:
    """Play A against B at every budget. Scores are later read from A's side."""
    sweep: Sweep = {}
    for budget in budgets:
        agent_a, agent_b = make_a(budget), make_b(budget)
        callback = (lambda r, b=budget: progress(b, r)) if progress else None
        sweep[budget] = (agent_a.name, play_match(agent_a, agent_b, openings, callback))
    return sweep


def save_sweep_csv(sweep: Sweep, path: str | Path) -> Path:
    """One row per game, with the budget and which agent is A."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    names = ["budget", "agent_a"] + [f.name for f in fields(GameRecord)]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=names)
        writer.writeheader()
        for budget, (agent_a, records) in sorted(sweep.items()):
            for r in records:
                writer.writerow({"budget": budget, "agent_a": agent_a, **asdict(r)})
    return path


def load_sweep_csv(path: str | Path) -> Sweep:
    sweep: Sweep = {}
    with Path(path).open(newline="") as f:
        for row in csv.DictReader(f):
            budget = int(row["budget"])
            record = GameRecord(
                opening_id=int(row["opening_id"]),
                opening=row["opening"],
                first=row["first"],
                second=row["second"],
                winner=row["winner"],
                num_moves=int(row["num_moves"]),
                seconds=float(row["seconds"]),
            )
            sweep.setdefault(budget, (row["agent_a"], []))[1].append(record)
    return sweep


def matchup(checkpoint: str | None = None, seed: int = 0):
    """`(make_a, make_b)`: Gumbel vs. standard MCTS, with or without a network."""
    from agents.gumbel_mcts import GumbelMCTSAgent
    from agents.standard_mcts import StandardMCTSAgent, puct_score

    if checkpoint is None:
        return (
            lambda b: GumbelMCTSAgent(simulation_budget=b, seed=seed, name=f"Gumbel-{b}"),
            lambda b: StandardMCTSAgent(num_simulations=b, seed=seed + 1, name=f"UCT-{b}"),
        )

    from network.model import make_network_evaluator
    from network.training import load_checkpoint

    net, _ = load_checkpoint(checkpoint)
    factory = lambda _seed: make_network_evaluator(net)
    return (
        lambda b: GumbelMCTSAgent(simulation_budget=b, evaluator_factory=factory,
                                  seed=seed, name=f"Gumbel-net-{b}"),
        lambda b: StandardMCTSAgent(num_simulations=b, select_score=puct_score,
                                    evaluator_factory=factory, seed=seed + 1,
                                    name=f"PUCT-net-{b}"),
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Gumbel vs. standard MCTS budget sweep.")
    parser.add_argument("--budgets", type=int, nargs="+", default=list(BUDGETS))
    parser.add_argument("--openings", type=int, default=25, help="number of openings")
    parser.add_argument("--checkpoint", default=None,
                        help="trained network checkpoint; compares the network-guided versions")
    parser.add_argument("--seed", type=int, default=0, help="base seed for agents")
    parser.add_argument("--out", default="results/gumbel_vs_uct.csv", help="CSV output path")
    args = parser.parse_args(argv)

    openings = generate_openings(num_openings=args.openings)
    make_a, make_b = matchup(args.checkpoint, args.seed)

    def progress(budget: int, record: GameRecord) -> None:
        print(f"[budget {budget}] {record.first} vs {record.second} "
              f"(opening {record.opening_id}): {record.winner or 'draw'}", flush=True)

    sweep = budget_sweep(make_a, make_b, openings, args.budgets, progress)
    path = save_sweep_csv(sweep, args.out)
    print(f"\nWrote {sum(len(r) for _, r in sweep.values())} games to {path}")


if __name__ == "__main__":
    main()
