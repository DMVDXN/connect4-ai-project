"""Head-to-head comparisons across simulation budgets.

For each budget, two agents built at that budget play every shared opening
from both sides. The main experiment is Gumbel MCTS against standard MCTS,
with and without the network.

    sweep = budget_sweep(
        make_a=lambda b: GumbelAgent(b, name=f"Gumbel-{b}"),
        make_b=lambda b: StandardMCTSAgent(b, name=f"UCT-{b}"),
        openings=generate_openings(),
    )
    save_sweep_csv(sweep, "results/gumbel_vs_uct.csv")
"""

from __future__ import annotations

import csv
from collections.abc import Callable, Sequence
from dataclasses import asdict, fields
from pathlib import Path

from agents.base_agent import Agent
from evaluation.evaluate import GameRecord, play_match
from evaluation.openings import Opening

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
