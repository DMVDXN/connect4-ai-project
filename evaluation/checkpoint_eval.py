"""Trained-versus-initial checkpoint evaluation.

For each training seed, the same search (PUCT and Gumbel, both at the same
budget) plays with the trained network against itself with the untrained
network, over every shared opening from both sides. A score well above 50%
means training made the search stronger. From the repo root:

    python -m evaluation.checkpoint_eval --out results/trained_vs_initial.csv

Writes one row per game, with the seed and search method.
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Callable, Sequence
from dataclasses import asdict, fields
from pathlib import Path

from agents.base_agent import Agent
from evaluation.evaluate import GameRecord, play_match
from evaluation.openings import generate_openings

SEARCHES = ("PUCT", "Gumbel")


def make_searcher(search: str, net, budget: int, name: str, seed: int = 0) -> Agent:
    from agents.gumbel_mcts import GumbelMCTSAgent
    from agents.standard_mcts import StandardMCTSAgent, puct_score
    from network.model import make_network_evaluator

    factory = lambda _s: make_network_evaluator(net)
    if search == "PUCT":
        return StandardMCTSAgent(num_simulations=budget, select_score=puct_score,
                                 evaluator_factory=factory, seed=seed, name=name)
    if search == "Gumbel":
        return GumbelMCTSAgent(simulation_budget=budget, evaluator_factory=factory,
                               seed=seed, name=name)
    raise ValueError(f"unknown search {search!r}")


def trained_vs_initial(
    initial: str | Path,
    trained: str | Path,
    budget: int = 128,
    searches: Sequence[str] = SEARCHES,
    num_openings: int = 25,
    progress: Callable[[str, GameRecord], None] | None = None,
) -> dict[str, list[GameRecord]]:
    """`{search: games}`. Agents are named "<search>-trained" and "<search>-initial"."""
    from network.training import load_checkpoint

    net_initial, _ = load_checkpoint(initial)
    net_trained, _ = load_checkpoint(trained)
    openings = generate_openings(num_openings=num_openings)
    results = {}
    for search in searches:
        a = make_searcher(search, net_trained, budget, f"{search}-trained", seed=0)
        b = make_searcher(search, net_initial, budget, f"{search}-initial", seed=1)
        callback = (lambda r, s=search: progress(s, r)) if progress else None
        results[search] = play_match(a, b, openings, callback)
    return results


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Trained vs. initial checkpoint for each seed.")
    p.add_argument("--checkpoints", default="checkpoints", help="folder holding seed<N>/")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--final", default="iter_020.pt", help="trained checkpoint file name")
    p.add_argument("--budget", type=int, default=128)
    p.add_argument("--openings", type=int, default=25)
    p.add_argument("--out", default="results/trained_vs_initial.csv")
    a = p.parse_args(argv)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    names = ["seed", "search", "budget"] + [f.name for f in fields(GameRecord)]
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=names)
        writer.writeheader()
        for seed in a.seeds:
            folder = Path(a.checkpoints) / f"seed{seed}"
            results = trained_vs_initial(folder / "iter_000.pt", folder / a.final,
                                         a.budget, num_openings=a.openings)
            for search, records in results.items():
                score = sum(1.0 if r.winner == f"{search}-trained" else 0.5 if not r.winner
                            else 0.0 for r in records) / len(records)
                print(f"seed {seed} {search}: trained scores {score:.0%} "
                      f"over {len(records)} games", flush=True)
                for r in records:
                    writer.writerow({"seed": seed, "search": search, "budget": a.budget,
                                     **asdict(r)})
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
