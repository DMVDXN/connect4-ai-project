"""Self-play training loop (Role 4): connects Role 2's self-play to Role 1's network.

Each iteration:
  1. play self-play games with PUCT guided by the current network,
  2. add their examples to a replay window holding the last few iterations,
  3. train the network on the window,
  4. save a checkpoint.

The untrained network is saved as iteration 0, so trained-vs-initial
comparisons always have a starting point. Run one seed from the repo root:

    python -m training.loop --seed 0
    python -m training.loop --seed 0 --resume     # continue after a stop

Checkpoints go to checkpoints/seed<N>/ (git-ignored; share them via Drive):
iter_000.pt, iter_001.pt, ..., latest.pt, plus log.csv with losses and timings.
"""

from __future__ import annotations

import argparse
import csv
import time
from collections import deque
from collections.abc import Sequence
from pathlib import Path

import torch

from agents.self_play import generate_self_play_data, make_search_factory
from agents.standard_mcts import puct_score
from network.model import NetworkConfig, PolicyValueNet, make_network_evaluator
from network.training import (
    load_checkpoint,
    make_optimizer,
    save_checkpoint,
    train_on_examples,
)

LOG_FIELDS = ["iteration", "games", "examples", "window_examples",
              "loss", "policy_loss", "value_loss", "self_play_sec", "train_sec"]


def run(
    seed: int = 0,
    iterations: int = 20,
    games: int = 100,
    simulations: int = 64,
    epochs: int = 2,
    batch_size: int = 64,
    window: int = 5,
    lr: float = 1e-3,
    exploration_moves: int = 16,
    out_dir: str | Path | None = None,
    resume: bool = False,
    config: NetworkConfig | None = None,
    log=print,
) -> Path:
    """Train one seed. Returns the checkpoint folder."""
    out = Path(out_dir) if out_dir is not None else Path("checkpoints") / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "log.csv"
    settings = dict(seed=seed, games=games, simulations=simulations, epochs=epochs,
                    batch_size=batch_size, window=window, lr=lr,
                    exploration_moves=exploration_moves)

    if resume and (out / "latest.pt").exists():
        net, payload = load_checkpoint(out / "latest.pt")
        optimizer = make_optimizer(net, lr=lr)
        if "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        start = payload["iteration"] + 1
        log(f"Resuming seed {seed} from iteration {payload['iteration']} "
            "(replay window starts empty)")
    else:
        torch.manual_seed(seed)
        net = PolicyValueNet(config or NetworkConfig())
        optimizer = make_optimizer(net, lr=lr)
        save_checkpoint(out / "iter_000.pt", net, optimizer, iteration=0, **settings)
        save_checkpoint(out / "latest.pt", net, optimizer, iteration=0, **settings)
        with log_path.open("w", newline="") as f:
            csv.DictWriter(f, fieldnames=LOG_FIELDS).writeheader()
        start = 1

    replay: deque[list] = deque(maxlen=window)
    for it in range(start, iterations + 1):
        # 1. Self-play with the current network (frozen during the games).
        net.eval()
        evaluator = make_network_evaluator(net)
        make_search = make_search_factory(simulations, puct_score, lambda _s: evaluator)
        t0 = time.perf_counter()
        new = generate_self_play_data(make_search, games, seed=seed * 100_000 + it,
                                      exploration_moves=exploration_moves)
        self_play_sec = time.perf_counter() - t0

        # 2-3. Train on the last `window` iterations of games.
        replay.append(new)
        data = [ex for batch in replay for ex in batch]
        t0 = time.perf_counter()
        history = train_on_examples(net, optimizer, data, epochs=epochs,
                                    batch_size=batch_size, seed=seed * 100_000 + it)
        train_sec = time.perf_counter() - t0

        # 4. Save.
        save_checkpoint(out / f"iter_{it:03d}.pt", net, optimizer, iteration=it, **settings)
        save_checkpoint(out / "latest.pt", net, optimizer, iteration=it, **settings)
        row = {"iteration": it, "games": games, "examples": len(new),
               "window_examples": len(data), **history[-1],
               "self_play_sec": round(self_play_sec, 1), "train_sec": round(train_sec, 1)}
        with log_path.open("a", newline="") as f:
            csv.DictWriter(f, fieldnames=LOG_FIELDS).writerow(row)
        log(f"[seed {seed}] iteration {it}/{iterations}: {len(new)} examples, "
            f"loss {row['loss']:.3f} (policy {row['policy_loss']:.3f}, "
            f"value {row['value_loss']:.3f}), self-play {self_play_sec:.0f}s, "
            f"train {train_sec:.0f}s")
    return out


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Self-play training for one seed.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--iterations", type=int, default=20)
    p.add_argument("--games", type=int, default=100, help="self-play games per iteration")
    p.add_argument("--simulations", type=int, default=64, help="PUCT simulations per move")
    p.add_argument("--epochs", type=int, default=2, help="passes over the window per iteration")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--window", type=int, default=5, help="iterations of games kept for training")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--threads", type=int, default=None,
                   help="torch CPU threads; use 1 or 2 when running seeds in parallel")
    p.add_argument("--out-dir", default=None, help="default: checkpoints/seed<N>")
    p.add_argument("--resume", action="store_true", help="continue from latest.pt")
    a = p.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    run(seed=a.seed, iterations=a.iterations, games=a.games, simulations=a.simulations,
        epochs=a.epochs, batch_size=a.batch_size, window=a.window, lr=a.lr,
        out_dir=a.out_dir, resume=a.resume)


if __name__ == "__main__":
    main()
