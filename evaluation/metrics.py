"""Metrics computed from game records: Elo ratings with confidence intervals.

Elo is fitted to all games at once (a Bradley-Terry maximum-likelihood fit),
not updated game by game, so the ratings do not depend on the order in which
games were played. A draw counts as half a win for each side.

An agent that wins or loses every game would get an infinite rating, so each
pair of agents that actually played gets `prior_draws` virtual draws added.
This pulls extreme ratings in slightly and keeps every rating finite.

Confidence intervals come from a bootstrap that resamples openings, not single
games. Both games from one opening (one per side) stay together, so the
interval respects the paired design.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence

import numpy as np

from evaluation.evaluate import GameRecord

ELO_SCALE = 400 / math.log(10)


def fit_elo(
    records: Sequence[GameRecord],
    anchor: str | None = None,
    prior_draws: float = 1.0,
    max_iter: int = 10_000,
    tol: float = 1e-10,
) -> dict[str, float]:
    """Return an Elo rating for every agent in `records`.

    Args:
        records: Games to fit.
        anchor: If given, this agent is fixed at 0 and the others are rated
            relative to it. Otherwise ratings average to 0.
        prior_draws: Virtual draws added per pair of agents that met.
        max_iter, tol: Convergence settings for the fitting loop.
    """
    if not records:
        raise ValueError("no games to rate")

    # score[(a, b)] = points a scored against b; games[(a, b)] = games between them.
    score: dict[tuple[str, str], float] = defaultdict(float)
    games: dict[tuple[str, str], float] = defaultdict(float)
    for r in records:
        a, b = r.first, r.second
        sa = r.score_for(a)
        score[(a, b)] += sa
        score[(b, a)] += 1.0 - sa
        games[(a, b)] += 1
        games[(b, a)] += 1

    for pair in list(games):
        games[pair] += prior_draws
        score[pair] += prior_draws / 2

    names = sorted({name for pair in games for name in pair})
    if anchor is not None and anchor not in names:
        raise ValueError(f"anchor {anchor!r} did not play")

    index = {n: i for i, n in enumerate(names)}
    n = len(names)
    wins = np.zeros(n)
    played = np.zeros((n, n))
    for (a, b), g in games.items():
        played[index[a], index[b]] = g
        wins[index[a]] += score[(a, b)]

    # Minorization-maximization updates for Bradley-Terry (Hunter, 2004).
    strength = np.ones(n)
    for _ in range(max_iter):
        denom = (played / (strength[:, None] + strength[None, :])).sum(axis=1)
        updated = wins / denom
        updated /= np.exp(np.log(updated).mean())
        if np.max(np.abs(np.log(updated) - np.log(strength))) < tol:
            strength = updated
            break
        strength = updated

    ratings = ELO_SCALE * np.log(strength)
    if anchor is not None:
        ratings -= ratings[index[anchor]]
    else:
        ratings -= ratings.mean()
    return {name: float(ratings[index[name]]) for name in names}


def bootstrap_elo(
    records: Sequence[GameRecord],
    num_samples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
    anchor: str | None = None,
    prior_draws: float = 1.0,
) -> dict[str, tuple[float, float, float]]:
    """Elo with a confidence interval for each agent: (rating, low, high).

    Openings are resampled with replacement; every game played from a chosen
    opening is kept, so the two side-swapped games stay paired.
    """
    by_opening: dict[int, list[GameRecord]] = defaultdict(list)
    for r in records:
        by_opening[r.opening_id].append(r)
    opening_ids = sorted(by_opening)

    point = fit_elo(records, anchor=anchor, prior_draws=prior_draws)
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {name: [] for name in point}
    for _ in range(num_samples):
        chosen = rng.choice(opening_ids, size=len(opening_ids), replace=True)
        resampled = [r for oid in chosen for r in by_opening[oid]]
        fitted = fit_elo(resampled, anchor=anchor, prior_draws=prior_draws)
        for name, rating in fitted.items():
            samples[name].append(rating)

    alpha = (1 - confidence) / 2
    return {
        name: (
            point[name],
            float(np.quantile(samples[name], alpha)),
            float(np.quantile(samples[name], 1 - alpha)),
        )
        for name in point
    }


def expected_score(rating_a: float, rating_b: float) -> float:
    """Expected score of A against B under the Elo model."""
    return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400))


def paired_score(
    records: Sequence[GameRecord], agent: str, z: float = 1.96
) -> tuple[float, float, float]:
    """Mean score for `agent` with a confidence interval: (score, low, high).

    A win is 1, a draw 0.5 and a loss 0. Games are first averaged within each
    opening, so the two side-swapped games count as one paired observation,
    and the interval is the normal approximation over those per-opening means.
    """
    per_opening: dict[int, list[float]] = defaultdict(list)
    for r in records:
        if agent in (r.first, r.second):
            per_opening[r.opening_id].append(r.score_for(agent))
    if not per_opening:
        raise ValueError(f"{agent!r} played no games")

    means = np.array([np.mean(s) for s in per_opening.values()])
    mean = float(means.mean())
    if len(means) < 2:
        return mean, mean, mean
    half = z * float(means.std(ddof=1)) / math.sqrt(len(means))
    return mean, max(0.0, mean - half), min(1.0, mean + half)


def wdl_rates(records: Sequence[GameRecord], agent: str) -> dict[str, float]:
    """Fraction of `agent`'s games that were wins, draws and losses."""
    games = [r for r in records if agent in (r.first, r.second)]
    if not games:
        raise ValueError(f"{agent!r} played no games")
    n = len(games)
    draws = sum(r.is_draw for r in games)
    wins = sum(r.winner == agent for r in games)
    return {"wins": wins / n, "draws": draws / n, "losses": (n - wins - draws) / n}
