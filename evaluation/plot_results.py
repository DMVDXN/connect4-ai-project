"""Figures for the report.

    python -m evaluation.plot_results --round-robin results/round_robin.csv \
        --sweep "No network=results/gumbel_vs_uct.csv" --out results/figures

Round-robin figures:
  elo_ratings.png   Elo per agent with 95% bootstrap intervals
  score_matrix.png  score of each agent (row) against each opponent (column)
  win_draw_loss.png share of each agent's games won, drawn and lost
Head-to-head figure:
  budget_curve.png  score of agent A against agent B at each simulation budget
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from evaluation.evaluate import GameRecord, load_csv, pairwise_tally  # noqa: E402
from evaluation.head_to_head import Sweep, load_sweep_csv  # noqa: E402
from evaluation.metrics import bootstrap_elo, paired_score, wdl_rates  # noqa: E402

# Validated categorical order (blue, orange, aqua); text and grid stay neutral.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e6e6e6"
NEUTRAL = "#c8c8c8"
# Diverging: red (loses) -> gray (even) -> blue (wins).
SCORE_CMAP = LinearSegmentedColormap.from_list(
    "score", ["#c0392b", "#ec4647", "#efefef", "#519ced", "#1757ac"]
)


def _style(ax: plt.Axes, grid_axis: str = "x") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(NEUTRAL)
    ax.tick_params(colors=TEXT_MUTED, labelcolor=TEXT, length=0)
    ax.grid(axis=grid_axis, color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _header(fig: plt.Figure, title: str, subtitle: str) -> None:
    fig.text(0.0, 1.06, title, fontsize=13, fontweight="bold", color=TEXT,
             ha="left", va="bottom", transform=fig.axes[0].transAxes)
    fig.text(0.0, 1.02, subtitle, fontsize=9.5, color=TEXT_MUTED,
             ha="left", va="bottom", transform=fig.axes[0].transAxes)


def plot_elo(records: Sequence[GameRecord], path: Path, anchor: str | None = None,
             num_samples: int = 1000) -> Path:
    """Dot-and-whisker Elo ratings, best agent on top."""
    elo = bootstrap_elo(records, num_samples=num_samples, anchor=anchor)
    order = sorted(elo, key=lambda n: elo[n][0])
    y = np.arange(len(order))
    rating = np.array([elo[n][0] for n in order])
    low = np.array([elo[n][1] for n in order])
    high = np.array([elo[n][2] for n in order])

    fig, ax = plt.subplots(figsize=(7, 0.6 * len(order) + 1.4))
    ax.hlines(y, low, high, color=SERIES[0], linewidth=2, alpha=0.45, capstyle="round")
    ax.scatter(rating, y, s=64, color=SERIES[0], edgecolor="white", linewidth=2, zorder=3)
    span = high.max() - low.min() or 1.0
    for yi, r, h in zip(y, rating, high):
        ax.text(h + span * 0.02, yi, f"{r:+.0f}" if anchor else f"{r:.0f}",
                va="center", fontsize=9, color=TEXT)
    ax.set_yticks(y, order)
    ax.set_xlim(low.min() - span * 0.08, high.max() + span * 0.15)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlabel(f"Elo (relative to {anchor})" if anchor else "Elo (mean = 0)", color=TEXT_MUTED)
    _style(ax, "x")
    if anchor:
        ax.axvline(0, color=NEUTRAL, linewidth=1, zorder=1)
    games = len(records)
    _header(fig, "Elo ratings", f"Round robin, {games} games · lines show 95% bootstrap intervals over openings")
    return _save(fig, path)


def plot_score_matrix(records: Sequence[GameRecord], path: Path) -> Path:
    """Heatmap: score of the row agent against the column agent."""
    tally = pairwise_tally(records)
    names = sorted({a for a, _ in tally},
                   key=lambda n: -sum(t["wins"] + 0.5 * t["draws"] for (a, _), t in tally.items() if a == n)
                   / sum(t["games"] for (a, _), t in tally.items() if a == n))
    n = len(names)
    grid = np.full((n, n), np.nan)
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            t = tally.get((a, b))
            if t:
                grid[i, j] = (t["wins"] + 0.5 * t["draws"]) / t["games"]

    fig, ax = plt.subplots(figsize=(1.1 * n + 2.2, 1.0 * n + 1.4))
    ax.imshow(np.ma.masked_invalid(grid), cmap=SCORE_CMAP, vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            if np.isnan(grid[i, j]):
                ax.text(j, i, "–", ha="center", va="center", color=TEXT_MUTED)
                continue
            v = grid[i, j]
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=10,
                    color="white" if abs(v - 0.5) > 0.3 else TEXT)
    ax.set_xticks(range(n), names, rotation=30, ha="right")
    ax.set_yticks(range(n), names)
    ax.set_xticks(np.arange(n + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0, labelcolor=TEXT)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("Opponent", color=TEXT_MUTED)
    ax.set_ylabel("Agent", color=TEXT_MUTED)
    _header(fig, "Head-to-head scores",
            "Row agent's score vs column agent (win = 1, draw = ½)")
    return _save(fig, path)


def plot_win_draw_loss(records: Sequence[GameRecord], path: Path) -> Path:
    """100% stacked bars of wins, draws and losses for each agent."""
    names = sorted({n for r in records for n in (r.first, r.second)})
    rates = {n: wdl_rates(records, n) for n in names}
    names.sort(key=lambda n: rates[n]["wins"] + 0.5 * rates[n]["draws"])
    parts = [("wins", "Win", SERIES[0]), ("draws", "Draw", NEUTRAL), ("losses", "Loss", SERIES[1])]

    fig, ax = plt.subplots(figsize=(7, 0.55 * len(names) + 1.6))
    y = np.arange(len(names))
    left = np.zeros(len(names))
    for key, label, color in parts:
        widths = np.array([rates[n][key] for n in names])
        ax.barh(y, widths, left=left, height=0.55, color=color, label=label,
                edgecolor="white", linewidth=2)
        for yi, l, w in zip(y, left, widths):
            if w >= 0.08:
                ax.text(l + w / 2, yi, f"{w:.0%}", ha="center", va="center", fontsize=9,
                        color="white" if color == SERIES[0] else TEXT)
        left += widths
    ax.set_yticks(y, names)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    _style(ax, "x")
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(-0.01, -0.07), frameon=False,
              labelcolor=TEXT, handlelength=1, handleheight=1, fontsize=9)
    _header(fig, "Win / draw / loss", f"Share of each agent's games in the round robin ({len(records)} games)")
    return _save(fig, path)


def plot_budget_curve(sweeps: Mapping[str, Sweep], path: Path,
                      a_label: str = "Gumbel MCTS", b_label: str = "standard MCTS") -> Path:
    """Score of agent A vs agent B across budgets, one line per condition."""
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    all_budgets: set[int] = set()
    for idx, (label, sweep) in enumerate(sweeps.items()):
        color = SERIES[idx]
        budgets = sorted(sweep)
        all_budgets.update(budgets)
        stats = [paired_score(sweep[b][1], sweep[b][0]) for b in budgets]
        mean = np.array([s[0] for s in stats])
        low = np.array([s[1] for s in stats])
        high = np.array([s[2] for s in stats])
        ax.fill_between(budgets, low, high, color=color, alpha=0.12, linewidth=0)
        ax.plot(budgets, mean, color=color, linewidth=2, solid_capstyle="round",
                solid_joinstyle="round", label=label)
        ax.scatter(budgets, mean, s=36, color=color, edgecolor="white", linewidth=1.5, zorder=3)
        if len(sweeps) > 1:
            ax.text(budgets[-1] * 1.12, mean[-1], label, va="center", fontsize=9, color=TEXT)

    ax.axhline(0.5, color=TEXT_MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    ticks = sorted(all_budgets)
    ax.text(ticks[0], 0.515, "even", fontsize=8.5, color=TEXT_MUTED, va="bottom")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("Simulations per move", color=TEXT_MUTED)
    ax.set_ylabel(f"{a_label} score", color=TEXT_MUTED)
    _style(ax, "y")
    if len(sweeps) > 1:
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.01, -0.13),
                  ncol=len(sweeps), labelcolor=TEXT, fontsize=9)
    n_open = len({r.opening_id for _, recs in next(iter(sweeps.values())).values() for r in recs})
    _header(fig, f"{a_label} vs {b_label} by budget",
            f"Score of {a_label} (win = 1, draw = ½) · bands show 95% intervals over {n_open} paired openings")
    return _save(fig, path)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Draw the report figures.")
    parser.add_argument("--round-robin", help="CSV written by evaluation.evaluate")
    parser.add_argument("--anchor", default=None, help="agent fixed at Elo 0, e.g. Random")
    parser.add_argument("--sweep", action="append", default=[],
                        help='"label=path.csv" from head_to_head; repeat for each condition')
    parser.add_argument("--a-label", default="Gumbel MCTS")
    parser.add_argument("--b-label", default="standard MCTS")
    parser.add_argument("--out", default="results/figures")
    args = parser.parse_args(argv)
    out = Path(args.out)

    written = []
    if args.round_robin:
        records = load_csv(args.round_robin)
        written += [
            plot_elo(records, out / "elo_ratings.png", anchor=args.anchor),
            plot_score_matrix(records, out / "score_matrix.png"),
            plot_win_draw_loss(records, out / "win_draw_loss.png"),
        ]
    if args.sweep:
        sweeps = {}
        for item in args.sweep:
            label, _, csv_path = item.partition("=")
            sweeps[label] = load_sweep_csv(csv_path)
        written.append(plot_budget_curve(sweeps, out / "budget_curve.png",
                                         args.a_label, args.b_label))
    if not written:
        parser.error("give --round-robin and/or --sweep")
    for path in written:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
