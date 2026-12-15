"""Results tables for the report, as Markdown, LaTeX and CSV.

    python -m evaluation.tables --round-robin results/round_robin.csv --anchor Random \
        --sweep "No network=results/gumbel_vs_uct.csv" --out results/tables

Tables:
  standings   one row per agent: W/D/L, score, Elo with 95% interval
  matchups    score of each agent (row) against each opponent (column)
  budget_*    one row per budget for each head-to-head sweep
  seeds_*     one row per budget, averaged over training seeds
  trained_vs_initial   trained network vs. untrained, per seed and search

    python -m evaluation.tables --seed-average "Network=results/gumbel_vs_puct_net_seed0.csv,..."         --trained-vs-initial results/trained_vs_initial.csv --out results/tables/network
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from evaluation.evaluate import GameRecord, load_csv, pairwise_tally, seconds_per_move, tally
from evaluation.head_to_head import Sweep, load_sweep_csv
from evaluation.metrics import bootstrap_elo, paired_score


@dataclass
class Table:
    """A simple table: header plus rows of already-formatted strings."""

    title: str
    header: list[str]
    rows: list[list[str]]
    align: list[str] = field(default_factory=list)  # "l" or "r" per column
    note: str = ""

    def __post_init__(self) -> None:
        if not self.align:
            self.align = ["l"] + ["r"] * (len(self.header) - 1)

    def to_markdown(self) -> str:
        bar = ["---" if a == "l" else "---:" for a in self.align]
        lines = [f"**{self.title}**", "",
                 "| " + " | ".join(self.header) + " |",
                 "|" + "|".join(bar) + "|"]
        lines += ["| " + " | ".join(row) + " |" for row in self.rows]
        if self.note:
            lines += ["", f"*{self.note}*"]
        return "\n".join(lines) + "\n"

    def to_latex(self) -> str:
        def esc(text: str) -> str:
            for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"),
                         ("_", r"\_"), ("#", r"\#"), ("±", r"$\pm$"), ("–", "--")):
                text = text.replace(a, b)
            return text

        lines = [r"\begin{table}[ht]", r"\centering",
                 r"\begin{tabular}{" + "".join(self.align) + "}", r"\hline",
                 " & ".join(esc(h) for h in self.header) + r" \\", r"\hline"]
        lines += [" & ".join(esc(c) for c in row) + r" \\" for row in self.rows]
        lines += [r"\hline", r"\end{tabular}", rf"\caption{{{esc(self.title)}"
                  + (f". {esc(self.note)}" if self.note else "") + "}", r"\end{table}"]
        return "\n".join(lines) + "\n"

    def to_csv(self, path: Path) -> None:
        with path.open("w", newline="", encoding="utf-8-sig") as f:  # BOM so Excel reads UTF-8
            writer = csv.writer(f)
            writer.writerow(self.header)
            writer.writerows(self.rows)


def _pct(x: float) -> str:
    return f"{x:.0%}"


def _secs(x: float | None) -> str:
    return "-" if x is None else f"{x:.3f}"


def standings_table(records: Sequence[GameRecord], anchor: str | None = None,
                    num_samples: int = 1000) -> Table:
    """W/D/L, score and Elo for each agent, strongest first."""
    totals = tally(records)
    per_move = seconds_per_move(records)
    elo = bootstrap_elo(records, num_samples=num_samples, anchor=anchor)
    order = sorted(totals, key=lambda n: -elo[n][0])
    rows = []
    for name in order:
        t = totals[name]
        score = (t["wins"] + 0.5 * t["draws"]) / t["games"]
        rating, low, high = elo[name]
        if anchor == name:
            elo_text, ci_text = "0", "(anchor)"
        else:
            elo_text, ci_text = f"{rating:+.0f}" if anchor else f"{rating:.0f}", f"[{low:.0f}, {high:.0f}]"
        rows.append([name, str(t["games"]), str(t["wins"]), str(t["draws"]), str(t["losses"]),
                     _pct(score), elo_text, ci_text, _secs(per_move[name])])
    openings = len({r.opening_id for r in records})
    note = (f"{len(records)} games over {openings} openings, each played from both sides. "
            "Score counts a draw as half a win. "
            + (f"Elo is relative to {anchor}; " if anchor else "Elo averages to 0; ")
            + "intervals are 95% bootstrap over openings. "
            "Sec/move is the agent's average thinking time per move.")
    return Table("Round-robin standings",
                 ["Agent", "Games", "W", "D", "L", "Score", "Elo", "95% interval", "Sec/move"],
                 rows, note=note)


def matchup_table(records: Sequence[GameRecord]) -> Table:
    """Score of the row agent against the column agent."""
    pairs = pairwise_tally(records)
    totals = tally(records)
    names = sorted(totals, key=lambda n: -(totals[n]["wins"] + 0.5 * totals[n]["draws"]) / totals[n]["games"])
    rows = []
    for a in names:
        row = [a]
        for b in names:
            t = pairs.get((a, b))
            row.append("-" if t is None else _pct((t["wins"] + 0.5 * t["draws"]) / t["games"]))
        rows.append(row)
    return Table("Head-to-head scores (row agent vs. column agent)", ["Agent"] + names, rows,
                 note="Each cell is the row agent's score; draws count as half a win.")


def budget_table(label: str, sweep: Sweep) -> Table:
    """One row per budget: W/D/L and paired score interval for agent A."""
    rows = []
    a_name = ""
    b_name = ""
    for budget in sorted(sweep):
        a_name, records = sweep[budget]
        b_name = next(n for r in records for n in (r.first, r.second) if n != a_name)
        wins = sum(r.winner == a_name for r in records)
        draws = sum(r.is_draw for r in records)
        losses = len(records) - wins - draws
        score, low, high = paired_score(records, a_name)
        per_move = seconds_per_move(records)
        rows.append([str(budget), str(len(records)), str(wins), str(draws), str(losses),
                     _pct(score), f"[{_pct(low)}, {_pct(high)}]",
                     _secs(per_move[a_name]), _secs(per_move[b_name])])
    a_base = a_name.rsplit("-", 1)[0]
    b_base = b_name.rsplit("-", 1)[0]
    return Table(f"{label}: {a_base} vs. {b_base} by simulation budget",
                 ["Budget", "Games", "W", "D", "L", "Score", "95% interval",
                  f"{a_base} sec/move", f"{b_base} sec/move"], rows,
                 note=f"W/D/L and score are from {a_base}'s side. Intervals are 95%, treating "
                      "the two side-swapped games from each opening as one paired observation. "
                      "Sec/move is each agent's average thinking time per move.")


def _pool_seeds(groups: Sequence[Sequence[GameRecord]]) -> list[GameRecord]:
    """Merge games from several seeds, keeping each (seed, opening) its own pair."""
    return [replace(r, opening_id=i * 10_000 + r.opening_id)
            for i, records in enumerate(groups) for r in records]


def seed_average_table(label: str, sweeps: Sequence[Sweep]) -> Table:
    """One row per budget: each seed's score, the mean, and a pooled interval."""
    budgets = sorted(set.intersection(*(set(s) for s in sweeps)))
    rows = []
    a_name = b_name = ""
    for budget in budgets:
        scores, groups = [], []
        for sweep in sweeps:
            a_name, records = sweep[budget]
            scores.append(paired_score(records, a_name)[0])
            groups.append(records)
        b_name = next(n for r in groups[0] for n in (r.first, r.second) if n != a_name)
        _, low, high = paired_score(_pool_seeds(groups), a_name)
        mean = sum(scores) / len(scores)
        rows.append([str(budget)] + [_pct(s) for s in scores]
                    + [_pct(mean), f"[{_pct(low)}, {_pct(high)}]"])
    a_base, b_base = a_name.rsplit("-", 1)[0], b_name.rsplit("-", 1)[0]
    games = sum(len(s[budgets[0]][1]) for s in sweeps)
    return Table(f"{label}: {a_base} vs. {b_base}, averaged over {len(sweeps)} training seeds",
                 ["Budget"] + [f"Seed {i}" for i in range(len(sweeps))] + ["Mean", "95% interval"],
                 rows,
                 note=f"Scores are from {a_base}'s side; {games} games per budget in total. "
                      "The interval pools all seeds, treating the two side-swapped games from "
                      "each opening under each seed as one paired observation.")


def trained_vs_initial_table(path: str | Path) -> Table:
    """Score of the trained network against the untrained one, per seed and search."""
    by_key: dict[tuple[str, str], list[GameRecord]] = {}
    budget = ""
    with Path(path).open(newline="") as f:
        for row in csv.DictReader(f):
            budget = row["budget"]
            record = GameRecord.from_row(row)
            by_key.setdefault((row["search"], row["seed"]), []).append(record)
    rows = []
    for search in sorted({k[0] for k in by_key}, key=lambda s: (s != "PUCT", s)):
        name = f"{search}-trained"
        seeds = sorted((k[1] for k in by_key if k[0] == search), key=int)
        groups = [by_key[(search, s)] for s in seeds]
        for seed, records in zip(seeds, groups):
            score, low, high = paired_score(records, name)
            rows.append([search, seed, str(len(records)), _pct(score), f"[{_pct(low)}, {_pct(high)}]"])
        score, low, high = paired_score(_pool_seeds(groups), name)
        rows.append([search, "all", str(sum(map(len, groups))), _pct(score),
                     f"[{_pct(low)}, {_pct(high)}]"])
    return Table(f"Trained vs. initial network ({budget} simulations)",
                 ["Search", "Seed", "Games", "Trained score", "95% interval"], rows,
                 align=["l", "l", "r", "r", "r"],
                 note="Same search on both sides; only the network differs (final checkpoint "
                      "vs. untrained). Draws count as half a win. Intervals are 95%, paired by opening.")


def write_table(table: Table, out: Path, stem: str) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{stem}.md", out / f"{stem}.tex", out / f"{stem}.csv"]
    paths[0].write_text(table.to_markdown(), encoding="utf-8")
    paths[1].write_text(table.to_latex(), encoding="utf-8")
    table.to_csv(paths[2])
    return paths


def _slug(text: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in text.lower()).strip("_")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Write the report's results tables.")
    parser.add_argument("--round-robin", help="CSV written by evaluation.evaluate")
    parser.add_argument("--anchor", default=None, help="agent fixed at Elo 0, e.g. Random")
    parser.add_argument("--sweep", action="append", default=[],
                        help='"label=path.csv" from head_to_head; repeat for each condition')
    parser.add_argument("--seed-average", action="append", default=[],
                        help='"label=seed0.csv,seed1.csv,..." sweeps to average over seeds')
    parser.add_argument("--trained-vs-initial", help="CSV written by evaluation.checkpoint_eval")
    parser.add_argument("--out", default="results/tables")
    args = parser.parse_args(argv)
    out = Path(args.out)

    tables: list[tuple[str, Table]] = []
    if args.round_robin:
        records = load_csv(args.round_robin)
        tables += [("standings", standings_table(records, args.anchor)),
                   ("matchups", matchup_table(records))]
    for item in args.sweep:
        label, _, path = item.partition("=")
        tables.append((f"budget_{_slug(label)}", budget_table(label, load_sweep_csv(path))))
    for item in args.seed_average:
        label, _, paths = item.partition("=")
        sweeps = [load_sweep_csv(p) for p in paths.split(",")]
        tables.append((f"seeds_{_slug(label)}", seed_average_table(label, sweeps)))
    if args.trained_vs_initial:
        tables.append(("trained_vs_initial", trained_vs_initial_table(args.trained_vs_initial)))
    if not tables:
        parser.error("give --round-robin, --sweep, --seed-average or --trained-vs-initial")

    for stem, table in tables:
        write_table(table, out, stem)
        print(table.to_markdown())
    print(f"Wrote {len(tables)} tables (.md, .tex, .csv) to {out}")


if __name__ == "__main__":
    main()
