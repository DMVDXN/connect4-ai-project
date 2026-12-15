"""Tests for the report tables."""

from __future__ import annotations

from agents.reference_agents import RandomAgent, RuleBasedAgent
from evaluation.evaluate import GameRecord, round_robin, save_csv
from evaluation.head_to_head import budget_sweep, save_sweep_csv
from evaluation.openings import generate_openings
from evaluation.tables import Table, budget_table, main, matchup_table, standings_table


def _records():
    agents = [RandomAgent(seed=0, name="Random"), RuleBasedAgent(seed=0, name="Rule")]
    return round_robin(agents, generate_openings(num_openings=4))


def test_standings_rows_add_up_and_anchor_is_zero():
    table = standings_table(_records(), anchor="Random", num_samples=50)
    assert [row[0] for row in table.rows] == ["Rule", "Random"]
    for row in table.rows:
        games, w, d, l = map(int, row[1:5])
        assert w + d + l == games == 8
    assert table.rows[1][6:8] == ["0", "(anchor)"]


def test_matchup_diagonal_and_symmetry():
    table = matchup_table(_records())
    assert table.rows[0][1] == "-" and table.rows[1][2] == "-"
    a_vs_b = int(table.rows[0][2].rstrip("%"))
    b_vs_a = int(table.rows[1][1].rstrip("%"))
    assert a_vs_b + b_vs_a == 100


def test_budget_table_one_row_per_budget():
    sweep = budget_sweep(lambda b: RuleBasedAgent(seed=b, name=f"Rule-{b}"),
                         lambda b: RandomAgent(seed=b, name=f"Random-{b}"),
                         generate_openings(num_openings=2), budgets=(2, 8))
    table = budget_table("Demo", sweep)
    assert [row[0] for row in table.rows] == ["2", "8"]
    assert "Rule vs. Random" in table.title
    assert table.header[-2:] == ["Rule sec/move", "Random sec/move"]
    assert all(float(cell) >= 0 for row in table.rows for cell in row[-2:])


def test_budget_table_shows_dash_for_untimed_games():
    games = [_game(0, "G-4", "P-4", "G-4"), _game(0, "P-4", "G-4", "G-4")]
    table = budget_table("Old", {4: ("G-4", games)})
    assert table.rows[0][-2:] == ["-", "-"]


def test_standings_have_sec_per_move():
    table = standings_table(_records(), num_samples=10)
    assert table.header[-1] == "Sec/move"
    assert all(float(row[-1]) >= 0 for row in table.rows)


def test_formats_escape_and_align():
    table = Table("T_1", ["Agent", "Score"], [["A&B", "50%"]])
    md = table.to_markdown()
    assert "|---|---:|" in md and "| A&B | 50% |" in md
    tex = table.to_latex()
    assert r"A\&B & 50\%" in tex and r"\caption{T\_1}" in tex


def test_cli_writes_all_formats(tmp_path):
    rr = save_csv(_records(), tmp_path / "rr.csv")
    sweep = budget_sweep(lambda b: RuleBasedAgent(name=f"Rule-{b}"),
                         lambda b: RandomAgent(name=f"Random-{b}"),
                         generate_openings(num_openings=1), budgets=(2,))
    sw = save_sweep_csv(sweep, tmp_path / "sw.csv")
    out = tmp_path / "tables"
    main(["--round-robin", str(rr), "--anchor", "Random", "--sweep", f"No network={sw}",
          "--out", str(out)])
    for stem in ("standings", "matchups", "budget_no_network"):
        for ext in ("md", "tex", "csv"):
            assert (out / f"{stem}.{ext}").stat().st_size > 0


def _game(oid, first, second, winner):
    return GameRecord(oid, "", first, second, winner, 10, 0.1)


def test_seed_average_table_reports_each_seed_and_mean():
    from evaluation.tables import seed_average_table

    def sweep(a_wins_both):
        games = []
        for oid in range(2):
            games += [_game(oid, "G-4", "P-4", "G-4" if a_wins_both else "P-4"),
                      _game(oid, "P-4", "G-4", "G-4")]
        return {4: ("G-4", games)}

    table = seed_average_table("Net", [sweep(True), sweep(False)])
    assert table.header == ["Budget", "Seed 0", "Seed 1", "Mean", "95% interval"]
    assert table.rows[0][:4] == ["4", "100%", "50%", "75%"]
    assert "8 games per budget" in table.note


def test_trained_vs_initial_table(tmp_path):
    import csv
    from evaluation.tables import trained_vs_initial_table

    path = tmp_path / "tvi.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "search", "budget", "opening_id", "opening", "first", "second",
                    "winner", "num_moves", "seconds"])
        for seed in (0, 1):
            for search in ("PUCT", "Gumbel"):
                t, i = f"{search}-trained", f"{search}-initial"
                w.writerow([seed, search, 8, 0, "", t, i, t, 10, 0.1])
                w.writerow([seed, search, 8, 0, "", i, t, "" if seed else t, 10, 0.1])
    table = trained_vs_initial_table(path)
    assert [r[:4] for r in table.rows] == [
        ["PUCT", "0", "2", "100%"], ["PUCT", "1", "2", "75%"], ["PUCT", "all", "4", "88%"],
        ["Gumbel", "0", "2", "100%"], ["Gumbel", "1", "2", "75%"], ["Gumbel", "all", "4", "88%"],
    ]
    assert "8 simulations" in table.title
