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
    assert table.rows[1][6:] == ["0", "(anchor)"]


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
