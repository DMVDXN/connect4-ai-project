"""Tests for Elo fitting."""

from __future__ import annotations

import math

import pytest

from evaluation.evaluate import GameRecord
from evaluation.metrics import bootstrap_elo, expected_score, fit_elo


def games(a, b, a_wins, draws, b_wins, opening_id=0):
    out = []
    out += [GameRecord(opening_id, "", a, b, a, 10, 0.0)] * a_wins
    out += [GameRecord(opening_id, "", a, b, "", 42, 0.0)] * draws
    out += [GameRecord(opening_id, "", a, b, b, 10, 0.0)] * b_wins
    return out


def test_equal_agents_get_equal_ratings():
    ratings = fit_elo(games("A", "B", 10, 0, 10))
    assert ratings["A"] == pytest.approx(0.0, abs=1e-6)
    assert ratings["B"] == pytest.approx(0.0, abs=1e-6)


def test_known_win_rate_gives_matching_elo_gap():
    # 75% score -> gap of 400*log10(3), about 191 Elo, with no prior.
    ratings = fit_elo(games("A", "B", 75, 0, 25), prior_draws=0)
    assert ratings["A"] - ratings["B"] == pytest.approx(400 * math.log10(3), rel=1e-6)
    assert expected_score(ratings["A"], ratings["B"]) == pytest.approx(0.75)


def test_draws_count_as_half():
    a = fit_elo(games("A", "B", 50, 0, 50))
    b = fit_elo(games("A", "B", 0, 100, 0))
    assert a == pytest.approx(b, abs=1e-6)


def test_perfect_record_stays_finite():
    ratings = fit_elo(games("A", "B", 50, 0, 0))
    assert math.isfinite(ratings["A"]) and ratings["A"] > ratings["B"]


def test_ordering_is_transitive():
    records = games("A", "B", 15, 0, 5) + games("B", "C", 15, 0, 5) + games("A", "C", 18, 0, 2)
    r = fit_elo(records)
    assert r["A"] > r["B"] > r["C"]
    assert sum(r.values()) == pytest.approx(0.0, abs=1e-6)


def test_anchor_fixes_agent_at_zero():
    records = games("A", "B", 15, 0, 5)
    r = fit_elo(records, anchor="B")
    assert r["B"] == 0.0 and r["A"] > 0
    with pytest.raises(ValueError):
        fit_elo(records, anchor="Z")


def test_result_does_not_depend_on_game_order():
    records = games("A", "B", 7, 2, 3) + games("B", "C", 4, 4, 4)
    assert fit_elo(records) == pytest.approx(fit_elo(list(reversed(records))))


def test_bootstrap_interval_contains_point_estimate():
    records = []
    for oid in range(20):
        records += games("A", "B", 1, 0, 0, opening_id=oid)
        records += games("B", "A", 0, 0, 1, opening_id=oid) if oid % 3 else games("B", "A", 1, 0, 0, opening_id=oid)
    result = bootstrap_elo(records, num_samples=200)
    for rating, low, high in result.values():
        assert low <= rating <= high
    assert result["A"][0] > result["B"][0]


# --- paired scores, budget sweeps and plots ---------------------------------

from evaluation.metrics import paired_score, wdl_rates  # noqa: E402


def test_paired_score_averages_within_openings():
    records = []
    for oid in range(10):
        records += games("A", "B", 1, 0, 0, opening_id=oid)        # A wins as first
        records += games("B", "A", 1 if oid < 5 else 0, 0, 0 if oid < 5 else 1, opening_id=oid)
    mean, low, high = paired_score(records, "A")
    assert mean == pytest.approx(0.75)
    assert 0.5 < low < mean < high <= 1.0


def test_wdl_rates_sum_to_one():
    rates = wdl_rates(games("A", "B", 3, 1, 4), "A")
    assert rates == {"wins": 3 / 8, "draws": 1 / 8, "losses": 4 / 8}


def test_budget_sweep_round_trip_and_plots(tmp_path):
    from agents.reference_agents import RandomAgent, RuleBasedAgent
    from evaluation.evaluate import round_robin
    from evaluation.head_to_head import budget_sweep, load_sweep_csv, save_sweep_csv
    from evaluation.openings import generate_openings
    from evaluation.plot_results import main as plot_main

    openings = generate_openings(num_openings=3)
    sweep = budget_sweep(
        make_a=lambda b: RuleBasedAgent(seed=b, name=f"Rule-{b}"),
        make_b=lambda b: RandomAgent(seed=b, name=f"Random-{b}"),
        openings=openings,
        budgets=(2, 4),
    )
    assert set(sweep) == {2, 4}
    assert sweep[2][0] == "Rule-2" and len(sweep[2][1]) == 6
    sweep_path = save_sweep_csv(sweep, tmp_path / "sweep.csv")
    assert load_sweep_csv(sweep_path) == sweep

    from evaluation.evaluate import save_csv
    agents = [RandomAgent(seed=0, name="Random"), RuleBasedAgent(seed=0, name="Rule")]
    rr_path = save_csv(round_robin(agents, openings), tmp_path / "rr.csv")
    out = tmp_path / "figs"
    plot_main(["--round-robin", str(rr_path), "--anchor", "Random",
               "--sweep", f"Demo={sweep_path}", "--out", str(out)])
    for name in ("elo_ratings", "score_matrix", "win_draw_loss", "budget_curve"):
        assert (out / f"{name}.png").stat().st_size > 0
