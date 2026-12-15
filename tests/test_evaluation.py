"""Tests for the opening generator and the round-robin evaluation."""

from __future__ import annotations

import pytest

from agents.base_agent import Agent
from agents.reference_agents import RandomAgent, RuleBasedAgent
from evaluation.evaluate import (
    GameRecord,
    load_csv,
    pairwise_tally,
    play_game,
    play_match,
    round_robin,
    save_csv,
    seconds_per_move,
    tally,
)
from evaluation.openings import generate_openings, opening_state


class LeftmostAgent(Agent):
    """Always plays the lowest legal column. Deterministic, for tests."""

    def select_action(self, state):
        return state.legal_actions()[0]


class IllegalAgent(Agent):
    def select_action(self, state):
        return 99


# --- openings ---------------------------------------------------------------

def test_default_openings_are_25_distinct_four_move_sequences():
    openings = generate_openings()
    assert len(openings) == 25
    assert len(set(openings)) == 25
    assert all(len(o) == 4 for o in openings)


def test_openings_are_reproducible_and_seed_dependent():
    assert generate_openings(seed=1) == generate_openings(seed=1)
    assert generate_openings(seed=1) != generate_openings(seed=2)


def test_openings_are_legal_and_not_terminal():
    for opening in generate_openings():
        state = opening_state(opening)
        assert not state.is_terminal()
        assert state.moves_played == 4


def test_too_many_openings_raises():
    # Only 7 distinct one-move openings exist.
    with pytest.raises(RuntimeError):
        generate_openings(num_openings=8, moves_per_opening=1)


# --- single games ------------------------------------------------------------

def test_play_game_from_empty_board_has_known_winner():
    # A stacks column 0, B stacks column 1: A gets four in a row on move 7.
    class ColumnAgent(Agent):
        def __init__(self, column, name):
            super().__init__(name=name)
            self.column = column

        def select_action(self, state):
            return self.column

    record = play_game(ColumnAgent(0, "A"), ColumnAgent(1, "B"))
    assert record.winner == "A"
    assert record.num_moves == 7


def test_first_agent_moves_next_after_opening():
    # After an odd-length opening, player -1 is to move; `first` must play it.
    seen = []

    class Recorder(Agent):
        def select_action(self, state):
            seen.append((self.name, state.current_player))
            return state.legal_actions()[0]

    play_game(Recorder(name="first"), Recorder(name="second"), opening=(3,))
    assert seen[0] == ("first", -1)


def test_illegal_move_raises():
    with pytest.raises(ValueError, match="illegal"):
        play_game(IllegalAgent(name="bad"), LeftmostAgent(name="ok"))


def test_score_for():
    record = GameRecord(0, "", "A", "B", "A", 7, 0.0)
    assert record.score_for("A") == 1.0
    assert record.score_for("B") == 0.0
    draw = GameRecord(0, "", "A", "B", "", 42, 0.0)
    assert draw.score_for("A") == draw.score_for("B") == 0.5


# --- per-agent timing ----------------------------------------------------------

class SlowAgent(LeftmostAgent):
    def select_action(self, state):
        import time
        time.sleep(0.005)
        return super().select_action(state)


def test_thinking_time_is_charged_to_the_agent_that_moved():
    record = play_game(SlowAgent(name="slow"), LeftmostAgent(name="fast"), opening=(3,))
    assert record.moves_by("slow") + record.moves_by("fast") == record.num_moves
    assert record.seconds_by("slow") >= 0.005 * record.moves_by("slow")
    assert record.seconds_by("fast") < record.seconds_by("slow")
    assert record.first_seconds + record.second_seconds <= record.seconds + 1e-3


def test_moves_by_gives_first_agent_the_extra_move():
    record = GameRecord(0, "", "A", "B", "A", 7, 0.0, 0.7, 0.3)
    assert (record.moves_by("A"), record.moves_by("B")) == (4, 3)
    assert seconds_per_move([record]) == pytest.approx({"A": 0.7 / 4, "B": 0.1})
    with pytest.raises(ValueError):
        record.moves_by("C")


def test_seconds_per_move_is_none_for_untimed_games():
    timed = GameRecord(0, "", "A", "B", "A", 7, 1.0, 0.4, 0.3)
    untimed = GameRecord(1, "", "B", "A", "A", 8, 1.0)
    assert seconds_per_move([timed, untimed]) == {"A": None, "B": None}


def test_old_csv_without_per_agent_times_still_loads(tmp_path):
    path = tmp_path / "old.csv"
    path.write_text("opening_id,opening,first,second,winner,num_moves,seconds\n"
                    "0,3562,A,B,A,14,0.007\n")
    [record] = load_csv(path)
    assert record.seconds == 0.007
    assert record.first_seconds is None and record.second_seconds is None


# --- matches and tournaments -------------------------------------------------

def test_match_swaps_sides_on_every_opening():
    openings = generate_openings(num_openings=3)
    a, b = RandomAgent(seed=0, name="A"), RandomAgent(seed=1, name="B")
    records = play_match(a, b, openings)
    assert len(records) == 6
    for i in range(3):
        pair = records[2 * i: 2 * i + 2]
        assert {r.opening_id for r in pair} == {i}
        assert (pair[0].first, pair[1].first) == ("A", "B")


def test_round_robin_plays_every_pair():
    agents = [RandomAgent(seed=i, name=f"R{i}") for i in range(4)]
    openings = generate_openings(num_openings=2)
    records = round_robin(agents, openings)
    # 4 agents -> 6 pairs, 2 openings x 2 sides each.
    assert len(records) == 6 * 2 * 2
    pairs = {frozenset((r.first, r.second)) for r in records}
    assert len(pairs) == 6


def test_duplicate_names_rejected():
    agents = [RandomAgent(seed=0, name="X"), RandomAgent(seed=1, name="X")]
    with pytest.raises(ValueError, match="unique"):
        round_robin(agents, generate_openings(num_openings=1))


def test_tally_counts_add_up():
    agents = [RandomAgent(seed=0, name="Random"), RuleBasedAgent(seed=0, name="Rule")]
    records = round_robin(agents, generate_openings(num_openings=5))
    totals = tally(records)
    for row in totals.values():
        assert row["wins"] + row["draws"] + row["losses"] == row["games"] == 10
    assert totals["Random"]["wins"] == totals["Rule"]["losses"]
    pairs = pairwise_tally(records)
    assert pairs[("Rule", "Random")] == totals["Rule"]


def test_rule_based_beats_random():
    agents = [RandomAgent(seed=0, name="Random"), RuleBasedAgent(seed=0, name="Rule")]
    totals = tally(round_robin(agents, generate_openings(num_openings=10)))
    assert totals["Rule"]["wins"] > totals["Random"]["wins"]


def test_csv_round_trip(tmp_path):
    agents = [RandomAgent(seed=0, name="A"), RandomAgent(seed=1, name="B")]
    records = round_robin(agents, generate_openings(num_openings=2))
    path = save_csv(records, tmp_path / "out" / "results.csv")
    assert load_csv(path) == records


def test_results_are_reproducible():
    def run():
        agents = [RandomAgent(seed=0, name="A"), RuleBasedAgent(seed=1, name="B")]
        return [(r.winner, r.num_moves) for r in round_robin(agents, generate_openings(num_openings=3))]

    assert run() == run()


def test_default_agents_include_gumbel_without_network():
    from evaluation.evaluate import default_agents

    names = [a.name for a in default_agents(budget=16)]
    assert names == ["Random", "RuleBased", "Minimax-d6", "UCT-16", "Gumbel-16"]


def _save_small_checkpoint(path):
    pytest.importorskip("torch")
    from network.model import NetworkConfig, PolicyValueNet
    from network.training import save_checkpoint

    net = PolicyValueNet(NetworkConfig(channels=8, num_blocks=1, value_hidden=8))
    save_checkpoint(path, net)
    return path


def test_default_agents_add_network_agents_with_checkpoint(tmp_path):
    from evaluation.evaluate import default_agents

    ckpt = _save_small_checkpoint(tmp_path / "net.pt")
    names = [a.name for a in default_agents(budget=16, checkpoint=str(ckpt))]
    assert names[-3:] == ["Policy", "PUCT-net-16", "Gumbel-net-16"]


def test_head_to_head_cli_writes_sweep(tmp_path):
    from evaluation.head_to_head import load_sweep_csv, main

    out = tmp_path / "sweep.csv"
    main(["--budgets", "2", "4", "--openings", "2", "--out", str(out)])
    sweep = load_sweep_csv(out)
    assert sorted(sweep) == [2, 4]
    assert sweep[4][0] == "Gumbel-4"
    assert all(len(records) == 4 for _, records in sweep.values())


def test_head_to_head_cli_with_network(tmp_path):
    from evaluation.head_to_head import load_sweep_csv, main

    ckpt = _save_small_checkpoint(tmp_path / "net.pt")
    out = tmp_path / "sweep.csv"
    main(["--budgets", "4", "--openings", "1", "--checkpoint", str(ckpt), "--out", str(out)])
    agent_a, records = load_sweep_csv(out)[4]
    assert agent_a == "Gumbel-net-4"
    assert {r.first for r in records} == {"Gumbel-net-4", "PUCT-net-4"}
