"""Tests for the browser demo's server (no browser needed)."""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from webdemo.server import Handler, step


def test_step_describes_position():
    data = step({"moves": [3, 3]})
    assert data["moves"] == [3, 3]
    assert data["current_player"] == 1
    assert data["board"][5][3] == 1 and data["board"][4][3] == -1   # row 5 is the bottom
    assert data["legal"] == list(range(7))
    assert not data["terminal"] and data["winner"] == 0


def test_step_lets_agent_move():
    data = step({"moves": [], "agent": {"kind": "minimax", "depth": 2}})
    assert data["agent_move"] in range(7)
    assert data["moves"] == [data["agent_move"]]
    assert data["current_player"] == -1
    assert data["seconds"] >= 0


def test_step_reports_win_and_skips_agent_after_game_over():
    data = step({"moves": [0, 1, 0, 1, 0, 1, 0], "agent": {"kind": "random"}})
    assert data["terminal"] and data["winner"] == 1
    assert "agent_move" not in data
    assert sorted(map(tuple, data["winning_cells"])) == [(2, 0), (3, 0), (4, 0), (5, 0)]


def test_step_rejects_illegal_moves():
    with pytest.raises(ValueError):
        step({"moves": [0] * 7})


@pytest.mark.parametrize("kind", ["random", "rule", "minimax", "mcts", "gumbel"])
def test_every_agent_can_move(kind):
    data = step({"moves": [3], "agent": {"kind": kind, "budget": 4, "depth": 2}})
    assert data["agent_move"] in range(7)


def test_http_round_trip():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        page = urllib.request.urlopen(base + "/").read().decode()
        assert "Connect Four" in page
        agents = json.load(urllib.request.urlopen(base + "/api/agents"))["agents"]
        assert set(agents) == {"random", "rule", "minimax", "mcts", "gumbel"}
        openings = json.load(urllib.request.urlopen(base + "/api/openings"))["openings"]
        assert len(openings) == 25 and all(len(o) == 4 for o in openings)
        assert step({"moves": openings[0]})["moves"] == openings[0]
        req = urllib.request.Request(
            base + "/api/step", data=json.dumps({"moves": [0, 0, 7]}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(req)
        assert err.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
