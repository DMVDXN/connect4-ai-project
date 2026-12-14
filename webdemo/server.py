"""Local web server for the Connect Four demo.

    python -m webdemo            # opens http://localhost:8000 in your browser
    python -m webdemo --port 9000 --no-browser

The page keeps the list of moves played so far and sends it with every
request, so the server holds no game state. The agents are the project's real
Python agents; the browser only draws the board.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from agents.base_agent import Agent
from environment import COLS, ROWS, Connect4State, state_from_moves

PAGE = Path(__file__).with_name("index.html")

AGENTS = {
    "random": {"label": "Random", "blurb": "Plays any legal move."},
    "rule": {"label": "Rule-based", "blurb": "Takes a win if it can, blocks yours if it must."},
    "minimax": {"label": "Minimax", "blurb": "Looks ahead a fixed number of moves with alpha-beta pruning."},
    "mcts": {"label": "Standard MCTS", "blurb": "UCT tree search with random playouts."},
    "gumbel": {"label": "Gumbel MCTS", "blurb": "Samples root moves with Gumbel noise, then narrows them down by sequential halving."},
}

_agent_cache: dict[tuple, Agent] = {}
_agent_lock = threading.Lock()


def get_agent(kind: str, budget: int, depth: int) -> Agent:
    """Build (or reuse) an agent. Reusing keeps each agent's random stream going."""
    key = (kind, budget, depth)
    with _agent_lock:
        if key not in _agent_cache:
            if kind == "random":
                from agents.reference_agents import RandomAgent
                agent = RandomAgent(name="Random")
            elif kind == "rule":
                from agents.reference_agents import RuleBasedAgent
                agent = RuleBasedAgent(name="Rule-based")
            elif kind == "minimax":
                from agents.minimax_agent import MinimaxAgent
                agent = MinimaxAgent(depth=depth, name=f"Minimax (depth {depth})")
            elif kind == "mcts":
                from agents.standard_mcts import StandardMCTSAgent
                agent = StandardMCTSAgent(budget, name=f"MCTS ({budget} sims)")
            elif kind == "gumbel":
                from agents.gumbel_mcts import GumbelMCTSAgent
                agent = GumbelMCTSAgent(budget, name=f"Gumbel MCTS ({budget} sims)")
            else:
                raise ValueError(f"unknown agent {kind!r}")
            _agent_cache[key] = agent
        return _agent_cache[key]


def winning_cells(board) -> list[list[int]]:
    for r in range(ROWS):
        for c in range(COLS):
            player = int(board[r, c])
            if player == 0:
                continue
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                cells = [(r + i * dr, c + i * dc) for i in range(4)]
                if all(0 <= rr < ROWS and 0 <= cc < COLS and board[rr, cc] == player
                       for rr, cc in cells):
                    return [list(cell) for cell in cells]
    return []


def describe(state: Connect4State, moves: list[int]) -> dict:
    """Everything the page needs to draw a position. Row 0 is the top."""
    return {
        "moves": moves,
        "board": state.board.astype(int).tolist(),
        "current_player": state.current_player,
        "legal": state.legal_actions(),
        "terminal": state.is_terminal(),
        "winner": state.winner(),
        "winning_cells": winning_cells(state.board),
    }


def step(payload: dict) -> dict:
    """Validate the moves so far and, if asked, let an agent play one move."""
    moves = [int(m) for m in payload.get("moves", [])]
    try:
        state = state_from_moves(moves)
    except ValueError as exc:
        raise ValueError(f"illegal move sequence: {exc}") from None

    result: dict = {}
    spec = payload.get("agent")
    if spec and not state.is_terminal():
        budget = max(1, min(int(spec.get("budget", 128)), 5000))
        depth = max(1, min(int(spec.get("depth", 6)), 9))
        agent = get_agent(spec["kind"], budget, depth)
        start = time.perf_counter()
        action = int(agent.select_action(state))
        result["agent_move"] = action
        result["seconds"] = round(time.perf_counter() - start, 3)
        result["agent_name"] = agent.name
        moves = moves + [action]
        state = state.apply_action(action)

    result.update(describe(state, moves))
    return result


class Handler(BaseHTTPRequestHandler):
    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, data: dict) -> None:
        self._send(status, json.dumps(data).encode(), "application/json")

    def do_GET(self) -> None:  # noqa: N802
        if self.path in ("/", "/index.html"):
            self._send(HTTPStatus.OK, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/agents":
            self._json(HTTPStatus.OK, {"agents": AGENTS})
        elif self.path == "/api/openings":
            from evaluation.openings import generate_openings
            self._json(HTTPStatus.OK, {"openings": [list(o) for o in generate_openings()]})
        else:
            self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/api/step":
            self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length) or b"{}")
            self._json(HTTPStatus.OK, step(payload))
        except (ValueError, KeyError, TypeError) as exc:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    def log_message(self, format: str, *args) -> None:  # keep the console quiet
        pass


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Connect Four demo in the browser.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="don't open a browser tab")
    args = parser.parse_args(argv)

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://localhost:{args.port}"
    print(f"Connect Four demo running at {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
