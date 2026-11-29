# connect4-ai-project

CS 557 group project comparing standard and Gumbel-style MCTS in Connect Four, with and without a policy/value network trained through self-play.

**Main question:** does Gumbel-style MCTS play better than standard MCTS under the same simulation budget, and how does a learned policy/value network change that comparison? See the [project proposal](docs/proposal.md) for the full experiment design.

## Team

| Role | Owner | Issues |
|---|---|---|
| 1. Environment & Reference Agents | Landon | #1, #2, #3 |
| 2. Standard MCTS | Kennedy | #5, #6, #7 |
| 3. Gumbel-Style MCTS | Amari | #8, #9, #10 |
| 4. Infrastructure & Evaluation | Daniel | #4, #11, #12 |

Role details, dependencies and the timeline are in [docs/project-plan.md](docs/project-plan.md).

## Setup

Requires Python 3.10 or newer ([download](https://www.python.org/downloads/)). On Windows, tick **"Add python.exe to PATH"** during install.

### Quick setup

Clone the repo, then run the setup script for your system:

```bash
git clone https://github.com/DMVDXN/connect4-ai-project.git
cd connect4-ai-project
```

- **Windows (PowerShell):** `powershell -ExecutionPolicy Bypass -File setup.ps1`
- **macOS / Linux:** `bash setup.sh`

The script creates a `.venv` virtual environment, installs the dependencies, checks that the Connect Four environment loads, and runs the tests. It ends with `Setup complete.` and is safe to run again. You can rerun it after `requirements.txt` changes.

Then activate the environment in each new terminal:

- **Windows (PowerShell):** `.venv\Scripts\Activate.ps1` (if PowerShell blocks it, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once)
- **macOS / Linux:** `source .venv/bin/activate`

In VS Code, also press `Ctrl+Shift+P` → **Python: Select Interpreter** and pick the one in `.venv`, so the editor and the Testing panel use it.

### Manual setup

If the script doesn't work for you, these are the same steps by hand:

```bash
python -m venv .venv
```

Activate the virtual environment:

- **Windows (PowerShell):** `.venv\Scripts\Activate.ps1`
- **macOS / Linux:** `source .venv/bin/activate`

Then install the dependencies:

```bash
pip install -r requirements.txt
```

Check that the environment works:

```bash
python -c "from pettingzoo.classic import connect_four_v3; env = connect_four_v3.env(); env.reset(); print('ok')"
```

> **Note:** we use `pygame-ce` instead of `pygame`. PettingZoo's Connect Four imports `pygame`, and the original package fails to install on newer Python versions (e.g. 3.14). `pygame-ce` installs under the same name and works everywhere. If you already have `pygame` installed in the same environment, uninstall it first.

## Running tests

```bash
pytest
```

## Repository layout

```
connect4-ai-project/
├── environment.py        # Game state and PettingZoo wrapper (Role 1)
├── agents/
│   ├── base_agent.py     # Common agent interface (Role 4)
│   ├── random_agent.py   # Random agent (Role 1)
│   ├── rule_based.py     # Win/block rule-based agent (Role 1)
│   ├── minimax.py        # Minimax with alpha-beta, depth 6 (Role 1)
│   ├── mcts_core.py      # Shared MCTS components (Role 2)
│   ├── mcts.py           # Standard MCTS with UCT (Role 2)
│   └── gumbel_mcts.py    # Gumbel-style MCTS (Role 3)
├── evaluation/
│   ├── openings.py       # 25 shared opening positions (Role 4)
│   ├── evaluate.py       # Round-robin and head-to-head runner (Role 4)
│   ├── metrics.py        # Win/draw/loss rates, confidence intervals (Role 4)
│   └── plot_results.py   # Win rate vs. simulation budget plots (Role 4)
├── tests/                # One test file per module
└── docs/                 # Proposal, assignment, project plan
```

Most of these files don't exist yet. Each one is created by its owner's issue (see the Team table above).

## Agent interface

Every agent subclasses `Agent` from [agents/base_agent.py](agents/base_agent.py) and implements one method:

```python
from agents.base_agent import Agent

class MyAgent(Agent):
    def select_action(self, state) -> int:
        # Return a column 0-6 from state.legal_actions().
        # Don't modify `state`; use state.apply_action(a) to get a copy.
        ...
```

- **`select_action(state)`** returns the column to play. It must be legal and must not change `state`.
- **`self.rng`** is a NumPy random generator seeded by `Agent(seed=...)`. Use it for all randomness (rollouts, tie-breaks, Gumbel noise) so experiments are reproducible.
- **`reset()`** is called before each game. Override it if your agent keeps anything between moves, such as a search tree.
- **`name`** labels the agent in results. Pass `name="mcts-128"` etc. to tell configurations apart.

The `GameState` protocol in the same file lists what agents can call on a state: `current_player`, `legal_actions()`, `apply_action(action)`, `is_terminal()` and `reward(player)`. The real class will come from `environment.py` (#1). **Landon:** this is a proposal, so let's agree on these names before building on them.

## Documents

- [Project proposal](docs/proposal.md)
- [Project plan: roles, dependencies, timeline](docs/project-plan.md)
- [Assignment: final project proposal](docs/assignment-proposal.md)
