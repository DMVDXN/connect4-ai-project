# Connect Four: Gumbel-Style vs. Standard MCTS

Course project comparing Gumbel-style Monte Carlo Tree Search with standard MCTS under equal simulation budgets, with and without a policy/value network trained by self-play.

**Team:** Landon M · Amari B · Kennedy B · Daniel O

## Contents

- [Running the Code](#running-the-code)
- [Roles and Responsibilities](#roles-and-responsibilities)
- [Shared Interfaces](#shared-interfaces)
- [Fairness Rules for Search Comparisons](#fairness-rules-for-search-comparisons)
- [Timeline](#timeline)
- [Responsibility Summary](#responsibility-summary)

---

## Running the Code

Set up once with `./setup.sh` (macOS/Linux) or `.\setup.ps1` (Windows), then activate `.venv`. Run everything from the repo root.

| What | Command |
|---|---|
| Tests | `python -m pytest` |
| Self-play training (one seed) | `python -m training.loop --seed 0` (checkpoints in `checkpoints/seed0/`; `--resume` to continue) |
| Trained vs. initial network | `python -m evaluation.checkpoint_eval --out results/trained_vs_initial.csv` |
| Round-robin tournament | `python -m evaluation.evaluate --out results/round_robin.csv` (add `--checkpoint <file>` to include the network-guided agents) |
| Gumbel vs. standard MCTS budget sweep | `python -m evaluation.head_to_head --out results/gumbel_vs_uct.csv` (with `--checkpoint <file>`: Gumbel+net vs. PUCT+net) |
| Charts from results | `python -m evaluation.plot_results --round-robin results/round_robin.csv --anchor Random --out results/figures` |
| Report tables (Markdown, LaTeX, CSV) | `python -m evaluation.tables --round-robin results/round_robin.csv --anchor Random --out results/tables` |
| Live demo in the browser | `python -m webdemo` (opens http://localhost:8000) |
| Live demo in the terminal | `python demo.py` or `python demo.py --watch minimax mcts` |

**Evaluation code** (`evaluation/`):
- `openings.py`: the 25 shared openings (4 random moves each, fixed seed, so everyone gets the same list).
- `evaluate.py`: game runner and round robin. Every pair plays each opening twice, swapping sides. One CSV row per game.
- `head_to_head.py`: `budget_sweep(make_a, make_b, openings)` plays two agents at budgets 2–256; run as a module for the Gumbel vs. standard MCTS sweep.
- `metrics.py`: Elo (fitted to all games at once) with bootstrap intervals over openings, paired score intervals, win/draw/loss rates.
- `plot_results.py`: Elo, head-to-head score grid, win/draw/loss bars, and score vs. budget.
- `tables.py`: standings (W/D/L, score, Elo with interval), head-to-head scores, and one table per budget sweep.

Any agent that subclasses `agents.base_agent.Agent` can be added to the tournament; see `default_agents()` in `evaluation/evaluate.py`.

---

## Roles and Responsibilities

Four roles cover the full proposal: the no-network baselines, the policy/value network, self-play training, and evaluation.

### Role 1: Environment, Reference Agents & Network — *Landon*

- Set up the Connect Four environment and fast shared game-state functions:
  - Copy board
  - Legal moves
  - Make a move
  - Check winner
  - Terminal check
  - Current player
- Implement the reference agents:
  - Random
  - Rule-based (take immediate wins, block threats)
  - Minimax with alpha-beta pruning (depth 6)
- Convert boards into network input, with a legal-move mask.
- Build the small convolutional policy/value network.
- Implement the training step:
  - Policy loss on visit probabilities
  - Value loss on game outcomes

> **Reasoning:** The reference agents are the quickest part of the original Role 1, so this role has room for the network. It also owns the board representation the network needs.

### Role 2: Standard MCTS & Self-Play — *Kennedy*

- Implement shared MCTS components with:
  - Replaceable root selection
  - Replaceable final move selection
  - Replaceable leaf evaluation
  - Per-node priors
- Implement standard MCTS with UCT and random rollouts.
- Implement PUCT using the network's policy priors and leaf values.
- Implement the visit distribution (the policy training target).
- Run self-play games with PUCT, including move sampling early in the game and any root exploration noise the Jiralerspong et al. setup specifies.
- Produce training examples:
  - Board positions
  - Visit probabilities
  - Game outcomes

> **Reasoning:** The proposal specifies that self-play uses PUCT. Since this role owns the PUCT search, it also generates the training data.

### Role 3: Gumbel-Style MCTS — *Amari*

- Implement Gumbel sampling without replacement and sequential halving at the root.
- Implement Gumbel final move selection, following Danihelka et al., Sections 2–3 and Algorithm 2.
- Implement two versions, both built on the shared MCTS components:
  - **Without a network:** uniform priors, which reduces the method to sequential halving over all legal moves.
  - **With a network:** the learned policy prior used in sampling and scoring.
- Support different simulation budgets and test both versions.

> **Reasoning:** The network version is a real addition rather than a configuration change, since it uses the policy's outputs in sampling and scoring.

### Role 4: Infrastructure, Training Runs & Evaluation — *Daniel*

- Set up the repository, dependencies, and the common agent interface.
- Run the training loop, connecting Role 2's self-play and Role 1's network, across three random seeds, and save checkpoints.
- Generate the 25 shared openings.
- Implement the experiments:
  - Round-robin tournament at 128 simulations
  - Head-to-head budget sweep (2 to 256 simulations)
  - Trained-versus-initial checkpoint evaluation
- Collect results, compute averages and confidence intervals, and make plots.

> **Reasoning:** This role connects everyone's components, so owning the interfaces, training runs, and experiments keeps integration in one place.

---

## Shared Interfaces

Agree on these five interfaces **before coding**, so each person can build separately and the pieces still fit together.

| # | Interface | Owner | Used by | What it defines |
|:-:|---|:-:|:-:|---|
| 1 | Game state | Role 1 | All roles | Copy board, legal moves, make a move, check winner, terminal check, current player: names, parameters, and return values. Also player numbering and what the winner check returns for a draw. |
| 2 | Agent | Role 4 | All roles | How an agent receives a game state and returns a move, and how the simulation budget and random seed are passed in. |
| 3 | Network | Role 1 | Roles 2, 3 | Given a board, returns a policy over the 7 columns (illegal moves masked to zero) and a value from the current player's perspective. |
| 4 | Root selection hook | Role 2 | Role 3 | How Gumbel replaces both the per-simulation root choice and the final move choice, and how it keeps state during one search (which candidates remain in sequential halving). |
| 5 | Training data format | Role 2 | Roles 1, 4 | How each self-play example stores the board (in the network's input encoding), the visit distribution over 7 columns, and the outcome from that position's player-to-move perspective. |

> [!IMPORTANT]
> Interfaces 4 and 5 carry the most integration risk. Interface 4 shapes how the shared MCTS class is structured, and interface 5 is where an outcome's sign is easiest to get wrong.

---

## Fairness Rules for Search Comparisons

Roles 2 and 3 must count computation identically, or the budget sweep compares unequal agents.

- **One simulation means the same work** in both methods: one leaf evaluation (one rollout, or one network call).
- **Root expansion is handled the same way** in both: either both count it toward the budget or neither does.
  - [ ] *To decide (Kennedy + Amari):* does root expansion count toward the budget?
- **Below the root, both use the same search rule** within each comparison; only root selection and final move selection differ.
- **With the network, both use the same frozen checkpoint** for a given training seed.

---

## Timeline

Work in three phases so a working tournament exists early and training starts as soon as possible. Fill in dates from the actual project deadline.

### Phase 1: No-Network Agents — *target: [date]*

- [ ] Agree on all five shared interfaces
- [ ] Environment and game-state functions
- [ ] Reference agents (random, rule-based, minimax)
- [ ] Standard MCTS with UCT
- [ ] No-network Gumbel (sequential halving)
- [x] Working round-robin among the no-network agents

### Phase 2: Network and Training — *target: [date]*

- [ ] Policy/value network and training step
- [ ] PUCT and self-play
- [ ] Network-guided Gumbel
- [x] Training runs across three seeds, with checkpoints

> [!TIP]
> Start training runs as early as possible, since three seeds of self-play take real time to run.

### Phase 3: Experiments and Write-Up — *target: [date]*

- [x] Round-robin at 128 simulations
- [x] Head-to-head budget sweep
- [x] Trained-vs-initial checkpoint evaluation
- [x] Plots, averages, and confidence intervals
- [ ] Final report

> [!NOTE]
> If training runs late or the network ends up weak, the comparisons still run; report the network's strength honestly.

TRAINING EXAMPLE FORMAT (interface 5; confirm with Landon and Daniel):
  state   the position BEFORE the move (a Connect4State). Converting it to
          the network's input encoding is Role 1's job, so we store the
          state itself rather than guessing the encoding.
  player  the player to move in that position (1 or -1)
  policy  list of 7 floats, one per column, summing to 1; 0.0 for full
          columns. This is the search's visit distribution: the network's
          policy training target.
  value   the final game result from `player`'s perspective: +1 win,
          -1 loss, 0 draw. The network's value training target.

## Responsibility Summary

| Role | Team member | Primary responsibilities | Interfaces owned |
|---|---|---|---|
| Role 1 | Landon | Environment, reference agents, neural network | Game state, network |
| Role 2 | Kennedy | Shared MCTS, UCT, PUCT, self-play, training data | Root selection hook, training data format |
| Role 3 | Amari | Gumbel sampling, sequential halving, Gumbel-style MCTS | — |
| Role 4 | Daniel | Infrastructure, training runs, evaluation, results analysis | Agent |
