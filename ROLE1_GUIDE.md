# Role 1 Guide: Connect Four Environment and Shared State

This phase implements the shared Connect Four state functions that both UCT
and Gumbel MCTS can call, plus three reference policies: a seeded random
agent, a shallow rule-based agent, and a depth-limited minimax agent. The
learned policy/value network and MCTS implementations are intentionally out of
scope.

## Representation

`environment.py` stores a board as a top-to-bottom NumPy array of shape
`(6, 7)` and dtype `int8`:

| Cell | Meaning |
| --- | --- |
| `0` | empty |
| `1` | Player 1 |
| `-1` | Player 2 |

An action is a column integer from `0` through `6`. A move drops into the
lowest empty row in that column. `apply_move` copies before writing, so the
parent state remains unchanged.

## Gameplay state wrapper

`Connect4State` in `environment.py` is the gameplay-facing wrapper around the
shared functions above. It keeps the same NumPy board representation and adds
the protocol methods required by the search agents:

- `current_player` identifies the player to move as `1` or `-1`.
- `legal_actions()` returns legal columns and returns `[]` after a win or draw.
- `apply_action(column)` delegates gravity and validation to `apply_move`,
  switches players, increments `moves_played`, and returns a new state.
- `is_terminal()` checks the cached winner and the 42-cell board limit.
- `reward(player)` delegates perspective scoring to the shared `reward`
  function.
- `winner()` returns the winner or `0`; `__str__()` prints a readable board.

`state_from_moves([3, 3, 2])` is a deterministic setup helper. It starts
with Player 1 and alternates players while applying the same gameplay
transition used by real games and MCTS. This preserves the useful test-state
features without maintaining a second list-based Connect Four implementation.

## Function map

- `initial_board()` creates the empty state.
- `copy_board(board)` creates independent storage.
- `legal_moves(board)` and `legal_move_mask(board)` enumerate actions.
- `apply_move(board, column, player)` implements the transition function.
- `switch_player(player)` changes the player to move.
- `has_won`/`check_win` and `winner` detect horizontal, vertical, and both
  diagonal directions.
- `is_draw` and `is_terminal` identify terminal states.
- `reward(board, perspective_player)` returns `1`, `-1`, or `0` from either
  player's perspective.
- `to_pettingzoo_observation` and `from_pettingzoo_observation` translate
  between the absolute board and PettingZoo's player-relative two-plane
  observation.

## Course concepts, with a concrete state

The state space is the set of reachable `(6, 7)` boards using the three cell
values above. The action space is the seven columns, although only columns
whose top cell is empty are currently legal. The transition function is the
gravity rule: for example, after actions `3, 3, 2` by players `1, -1, 1`,
the bottom of the board contains:

```text
row 5:  .  .  1  -1  .  .  .
row 4:  .  .  .   1  .  .  .
```

(`.` means empty; columns are zero-based.) The next state is the child board
returned by `apply_move`; the next player is `switch_player(player)`.

A terminal state is reached when either player has four connected pieces or
when every column is full. The reward is perspective-dependent: a Player 1
win is `+1` for Player 1 and `-1` for Player 2; a draw is `0` for both.
Non-terminal positions also return `0`, leaving the MCTS rollout/evaluation
code free to provide its estimate.

## PettingZoo connection

PettingZoo Connect Four represents an observation as `(6, 7, 2)` planes:
plane 0 contains the observing player's pieces and plane 1 contains the
opponent's pieces. It also supplies a length-7 `action_mask`. The conversion
functions preserve the absolute board while changing which pieces appear in
plane 0. The test suite replays legal column sequences through this shared
transition and checks the same mask and round-trip board after every move.

## How MCTS uses this layer

At a search node, MCTS stores a board and the player to move. It calls
`legal_moves` to expand actions, calls `apply_move` to create child states,
and calls `switch_player` for the child player. During a rollout it checks
`is_terminal`; if terminal, `reward` supplies the backed-up outcome. The
`legal_move_mask` can be passed to a policy network so illegal full columns
receive zero probability. Because transitions copy boards, separate tree
branches are safe to simulate independently.

The implementation favors small array operations and an early-exit win scan.
For a later optimization pass, callers can cache legal moves or terminal
metadata in a search node, but the pure functions are the correctness baseline.

## Reference agents

`agents/reference_agents.py` defines two agents. Like every agent in the
project, they subclass `Agent` from `agents/base_agent.py`, so the tournament
can call them with a game state:

```python
action = agent.select_action(state)          # tournament / common interface
action = agent.choose_move(board, player)    # same decision on a raw board
```

`select_action` reads `state.board` and `state.current_player` and passes them
to `choose_move`, so both calls always give the same answer.

`RandomAgent` calls the shared `legal_moves` function and samples uniformly
from the returned columns using a NumPy random generator. A seed makes the
sequence reproducible, which is important when comparing algorithms: a test
or experiment can replay the same random policy decisions. The agent never
chooses a full column because full columns are absent from `legal_moves`.

`RuleBasedAgent` is a heuristic policy. For every legal action it first uses
`apply_move` and `has_won` to ask, “Would I win immediately?” If not, it checks
each legal column as an opponent move and blocks the first column that would
let the opponent win. If neither tactic applies, it orders actions by
distance from the center column, column 3. Ties go toward the lower column
index, giving the deterministic order `3, 2, 4, 1, 5, 0, 6` on an empty
board. Both agents raise an error on a terminal board instead of returning an
invalid action.

### Policy difference

A random policy uses no board strategy: every legal action has equal
probability. It is useful as a simple lower-bound baseline and as a sanity
check for the game loop. A heuristic policy uses domain knowledge but does not
search an entire game tree. The rule agent can see one move ahead for a win or
block, then applies a positional preference. It is therefore stronger and
more predictable than random play, while remaining much cheaper and simpler
than minimax or MCTS.

### Why the center matters

Column 3 is part of more possible horizontal and diagonal four-in-a-row lines
than an edge column. A piece near the center can support threats in more
directions and can participate in winning patterns on either side. Center
control is only a fallback here: an immediate win always outranks it, and an
opponent's immediate win is always blocked first.

### Decision traces

Winning example for Player 1:

```text
columns:  0  1  2  3  4  5  6
row 5:    1  1  1  .  .  . -1
row 4:    .  .  .  .  .  . -1
```

The agent obtains legal columns, tests column 0, then 1, then 2, and finds
that placing in column 3 creates four horizontal Player 1 pieces. It returns
`3` immediately; center preference is never reached.

Blocking example for Player 1:

```text
columns:  0  1  2  3  4  5  6
row 5:   -1 -1 -1  .  .  .  1
row 4:    .  .  .  .  .  .  1
```

Player -1 would win by playing column 3. Player 1 has no immediate winning
move, so the agent simulates the opponent in each legal column, detects that
column 3 gives -1 four in a row, and returns `3` to block it.

The tests exercise both traces, center fallback, nearest-center fallback when
the center is full, reproducible random sequences, legal-action guarantees,
terminal-state handling, and input immutability.

### Why these baselines matter

The random agent establishes how well an agent performs with no strategic
knowledge. The rule agent measures the value of a small amount of hand-written
domain knowledge. UCT and Gumbel MCTS can then be compared against both
baselines under the same state representation and action interface. This
helps separate gains from search, Gumbel selection, and later learned policy
or value networks.

## Minimax reference agent

`agents/minimax_agent.py` adds `MinimaxAgent(depth=6,
use_alpha_beta=True)`. It uses the same interface as the other agents:

```python
action = MinimaxAgent(depth=6).select_action(state)
```

### Functions and parameters

- `_score_window(window, player)` scores one group of four cells. It rewards
  two or three of `player`'s pieces when the rest of the window is empty, and
  subtracts the corresponding opponent threats.
- `evaluate_board(board, player)` first checks terminal outcomes, then adds
  center control and all horizontal, vertical, and diagonal four-cell window
  scores from `player`'s perspective.
- `center_first_moves(board)` calls the shared `legal_moves` function and
  returns columns ordered `3, 2, 4, 1, 5, 0, 6` when all are open. This makes
  the search examine promising central moves first.
- `MinimaxAgent(depth, use_alpha_beta)` stores the number of plies and whether
  pruning is enabled. Depth 6 means six individual moves, not six complete
  turns (a complete turn contains one move by each player, so six turns would
  be twelve plies).
- `select_action(state)` is the common-interface entry point; it calls
  `choose_move(state.board, state.current_player)`.
- `choose_move(board, player)` evaluates each legal root move and returns
  the action with the largest backed-up value. It initializes the root as a
  maximizing node because values are measured for the requested player.
- `_minimax(board, depth_remaining, player_to_move, root_player, alpha, beta)`
  is the recursive search. It creates child boards with shared `apply_move`,
  switches turns with shared `switch_player`, and alternates max/min behavior
  based on whether `player_to_move == root_player`.

### Base cases and terminal priority

The recursion stops in either of two cases. If `is_terminal(board)` is true,
the result is a win, loss, or draw. If `depth_remaining == 0`, the search has
reached its horizon and calls the heuristic on a nonterminal board. Terminal
states are checked first, so a real win or loss is never replaced by a rough
positional estimate. `WIN_SCORE = 1,000,000`, while the ordinary heuristic is
much smaller; therefore wins and losses always dominate center or window
preferences.

### Heuristic weights

The current constants are:

| Feature | Weight |
| --- | ---: |
| Each own center-column piece | `+3` |
| Own two pieces plus two empty cells | `+10` |
| Own three pieces plus one empty cell | `+100` |
| Opponent two pieces plus two empty cells | `-10` |
| Opponent three pieces plus one empty cell | `-100` |
| Terminal win/loss | `+/-1,000,000` |

The weights express a simple urgency ordering: creating a three-piece threat
is more valuable than a two-piece potential, and allowing the opponent's
three-piece threat is correspondingly dangerous. Center control receives a
smaller score because it is useful positional structure but not an immediate
tactical threat. A four-cell window containing both players is worth zero,
because neither player can complete that window without changing an occupied
cell. The values are intentionally interpretable baseline weights rather than
learned parameters.

### Recursive search example

Consider this abstract two-ply tree from Player 1's perspective:

```text
                         root: MAX
                       /          \\
                  move A          move B
                  MIN              MIN
                /     \\         /     \\
             A1=+4   A2=+2    B1=+1   B2=+3
```

At the `A` node, the opponent minimizes, so `min(+4, +2) = +2`. At the `B`
node, `min(+1, +3) = +1`. Back at the root, Player 1 maximizes and chooses
`A`, because `max(+2, +1) = +2`. In Python, the root loop in `choose_move`
performs the first max operation, while `_minimax` performs the MIN operation
when `player_to_move` is the opponent and the MAX operation when it equals
`root_player`.

### Alpha-beta meaning and pruning example

`alpha` is the best value the maximizing player can already guarantee along
the path. `beta` is the best value the minimizing player can already guarantee
for the minimizing side. A branch is pruned when `alpha >= beta`: the other
player already has a better alternative, so exploring this branch cannot
change the ancestor's choice.

For example, search left-to-right in this tree:

```text
                 MAX
                /   \\
             left   right
             MIN     MIN
            /  \\    /  \\
           5    6   2    X
```

The left MIN node returns `5`, so the root has `alpha = 5`. The right MIN node
first sees `2`, so it sets `beta = 2`. Now `alpha (5) >= beta (2)`, and `X` is
pruned: the right MIN node will choose `2` regardless of `X`, and MAX already
has a left option worth `5`. In `_minimax`, the maximizing branch checks
`alpha >= beta` after updating alpha; the minimizing branch checks it after
updating beta and increments `last_prunes` when it cuts off the loop.

The implementation exposes `last_nodes_searched` and `last_prunes` after each
`select_action` call. Setting `use_alpha_beta=False` runs the same depth and
move ordering without cutoffs, making a direct node-count comparison possible.

### Complexity and comparison with MCTS

With branching factor `b` and depth `d`, plain minimax visits approximately
`O(b^d)` positions and uses `O(d)` recursion stack space, apart from board
copies. With ideal move ordering, alpha-beta pruning reduces the effective
search to about `O(b^(d/2))`; in the worst case it remains `O(b^d)`. The
center-first ordering helps alpha-beta approach its better case by examining
strong candidate moves early, though it does not guarantee perfect pruning.

Minimax systematically explores a bounded adversarial tree and assumes an
optimal opponent. MCTS instead samples and expands parts of the tree based on
simulation statistics, so it can search deeper selectively and can work with
stochastic policies or learned value estimates. Minimax is deterministic for
the same board, depth, weights, and move ordering; MCTS is generally budget-
and-randomness-dependent. This minimax agent is therefore a useful reference
point between the shallow rule policy and the later UCT/Gumbel MCTS agents.

## Validation and limitations

`tests/test_environment.py` covers initialization, copying, legal moves and
masks, gravity, invalid inputs, player switching, all win directions, draws,
terminal states, perspective rewards, PettingZoo round trips, the
`Connect4State` gameplay wrapper, and a legal sequence/mask compatibility
check. `tests/test_reference_agents.py` covers
legal random actions, seeded reproducibility, immediate wins, blocking,
center preference, terminal boards, and input immutability.
`tests/test_minimax_agent.py` covers minimax winning and blocking moves, legal
actions, terminal scores and states, configurable depth, depth-one node count,
alpha-beta node reduction, pruning, and input immutability. The repository does
not currently declare PettingZoo as a project dependency. In the development
environment, a depth-4 comparison on a midgame board visited 2,759 nodes
without pruning and 196 nodes with alpha-beta pruning, with 74 cutoffs; both
searches selected column 3. PettingZoo's real
Connect Four environment was also driven through the identical eight-action
sequence and every resulting observation round-tripped to the same shared
board. PettingZoo imports its renderer unconditionally; because `pygame` could
not build on Python 3.14 without SDL headers, that one-off check stubbed only
the unused renderer module and did not change project code.

The functions assume a valid reachable board when interpreting game meaning;
they validate shape and cell values, but do not reject impossible histories
(for example, a board with simultaneous winners or an incorrect piece-count
difference). Such history validation is unnecessary for MCTS-generated states
and can be added at the environment boundary if data loading requires it.

## Policy/value network

The network code lives in `network/` and needs PyTorch (`torch` in
`requirements.txt`). Its tests use `pytest.importorskip`, so they are skipped,
not failed, on a machine without PyTorch.

### Board encoding (`network/encoding.py`)

`encode_state(state)` returns a `(3, 6, 7)` float32 array from the point of
view of the player to move:

| Plane | Contents |
| --- | --- |
| 0 | `1` where the player to move has a piece |
| 1 | `1` where the opponent has a piece |
| 2 | all `1` (lets convolutions tell empty cells from the zero padding) |

Because the mover's pieces are always plane 0, one set of weights plays both
sides. `state_mask(state)` gives the legal-move mask, and
`mirror_planes`/`mirror_policy` flip a position left-to-right (Connect Four
is mirror-symmetric, so every example can be doubled for free).

### Network (`network/model.py`, shared interface #3)

`PolicyValueNet` is a small residual CNN (default 64 channels, 4 residual
blocks, about 300k parameters):

- a 3x3 convolution stem, then `num_blocks` residual blocks;
- a **policy head** that outputs 7 logits, one per column;
- a **value head** that outputs one number through `tanh`, so it is in
  `[-1, 1]`.

`net.predict(state)` returns `(policy, value)`: `policy` is a length-7 array
with full columns set to exactly 0 (illegal logits are set to `-inf` before
the softmax), and `value` is the expected outcome for the player to move.

`make_network_evaluator(net)` wraps the network in the same
`state -> (priors, value)` signature as `make_random_rollout_evaluator` in
`agents/standard_mcts.py`, so PUCT is just:

```python
from agents.standard_mcts import MCTS, puct_score
from network.model import PolicyValueNet, make_network_evaluator

search = MCTS(num_simulations=128,
              evaluator=make_network_evaluator(net),
              select_score=puct_score)
```

Gumbel MCTS can use the same priors for Gumbel sampling and scoring.
`agents/network_agent.py` adds `NetworkPolicyAgent`, which plays the policy
with no search, as a quick checkpoint sanity check.

### Training step (`network/training.py`)

A `TrainingExample` stores `planes` (the encoding above), `policy` (the MCTS
visit distribution over 7 columns) and `value` (the game outcome for the
player to move in that position). `make_example(state, visit_distribution,
final_state)` builds one from `MCTS.visit_distribution(root)` and the finished
game, using `final_state.reward(state.current_player)` so the sign is always
from the mover's point of view. This is the proposed format for shared
interface #5. Kennedy's self-play examples (`state`, `player`, `policy`,
`value`) are also accepted directly by `train_step` and `train_on_examples`;
`to_training_example` encodes their `state` automatically.

The loss for a batch is

```text
policy loss = mean( -sum_a pi(a) * log p(a) )    cross-entropy with visit probs
value loss  = mean( (z - v)^2 )                  MSE with game outcome
total       = policy loss + value loss           (+ weight decay in Adam)
```

`train_step(net, optimizer, batch)` runs one gradient step;
`train_on_examples(...)` runs seeded, shuffled epochs with mirror
augmentation; `save_checkpoint`/`load_checkpoint` store the weights together
with the network size and any extra info such as the training seed.

### Validation

`tests/test_network.py` checks the encoding and its perspective swap, masking
of full columns, value range, the evaluator contract inside Kennedy's MCTS with
PUCT, outcome signs in `make_example`, policy validation, mirror augmentation,
that the network can overfit a tiny dataset, seeded reproducibility, and
checkpoint round trips. As an end-to-end check, the default network trained
for four epochs (about 25 seconds on a CPU) on 8,682 positions from noisy
rule-based games won 40 of 40 games against `RandomAgent` with no search.

## Performance note: fast `apply_action`

MCTS creates thousands of states per move, so `Connect4State.apply_action`
skips work that cannot change the answer:

- It does not re-validate the child board: the parent is already valid and
  only one legal piece was added.
- It checks for a win only through the piece just dropped
  (`_wins_through`), instead of scanning all 42 cells.
- `legal_actions()` and `reward()` reuse what the state already knows.

Boards coming from outside still go through the fully validated
`Connect4State(...)` constructor. `tests/test_environment.py` replays 300
random games and checks after every move that the fast path matches the
validated functions exactly. On the same machine, 256-simulation MCTS went
from about 0.42 s to 0.017 s per move (about 25x), and the full test suite
from about 83 s to about 9 s.
