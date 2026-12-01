Role 1: Environment, Reference Agents & Network (Landon)

Set up the Connect Four environment and fast shared game-state functions (copy board, legal moves, make move, check winner)
Implement random, rule-based, and minimax (depth 6) agents
Convert boards into network input, with a legal-move mask
Build the small convolutional policy/value network and its training step (policy loss on visit probabilities, value loss on game outcome)

Reasoning: the reference agents are the quickest part of the original Role 1, so this role has room for the network, and it already owns the board representation the network needs.

Role 2: Standard MCTS & Self-Play (Kennedy)

Implement shared MCTS components with replaceable root selection, leaf evaluation, and per-node priors
Implement standard MCTS with UCT and random rollouts
Implement PUCT using the network's prior and leaf values
Run self-play games with PUCT to produce training data (positions, visit probabilities, outcomes)

Reasoning: the proposal says self-play uses PUCT, which is your search, so generating the training data belongs with you.

Role 3: Gumbel-Style MCTS (Amari)

Implement Gumbel sampling without replacement and sequential halving at the root
Implement the no-network version (uniform prior, which reduces to sequential halving)
Implement the network version using the learned policy prior, following Danihelka et al. Sections 2–3 and Algorithm 2
Support different simulation budgets and test both versions

Reasoning: the network version is a real addition to Role 3's work, not just a setting change, since it uses the policy's outputs in the sampling and scoring.

Role 4: Infrastructure, Training Runs & Evaluation (Daniel)

Set up the repo, dependencies, and a common agent interface
Run the training loop (connecting Role 2's self-play and Role 1's network) across three seeds, and save checkpoints
Generate the 25 shared openings
Implement the round-robin at 128 simulations, the head-to-head budget sweep, and the trained-vs-initial checkpoint evaluation
Collect results, compute averages and confidence intervals, and make plots

Interfaces to agree on before anyone codes

These are what let four people build separately and still fit together:

Game-state functions (Role 1 → everyone): exactly what functions exist and what they return.

Agent interface (Role 4 → everyone): how every agent receives a board and returns a move, including the budget and random seed.

Network interface (Role 1 → Roles 2 and 3): given a board, it returns a policy over 7 columns and a value, from the current player's perspective.

Root selection hook (Role 2 → Role 3): how the Gumbel root procedure plugs into the shared MCTS loop.
