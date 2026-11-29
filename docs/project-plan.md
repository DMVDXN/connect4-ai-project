# Project Plan: Baselines

How the baseline work is divided, who owns each part, and when it is due. For the research question and experiment design, see the [project proposal](proposal.md). For the professor's requirements, see the [proposal assignment](assignment-proposal.md).

## Roles

| Role | Owner | Scope |
|---|---|---|
| 1. Environment & Reference Agents | Landon | Game environment, random / rule-based / minimax agents |
| 2. Standard MCTS | Kennedy | Shared MCTS components, UCT-based MCTS |
| 3. Gumbel-Style MCTS | Amari | Gumbel sampling, sequential halving, Gumbel MCTS |
| 4. Infrastructure & Evaluation | Daniel | Repo setup, agent interface, openings, tournaments, results |

### Role 1: Environment & Reference Agents (Landon)
- Set up the Connect Four environment and shared game-state functions
- Implement random, rule-based, and minimax agents
- Test the environment and agents

### Role 2: Standard MCTS (Kennedy)
- Implement shared MCTS components (expansion, rollouts, backpropagation, etc.)
- Implement standard MCTS using UCT
- Support different simulation budgets and test the agent

### Role 3: Gumbel-Style MCTS (Amari)
- Implement Gumbel sampling and sequential halving
- Implement Gumbel MCTS using the shared MCTS components
- Support different simulation budgets and test the agent

### Role 4: Infrastructure & Evaluation (Daniel)
- Set up the repo structure, dependencies, and common agent interface
- Generate shared opening positions
- Implement the round-robin tournament and head-to-head evaluation
- Set up results collection and visualization

## Dependencies between roles

- **Every agent** (Roles 1–3) implements the common agent interface from Role 4.
- **Every agent and the evaluation code** use the game environment and game-state functions from Role 1.
- **Gumbel MCTS** (Role 3) is built on the shared MCTS components from Role 2.
- **Evaluation** (Role 4) needs working agents from Roles 1–3 to run tournaments.

Ground rules:
- Don't change the common agent interface without telling the team.
- Gumbel MCTS should reuse the shared MCTS components, not duplicate them.
- If you need to change something another role owns, check with its owner first.

## Timeline

| Date | Milestone |
|---|---|
| Nov 28 | Individual implementations complete |
| Nov 29–30 | Integrate, fix bugs, and run experiments together |
| TBD | Final submission deadline |

## Task tracking

Specific tasks for each role are tracked as [GitHub issues](https://github.com/DMVDXN/connect4-ai-project/issues):

| Role | Issues |
|---|---|
| 1. Environment & Reference Agents | #1 Connect Four environment, #2 Random and rule-based agents, #3 Minimax with alpha-beta |
| 2. Standard MCTS | #5 Shared MCTS components, #6 Standard MCTS agent, #7 Test standard MCTS |
| 3. Gumbel-Style MCTS | #8 Gumbel sampling and sequential halving, #9 Gumbel MCTS agent, #10 Test Gumbel MCTS |
| 4. Infrastructure & Evaluation | #4 Repository infrastructure, #11 Round-robin evaluation, #12 Budget experiments and plots |
