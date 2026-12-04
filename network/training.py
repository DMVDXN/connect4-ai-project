"""Training step for the policy/value network (Role 1).

Training data format (proposed for shared interface #5, owned by Role 2):
each self-play example is a ``TrainingExample`` with

* ``planes``: the position encoded with ``encode_state`` -> ``(3, 6, 7)``
* ``policy``: the MCTS visit distribution as a length-7 array that sums to 1
  (0 for columns that were not legal)
* ``value``: the final game outcome **from the point of view of the player who
  was to move in that position**: +1 if they went on to win, -1 if they lost,
  0 for a draw

Kennedy's self-play examples (``agents/self_play.py``: objects with ``state``,
``policy`` and ``value``) are accepted directly by every training function and
converted with ``to_training_example``.

``make_example(state, visit_distribution, final_state)`` builds one directly
from ``MCTS.visit_distribution(root)`` and the game's final state, which is
where the outcome sign is easiest to get wrong.

Loss for one batch:

    policy loss = mean over examples of  -sum_a  pi(a) * log p(a)
    value loss  = mean over examples of  (z - v)^2
    total       = policy loss + value_weight * value loss

where ``pi`` is the visit distribution, ``p`` the network's masked policy,
``z`` the outcome and ``v`` the network's value. L2 regularisation comes from
the optimizer's ``weight_decay``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from environment import COLS
from network.encoding import (
    encode_state,
    mask_from_planes,
    mirror_planes,
    mirror_policy,
)
from network.model import NetworkConfig, PolicyValueNet, masked_log_softmax


@dataclass
class TrainingExample:
    planes: np.ndarray  # (3, 6, 7) float32: the encoded position
    policy: np.ndarray  # (7,) float32, sums to 1: what MCTS chose (the "teacher")
    value: float        # outcome for the player to move: +1 / 0 / -1


def make_example(state, visit_distribution: dict, final_state) -> TrainingExample:
    """Build a training example for one position of a finished game.

    Args:
        state: The position the search was run on.
        visit_distribution: ``{column: probability}`` from
            ``MCTS.visit_distribution(root)``.
        final_state: The terminal state the game ended in.
    """

    # We can only know the outcome once the game is finished.
    if not final_state.is_terminal():
        raise ValueError("final_state must be terminal")

    # Turn the {column: probability} dictionary into a length-7 array.
    # Columns MCTS never visited stay at 0.
    policy = np.zeros(COLS, dtype=np.float32)
    legal = set(state.legal_actions())
    for column, prob in visit_distribution.items():
        # A probability on a full column means the search data is broken.
        if column not in legal:
            raise ValueError(f"visit distribution puts mass on illegal column {column}")
        policy[column] = prob

    # Rescale so the probabilities add up to exactly 1. This also lets callers
    # pass raw visit counts like {3: 40, 4: 10} instead of probabilities.
    total = policy.sum()
    if total <= 0:
        raise ValueError("visit distribution must have positive total mass")
    policy /= total

    # The key step: score the final result from the point of view of the
    # player who was moving in THIS position, not always Player 1. If they
    # went on to win, the network should learn "this position is good (+1)
    # for whoever is to move here".
    outcome = float(final_state.reward(state.current_player))
    return TrainingExample(encode_state(state), policy, outcome)


def to_training_example(example) -> TrainingExample:
    """Convert a self-play example to a ``TrainingExample`` (or pass one through).

    Accepts Kennedy's self-play examples, which store the raw ``state``, a
    length-7 ``policy`` list and the ``value`` for the player to move.
    """

    # Already in our format: nothing to do.
    if isinstance(example, TrainingExample):
        return example
    # Self-play format: encode the raw game state into network input planes.
    # Her value already uses the "player to move" point of view, same as ours.
    if hasattr(example, "state") and hasattr(example, "policy") and hasattr(example, "value"):
        return TrainingExample(
            encode_state(example.state),
            np.asarray(example.policy, dtype=np.float32),
            float(example.value),
        )
    raise TypeError(f"cannot use {type(example).__name__} as a training example")


def augment_with_mirrors(examples: list[TrainingExample]) -> list[TrainingExample]:
    """Return the examples plus their left-right mirror images (2x data)."""

    # A mirrored Connect Four position is just as good or bad as the original,
    # so each example gives us a second, free one. The outcome does not change;
    # the board and the move probabilities are flipped together.
    examples = [to_training_example(ex) for ex in examples]
    mirrored = [
        TrainingExample(mirror_planes(ex.planes), mirror_policy(ex.policy), ex.value)
        for ex in examples
    ]
    return examples + mirrored


def examples_to_tensors(examples, device="cpu"):
    """Stack examples into ``(planes, policies, values, masks)`` tensors."""

    # Accept self-play examples as well as TrainingExample objects.
    examples = [to_training_example(ex) for ex in examples]

    # Combine the list of examples into big arrays: one row per example.
    planes = np.stack([ex.planes for ex in examples]).astype(np.float32)
    policies = np.stack([ex.policy for ex in examples]).astype(np.float32)
    values = np.array([ex.value for ex in examples], dtype=np.float32)

    # Work out which columns were legal in each position from the board itself.
    masks = mask_from_planes(planes)

    # Safety check: the "teacher" policy should never favour a full column.
    if np.any(policies[~masks] > 0):
        raise ValueError("policy target puts probability on a full column")

    # Convert NumPy arrays to PyTorch tensors on the chosen device.
    return (
        torch.from_numpy(planes).to(device),
        torch.from_numpy(policies).to(device),
        torch.from_numpy(values).to(device),
        torch.from_numpy(masks).to(device),
    )


def compute_losses(net, planes, target_policy, target_value, mask):
    """Return ``(policy_loss, value_loss)`` tensors for one batch."""

    # Ask the network for its current guesses on the whole batch.
    logits, value = net(planes)
    log_probs = masked_log_softmax(logits, mask)

    # Policy loss (cross-entropy): reward the network for putting high
    # probability on the moves MCTS liked. For each example this is
    # -sum(target_prob * log(predicted_prob)).
    # Full columns have target 0 and log-prob -inf, and 0 * -inf is NaN
    # ("not a number"), so we only add up the legal columns.
    per_column = torch.where(mask, target_policy * log_probs, torch.zeros_like(log_probs))
    policy_loss = -per_column.sum(dim=-1).mean()

    # Value loss (mean squared error): how far the predicted value is from
    # the real game result, squared so big mistakes count more.
    value_loss = torch.mean((value - target_value) ** 2)
    return policy_loss, value_loss


def train_step(net, optimizer, batch, value_weight: float = 1.0) -> dict:
    """Run one gradient step on a batch and return the loss values.

    ``batch`` is either a list of ``TrainingExample`` or the tuple returned by
    ``examples_to_tensors``.
    """

    # Accept a plain list of examples for convenience.
    if isinstance(batch, list):
        batch = examples_to_tensors(batch, device=next(net.parameters()).device)
    planes, target_policy, target_value, mask = batch

    # Training mode: batch norm uses the current batch's statistics.
    net.train()
    policy_loss, value_loss = compute_losses(net, planes, target_policy, target_value, mask)
    # One combined number to minimise; value_weight lets us balance the two parts.
    loss = policy_loss + value_weight * value_loss

    # The three standard PyTorch training steps:
    optimizer.zero_grad()  # 1. clear the gradients left over from the last step
    loss.backward()        # 2. work out how each weight affected the loss
    optimizer.step()       # 3. nudge every weight in the direction that lowers the loss

    # Return plain Python numbers so they are easy to print or log.
    return {
        "loss": float(loss.detach()),
        "policy_loss": float(policy_loss.detach()),
        "value_loss": float(value_loss.detach()),
    }


def make_optimizer(net, lr: float = 1e-3, weight_decay: float = 1e-4):
    # Adam is a common optimizer that adapts the step size for each weight.
    # lr (learning rate) is how big each step is. weight_decay gently pulls
    # weights toward 0 (L2 regularisation), which helps against overfitting.
    return torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)


def train_on_examples(
    net,
    optimizer,
    examples: list[TrainingExample],
    epochs: int = 1,
    batch_size: int = 64,
    seed: int | None = None,
    augment: bool = True,
) -> list[dict]:
    """Train for several epochs over a list of examples.

    Shuffles with a seeded generator for reproducibility and, by default,
    doubles the data with mirror images. Returns the mean losses per epoch.
    """

    # Convert self-play examples once, then optionally double the data with
    # mirror images.
    examples = [to_training_example(ex) for ex in examples]
    data = augment_with_mirrors(examples) if augment else examples
    # Seeded random generator, so the same seed gives the same shuffle order.
    rng = np.random.default_rng(seed)
    device = next(net.parameters()).device
    history = []

    # One epoch = one full pass over all the training data.
    for _ in range(epochs):
        # Shuffle each epoch so the network doesn't see examples in the same
        # order every time (which can make training worse).
        order = rng.permutation(len(data))
        sums = {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0}
        batches = 0

        # Walk through the shuffled data in chunks of batch_size.
        for start in range(0, len(data), batch_size):
            batch = [data[i] for i in order[start:start + batch_size]]
            losses = train_step(net, optimizer, examples_to_tensors(batch, device))
            # Keep a running total so we can report the epoch's average loss.
            for key in sums:
                sums[key] += losses[key]
            batches += 1

        # Average loss for this epoch. It should go down from epoch to epoch.
        history.append({k: v / batches for k, v in sums.items()})
    return history


# ----------------------------------------------------------------------
# Checkpoints
# ----------------------------------------------------------------------
def save_checkpoint(path, net, optimizer=None, **extra) -> None:
    """Save weights, network size settings and any extra info (e.g. seed)."""

    # Save the size settings along with the weights, so loading can rebuild
    # exactly the same network shape before filling in the weights.
    # **extra lets callers store anything else, like seed=7 or iteration=3.
    payload = {"config": net.config_dict(), "state_dict": net.state_dict(), **extra}
    # Saving the optimizer state lets training resume exactly where it left off.
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    # Create the folder if it doesn't exist yet, then write the file.
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path, device="cpu"):
    """Load a checkpoint; returns ``(net, payload)``. ``net`` is in eval mode."""

    # map_location lets a checkpoint saved on a GPU load on a CPU-only laptop.
    # weights_only=False is needed because we also saved plain Python values;
    # only load checkpoint files the team made.
    payload = torch.load(path, map_location=device, weights_only=False)
    # Rebuild a network with the saved sizes, then copy the saved weights in.
    net = PolicyValueNet(NetworkConfig(**payload["config"])).to(device)
    net.load_state_dict(payload["state_dict"])
    # Eval mode because a loaded checkpoint is usually used for playing.
    net.eval()
    return net, payload
