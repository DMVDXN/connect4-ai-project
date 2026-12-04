"""Small convolutional policy/value network for Connect Four (Role 1).

Network interface (shared interface #3): given a game state, return

* a policy: a probability for each of the 7 columns, with full (illegal)
  columns set to exactly 0, and
* a value in ``[-1, 1]``: the expected outcome from the point of view of the
  player to move (+1 win, 0 draw, -1 loss).

``make_network_evaluator`` wraps this in the ``Evaluator`` signature used by
``agents/standard_mcts.py`` (``state -> (priors_dict, value)``), so PUCT and
Gumbel MCTS can call the network exactly where random rollouts are used now.

Architecture (deliberately small so it trains on a laptop CPU):

    input (3, 6, 7)
      -> 3x3 conv, `channels` filters, batch norm, ReLU
      -> `num_blocks` residual blocks (two 3x3 convs each)
      -> policy head: 1x1 conv (2 filters) -> flatten -> linear -> 7 logits
      -> value head:  1x1 conv (1 filter)  -> flatten -> linear(64) -> ReLU
                      -> linear(1) -> tanh
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from environment import COLS, ROWS
from network.encoding import NUM_PLANES, encode_states, state_mask


@dataclass
class NetworkConfig:
    """Size settings. Saved with each checkpoint so it can be rebuilt."""

    channels: int = 64      # how many pattern detectors (filters) each conv layer has
    num_blocks: int = 4     # how many residual blocks are stacked (network depth)
    value_hidden: int = 64  # size of the hidden layer inside the value head


class ResidualBlock(nn.Module):
    """Two 3x3 convolutions with a "skip connection" around them.

    The skip connection adds the block's input back onto its output. That makes
    deeper networks much easier to train, because each block only has to learn
    a small correction instead of rebuilding everything from scratch.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        # 3x3 convolution: each output cell looks at its 3x3 neighbourhood,
        # which is how the network spots local patterns like 2- or 3-in-a-row.
        # padding=1 keeps the output the same 6x7 size as the input.
        # bias=False because the batch norm right after has its own offset.
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        # Batch norm rescales the values to a stable range, which speeds up training.
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # First conv -> batch norm -> ReLU (ReLU turns negative values into 0).
        out = F.relu(self.bn1(self.conv1(x)))
        # Second conv -> batch norm (the ReLU comes after the skip is added).
        out = self.bn2(self.conv2(out))
        # Skip connection: add the original input back, then apply ReLU.
        return F.relu(out + x)


class PolicyValueNet(nn.Module):
    """Convolutional network with a policy head and a value head."""

    def __init__(self, config: NetworkConfig | None = None) -> None:
        super().__init__()
        # Use the default sizes unless a config is passed in.
        self.config = config or NetworkConfig()
        c = self.config.channels
        cells = ROWS * COLS  # 42 cells on the board

        # "Stem": the first layer turns the 3 input planes into `c` feature maps.
        self.stem = nn.Sequential(
            nn.Conv2d(NUM_PLANES, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(),
        )
        # The shared "body": a stack of residual blocks that both heads read from.
        self.blocks = nn.Sequential(
            *[ResidualBlock(c) for _ in range(self.config.num_blocks)]
        )

        # Policy head, part 1: a 1x1 conv squeezes the c feature maps down to 2.
        self.policy_conv = nn.Sequential(
            nn.Conv2d(c, 2, 1, bias=False), nn.BatchNorm2d(2), nn.ReLU()
        )
        # Policy head, part 2: a fully connected layer turns those 2x42 numbers
        # into 7 scores ("logits"), one per column. Higher = better move.
        self.policy_fc = nn.Linear(2 * cells, COLS)

        # Value head, part 1: a 1x1 conv squeezes the feature maps down to 1.
        self.value_conv = nn.Sequential(
            nn.Conv2d(c, 1, 1, bias=False), nn.BatchNorm2d(1), nn.ReLU()
        )
        # Value head, part 2: two fully connected layers produce one number.
        # tanh squashes it into [-1, 1] to match the game outcomes
        # (-1 loss, 0 draw, +1 win).
        self.value_fc = nn.Sequential(
            nn.Linear(cells, self.config.value_hidden),
            nn.ReLU(),
            nn.Linear(self.config.value_hidden, 1),
            nn.Tanh(),
        )

    def forward(self, planes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(policy_logits (N, 7), value (N,))`` for a batch of planes.

        The logits are unmasked; use ``masked_log_softmax`` (or ``predict``)
        to turn them into legal-move probabilities.
        """

        # Run the shared body once; both heads use the same features.
        x = self.blocks(self.stem(planes))
        # flatten(1) turns each (2, 6, 7) feature map into a flat list of 84
        # numbers (keeping the batch dimension) so the linear layer can read it.
        logits = self.policy_fc(self.policy_conv(x).flatten(1))
        # squeeze(-1) turns shape (N, 1) into (N,): one value per position.
        value = self.value_fc(self.value_conv(x).flatten(1)).squeeze(-1)
        return logits, value

    # ------------------------------------------------------------------
    # Inference helpers used by MCTS
    # ------------------------------------------------------------------
    # no_grad: we are only predicting, not training, so PyTorch does not need
    # to remember the steps for backpropagation. This saves time and memory.
    @torch.no_grad()
    def predict_batch(self, states) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(policies (N, 7), values (N,))`` as NumPy arrays.

        Illegal columns get probability exactly 0. Runs in eval mode and
        restores the previous train/eval mode afterwards.
        """

        states = list(states)
        # Remember whether we were training, so we can switch back afterwards.
        was_training = self.training
        # Eval mode makes batch norm use its stored averages instead of the
        # current batch, so predictions are stable even for a single position.
        self.eval()
        try:
            # Put the inputs on the same device (CPU or GPU) as the weights.
            device = next(self.parameters()).device
            planes = torch.from_numpy(encode_states(states)).to(device)
            masks = torch.from_numpy(
                np.stack([state_mask(s) for s in states])
            ).to(device)
            logits, values = self(planes)
            # Turn scores into probabilities over legal columns only.
            # exp() undoes the log, giving probabilities that sum to 1.
            policies = torch.exp(masked_log_softmax(logits, masks))
        finally:
            # Always restore the original mode, even if something went wrong.
            self.train(was_training)
        # Hand NumPy arrays back so the rest of the project never needs PyTorch.
        return policies.cpu().numpy(), values.cpu().numpy()

    def predict(self, state) -> tuple[np.ndarray, float]:
        """Return ``(policy (7,), value)`` for a single state."""

        # A single position is just a batch of size 1; take the first result.
        policies, values = self.predict_batch([state])
        return policies[0], float(values[0])

    def config_dict(self) -> dict:
        # Plain dictionary of the size settings, stored inside checkpoints.
        return asdict(self.config)


def masked_log_softmax(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Log-probabilities over legal columns only.

    Illegal columns get ``-inf`` log-probability (probability 0). ``mask`` is
    a boolean tensor shaped like ``logits``; every row needs at least one
    legal column.
    """

    # Make sure the mask is True/False (the environment gives 1/0).
    mask = mask.bool()
    # A position with no legal moves is already over; asking for a move there
    # is a bug, so fail loudly instead of returning garbage.
    if not bool(mask.any(dim=-1).all()):
        raise ValueError("every position needs at least one legal move")
    # Set the score of every full column to minus infinity. After softmax,
    # e^(-inf) = 0, so those columns get exactly 0 probability.
    masked = logits.masked_fill(~mask, float("-inf"))
    # log_softmax turns scores into log-probabilities that sum (after exp) to 1.
    return F.log_softmax(masked, dim=-1)


def make_network_evaluator(net: PolicyValueNet):
    """Adapt the network to the MCTS ``Evaluator`` signature.

    Returns a function ``state -> (priors, value)`` where ``priors`` maps each
    legal column to its policy probability and ``value`` is from the point of
    view of ``state.current_player``, the same convention as
    ``make_random_rollout_evaluator`` in ``agents/standard_mcts.py``.
    """

    def evaluate(state):
        # If the game is already over, use the real result instead of a guess.
        # No moves are possible, so the priors are empty.
        if state.is_terminal():
            return {}, float(state.reward(state.current_player))
        # Otherwise ask the network for move probabilities and a value.
        policy, value = net.predict(state)
        # MCTS wants a dictionary {column: prior} for the legal columns only.
        priors = {int(a): float(policy[a]) for a in state.legal_actions()}
        return priors, value

    return evaluate
