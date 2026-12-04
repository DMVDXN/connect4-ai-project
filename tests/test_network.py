"""Tests for the Role 1 network: encoding, policy/value net, training step."""

import random

import numpy as np
import pytest

# Skip (instead of fail) this whole file on machines without PyTorch installed.
torch = pytest.importorskip("torch")

from agents.base_agent import Agent  # noqa: E402
from agents.network_agent import NetworkPolicyAgent  # noqa: E402
from agents.reference_agents import RandomAgent  # noqa: E402
from agents.standard_mcts import MCTS, puct_score  # noqa: E402
from environment import Connect4State, state_from_moves  # noqa: E402
from network.encoding import (  # noqa: E402
    INPUT_SHAPE,
    encode_board,
    encode_state,
    mask_from_planes,
    mirror_planes,
    mirror_policy,
)
from network.model import (  # noqa: E402
    NetworkConfig,
    PolicyValueNet,
    make_network_evaluator,
    masked_log_softmax,
)
from network.training import (  # noqa: E402
    TrainingExample,
    augment_with_mirrors,
    examples_to_tensors,
    load_checkpoint,
    make_example,
    make_optimizer,
    save_checkpoint,
    to_training_example,
    train_on_examples,
    train_step,
)

# A tiny network so the tests run in seconds. The real default is bigger.
SMALL = NetworkConfig(channels=16, num_blocks=1, value_hidden=16)


def small_net(seed=0):
    # Seeding PyTorch makes the starting weights identical every run.
    torch.manual_seed(seed)
    return PolicyValueNet(SMALL)


def state_with_full_column():
    # Six pieces in column 3 -> column 3 is full; Player 1 to move.
    return state_from_moves([3, 3, 3, 3, 3, 3])


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------
def test_encoding_shape_and_planes_from_mover_view():
    state = state_from_moves([3, 2])  # P1 in col 3, P2 in col 2; P1 to move
    planes = encode_state(state)

    assert planes.shape == INPUT_SHAPE and planes.dtype == np.float32
    assert planes[0, 5, 3] == 1 and planes[0].sum() == 1  # mover's piece
    assert planes[1, 5, 2] == 1 and planes[1].sum() == 1  # opponent's piece
    assert np.all(planes[2] == 1)


def test_encoding_swaps_planes_when_other_player_moves():
    # Same board, other player to move: "my pieces" and "their pieces" swap.
    board = state_from_moves([3, 2]).board
    np.testing.assert_array_equal(encode_board(board, 1)[0], encode_board(board, -1)[1])
    np.testing.assert_array_equal(encode_board(board, 1)[1], encode_board(board, -1)[0])


def test_encoding_rejects_bad_input():
    with pytest.raises(ValueError):
        encode_board(np.zeros((6, 7)), 2)
    with pytest.raises(ValueError):
        encode_board(np.zeros((7, 6)), 1)


def test_mask_from_planes_matches_legal_actions():
    state = state_with_full_column()
    mask = mask_from_planes(encode_state(state))
    assert list(np.flatnonzero(mask)) == state.legal_actions()


def test_mirror_is_its_own_inverse_and_moves_columns():
    planes = encode_state(state_from_moves([0]))
    mirrored = mirror_planes(planes)
    assert mirrored[1, 5, 6] == 1  # P1's piece in col 0 -> col 6 (P2 to move)
    np.testing.assert_array_equal(mirror_planes(mirrored), planes)
    np.testing.assert_array_equal(mirror_policy(np.arange(7)), np.arange(7)[::-1])


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------
def test_forward_shapes_and_value_range():
    # 4 copies of the empty board -> 4 rows of 7 scores and 4 values in [-1, 1].
    net = small_net()
    planes = torch.from_numpy(np.stack([encode_state(state_from_moves([]))] * 4))
    logits, value = net(planes)
    assert logits.shape == (4, 7) and value.shape == (4,)
    assert torch.all(value.abs() <= 1)


def test_default_network_size_is_small():
    params = sum(p.numel() for p in PolicyValueNet().parameters())
    assert params < 500_000


def test_predict_masks_full_columns_and_sums_to_one():
    net = small_net()
    policy, value = net.predict(state_with_full_column())
    assert policy[3] == 0
    assert policy.sum() == pytest.approx(1, abs=1e-5)
    assert -1 <= value <= 1


def test_predict_does_not_change_train_mode():
    # predict() switches to eval mode internally; it must switch back after.
    net = small_net()
    net.train()
    net.predict(state_from_moves([]))
    assert net.training


def test_masked_log_softmax_rejects_all_illegal_rows():
    with pytest.raises(ValueError):
        masked_log_softmax(torch.zeros(1, 7), torch.zeros(1, 7, dtype=torch.bool))


def test_evaluator_matches_mcts_contract():
    # MCTS expects (dict of priors over legal columns, value as a float).
    evaluate = make_network_evaluator(small_net())
    state = state_with_full_column()
    priors, value = evaluate(state)
    assert set(priors) == set(state.legal_actions())
    assert sum(priors.values()) == pytest.approx(1, abs=1e-5)
    assert isinstance(value, float)

    won = state_from_moves([0, 6, 1, 6, 2, 6, 3])  # P1 just won; P2 to move
    assert evaluate(won) == ({}, -1.0)


def test_network_runs_inside_standard_mcts_with_puct():
    # Integration check: Kennedy's MCTS can use the network as its evaluator.
    search = MCTS(
        num_simulations=16,
        evaluator=make_network_evaluator(small_net()),
        select_score=puct_score,
        seed=0,
    )
    state = state_with_full_column()
    root = search.run(state)
    assert search.best_move(root) in state.legal_actions()
    assert sum(search.visit_distribution(root).values()) == pytest.approx(1)


def test_network_policy_agent_plays_legal_moves():
    # Play a full game vs random using only select_action, like the tournament.
    agent = NetworkPolicyAgent(small_net(), seed=0)
    assert isinstance(agent, Agent)
    state = state_from_moves([])
    while not state.is_terminal():
        players = {1: agent, -1: RandomAgent(seed=state.moves_played)}
        action = players[state.current_player].select_action(state)
        assert action in state.legal_actions()
        state = state.apply_action(action)


# ---------------------------------------------------------------------------
# Training data and training step
# ---------------------------------------------------------------------------
def test_make_example_uses_outcome_for_player_to_move():
    # The same win is +1 for the winner's positions and -1 for the loser's.
    moves = [0, 6, 1, 6, 2, 6, 3]  # Player 1 wins
    final = state_from_moves(moves)
    p1_turn = state_from_moves(moves[:4])  # Player 1 to move
    p2_turn = state_from_moves(moves[:5])  # Player 2 to move

    assert make_example(p1_turn, {3: 1.0}, final).value == 1.0
    assert make_example(p2_turn, {6: 1.0}, final).value == -1.0


def test_make_example_normalises_and_validates_policy():
    state = state_with_full_column()
    final = state_from_moves([0, 6, 1, 6, 2, 6, 3])
    ex = make_example(state, {0: 2, 1: 2}, final)
    assert ex.policy.tolist() == [0.5, 0.5, 0, 0, 0, 0, 0]
    with pytest.raises(ValueError):
        make_example(state, {3: 1.0}, final)  # column 3 is full
    with pytest.raises(ValueError):
        make_example(state, {0: 1.0}, state)  # final state not terminal


def test_examples_to_tensors_rejects_policy_on_full_column():
    planes = encode_state(state_with_full_column())
    bad = TrainingExample(planes, np.eye(7, dtype=np.float32)[3], 0.0)
    with pytest.raises(ValueError):
        examples_to_tensors([bad])


def test_accepts_self_play_style_examples():
    # Kennedy's self-play examples have state, player, policy (list) and value.
    from types import SimpleNamespace

    state = state_with_full_column()
    policy = [0.5, 0.5, 0, 0, 0, 0, 0]
    sp = SimpleNamespace(state=state, player=state.current_player, policy=policy, value=-1.0)

    ex = to_training_example(sp)
    np.testing.assert_array_equal(ex.planes, encode_state(state))
    assert ex.policy.tolist() == policy and ex.value == -1.0

    # Training functions take them directly, with no manual conversion.
    net = small_net()
    history = train_on_examples(net, make_optimizer(net), [sp] * 4, epochs=1, batch_size=4, seed=0)
    assert np.isfinite(history[0]["loss"])

    with pytest.raises(TypeError):
        to_training_example(object())


def test_trains_on_real_self_play_output():
    # End-to-end check of the shared training-data format (interface #5):
    # Kennedy's generate_self_play_data output goes straight into training.
    from agents.self_play import generate_self_play_data

    def make_search(seed):
        return MCTS(8, make_network_evaluator(small_net()), select_score=puct_score, seed=seed)

    data = generate_self_play_data(make_search, num_games=2, seed=0)
    examples = [to_training_example(ex) for ex in data]
    for sp, ex in zip(data, examples):
        np.testing.assert_array_equal(ex.planes, encode_state(sp.state))
        assert ex.value == sp.value

    net = small_net()
    history = train_on_examples(net, make_optimizer(net), data, epochs=2, batch_size=16, seed=0)
    assert all(np.isfinite(h["loss"]) for h in history)


def test_augment_doubles_data():
    planes = encode_state(state_from_moves([0]))
    ex = TrainingExample(planes, np.eye(7, dtype=np.float32)[1], 1.0)
    out = augment_with_mirrors([ex])
    assert len(out) == 2
    assert out[1].policy[5] == 1 and out[1].value == 1.0


def random_examples(n, seed=0):
    # Build n made-up examples from random positions with random targets.
    # Good enough for checking that the training code runs and learns.
    rng = random.Random(seed)
    examples = []
    for _ in range(n):
        state = state_from_moves([])
        for _ in range(rng.randrange(0, 12)):
            if state.is_terminal():
                break
            state = state.apply_action(rng.choice(state.legal_actions()))
        if state.is_terminal():
            continue
        policy = np.zeros(7, dtype=np.float32)
        policy[rng.choice(state.legal_actions())] = 1.0
        examples.append(TrainingExample(encode_state(state), policy, rng.choice([-1.0, 0.0, 1.0])))
    return examples


def test_train_step_returns_finite_losses_and_changes_weights():
    # One training step should give real numbers and actually update weights.
    net = small_net()
    before = [p.detach().clone() for p in net.parameters()]
    losses = train_step(net, make_optimizer(net), random_examples(16))
    assert all(np.isfinite(v) for v in losses.values())
    assert any(not torch.equal(b, p) for b, p in zip(before, net.parameters()))


def test_network_can_overfit_a_tiny_dataset():
    """The standard sanity check: losses must drop sharply on a few examples."""
    net = small_net()
    optimizer = make_optimizer(net, lr=3e-3, weight_decay=0)
    data = random_examples(8, seed=1)
    history = train_on_examples(net, optimizer, data, epochs=150, batch_size=8, seed=0, augment=False)
    assert history[-1]["policy_loss"] < 0.3 * history[0]["policy_loss"]
    assert history[-1]["value_loss"] < 0.3 * history[0]["value_loss"]


def test_training_is_reproducible_with_seeds():
    # Same seeds in, same losses out: needed for reproducible experiments.
    data = random_examples(20, seed=2)

    def run():
        net = small_net(seed=5)
        return train_on_examples(net, make_optimizer(net), data, epochs=2, batch_size=8, seed=3)

    assert run() == run()


def test_checkpoint_round_trip(tmp_path):
    # Save, load, and check the loaded network predicts exactly the same thing.
    net = small_net()
    path = tmp_path / "ckpt" / "net.pt"
    save_checkpoint(path, net, make_optimizer(net), seed=7, iteration=0)

    loaded, payload = load_checkpoint(path)
    state = state_from_moves([3, 3, 2])
    np.testing.assert_allclose(loaded.predict(state)[0], net.predict(state)[0], atol=1e-6)
    assert payload["seed"] == 7 and loaded.config == SMALL
