import numpy as np
import pytest

from environment import (
    apply_move,
    check_win,
    copy_board,
    Connect4State,
    from_pettingzoo_observation,
    has_won,
    initial_board,
    is_draw,
    is_terminal,
    legal_move_mask,
    legal_moves,
    reward,
    switch_player,
    to_pettingzoo_observation,
    winner,
    state_from_moves,
)


def play(board, moves):
    """Apply alternating (column, player) pairs for readable test setup."""
    for column, player in moves:
        board = apply_move(board, column, player)
    return board


def test_initial_board_and_copy_are_independent():
    board = initial_board()
    clone = copy_board(board)

    assert board.shape == (6, 7)
    assert board.dtype == np.int8
    assert np.array_equal(board, np.zeros((6, 7), dtype=np.int8))
    clone[5, 0] = 1
    assert board[5, 0] == 0


def test_legal_moves_and_mask_follow_top_row():
    board = initial_board()
    for player in (1, -1, 1, -1, 1, -1):
        board = apply_move(board, 0, player)

    assert legal_moves(board) == [1, 2, 3, 4, 5, 6]
    np.testing.assert_array_equal(legal_move_mask(board), [0, 1, 1, 1, 1, 1, 1])


def test_apply_move_uses_gravity_without_mutating_parent():
    board = initial_board()
    child = apply_move(board, 3, 1)
    child = apply_move(child, 3, -1)

    assert np.array_equal(board, initial_board())
    assert child[5, 3] == 1
    assert child[4, 3] == -1


def test_invalid_moves_and_players_are_rejected():
    with pytest.raises(ValueError):
        apply_move(initial_board(), 7, 1)
    with pytest.raises(ValueError):
        apply_move(initial_board(), 0, 0)
    with pytest.raises(ValueError):
        apply_move(np.ones((6, 7), dtype=np.int8), 0, 1)


def test_full_column_is_rejected():
    board = initial_board()
    for player in (1, -1, 1, -1, 1, -1):
        board = apply_move(board, 0, player)
    with pytest.raises(ValueError, match="full"):
        apply_move(board, 0, 1)


def test_switch_player():
    assert switch_player(1) == -1
    assert switch_player(-1) == 1


@pytest.mark.parametrize(
    "moves, expected_player",
    [
        ([(0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1), (3, 1)], 1),
        ([(0, 1), (1, -1), (0, 1), (1, -1), (0, 1), (1, -1), (0, 1)], 1),
        ([(0, 1), (1, -1), (1, 1), (2, -1), (2, 1), (3, -1), (2, 1), (3, -1), (3, 1), (4, -1), (3, 1)], 1),
    ],
)
def test_horizontal_vertical_and_diagonal_wins(moves, expected_player):
    board = play(initial_board(), moves)
    assert has_won(board, expected_player)
    assert check_win(board, expected_player)
    assert winner(board) == expected_player


def test_draw_and_terminal_state():
    # This is a full legal alternating sequence with no four-in-a-row.
    pattern = np.array(
        [
            [1, 1, -1, 1, 1, -1, -1],
            [-1, 1, -1, -1, -1, 1, -1],
            [-1, 1, 1, -1, 1, -1, 1],
            [1, -1, 1, -1, -1, 1, -1],
            [-1, 1, -1, 1, -1, 1, -1],
            [-1, 1, -1, 1, -1, 1, 1],
        ],
        dtype=np.int8,
    )
    assert winner(pattern) == 0
    assert is_draw(pattern)
    assert is_terminal(pattern)
    assert reward(pattern, 1) == 0


def test_rewards_are_from_requested_perspective():
    board = play(initial_board(), [(0, 1), (1, -1), (0, 1), (1, -1), (0, 1), (1, -1), (0, 1)])
    assert reward(board, 1) == 1
    assert reward(board, -1) == -1
    assert reward(initial_board(), 1) == 0


def test_pettingzoo_round_trip_changes_perspective_planes():
    board = play(initial_board(), [(3, 1), (2, -1), (3, 1)])
    observation = to_pettingzoo_observation(board, 1)

    assert observation["observation"].shape == (6, 7, 2)
    np.testing.assert_array_equal(from_pettingzoo_observation(observation, 1), board)
    np.testing.assert_array_equal(
        from_pettingzoo_observation(to_pettingzoo_observation(board, -1), -1), board
    )
    np.testing.assert_array_equal(observation["action_mask"], legal_move_mask(board))


def test_pettingzoo_rejects_overlapping_planes():
    planes = np.zeros((6, 7, 2), dtype=np.int8)
    planes[5, 0] = [1, 1]
    with pytest.raises(ValueError, match="both observation planes"):
        from_pettingzoo_observation(planes, 1)


def test_connect4_state_wraps_shared_board_functions():
    state = Connect4State()
    child = state.apply_action(3)

    assert state.current_player == 1
    assert child.current_player == -1
    assert state.moves_played == 0
    assert child.moves_played == 1
    assert child.board[5, 3] == 1
    assert state.legal_actions() == list(range(7))
    assert child.legal_actions() == list(range(7))
    assert not child.is_terminal()
    assert child.reward(1) == 0.0


def test_state_from_moves_and_board_rendering():
    state = state_from_moves([3, 3, 2])

    assert state.current_player == -1
    assert state.moves_played == 3
    assert state.board[5, 3] == 1
    assert state.board[4, 3] == -1
    assert "0 1 2 3 4 5 6" in str(state)


def test_pettingzoo_compatible_sequence_matches_gravity_and_mask():
    # PettingZoo action sequences use the same column action and gravity rule.
    actions = [3, 3, 2, 4, 2, 4, 1, 5]
    board = initial_board()
    player = 1
    for action in actions:
        board = apply_move(board, action, player)
        pettingzoo_obs = to_pettingzoo_observation(board, switch_player(player))
        # PettingZoo exposes the next agent's perspective and legal actions.
        np.testing.assert_array_equal(
            from_pettingzoo_observation(pettingzoo_obs, switch_player(player)), board
        )
        np.testing.assert_array_equal(pettingzoo_obs["action_mask"], legal_move_mask(board))
        player = switch_player(player)



# ---------------------------------------------------------------------------
# Fast path in Connect4State.apply_action (skips re-validation and only checks
# for a win around the new piece). It must agree with the slow, fully checked
# functions on every position, or MCTS results would silently change.
# ---------------------------------------------------------------------------
import random as _random  # noqa: E402

from environment import Connect4State as _State, winner as _full_winner  # noqa: E402


def test_fast_apply_action_matches_full_board_checks_on_random_games():
    for game in range(300):
        rng = _random.Random(game)
        state = _State()
        while not state.is_terminal():
            action = rng.choice(state.legal_actions())
            child = state.apply_action(action)

            # Rebuild the same position through the slow, validated constructor.
            slow = _State(child.board, current_player=child.current_player)
            assert child.winner() == slow.winner() == _full_winner(child.board)
            assert child.is_terminal() == slow.is_terminal()
            assert child.legal_actions() == slow.legal_actions()
            assert child.moves_played == slow.moves_played
            for player in (1, -1):
                assert child.reward(player) == slow.reward(player)
            state = child


def test_fast_apply_action_detects_every_win_direction():
    cases = {
        "horizontal": [0, 0, 1, 1, 2, 2, 3],
        "vertical": [0, 1, 0, 1, 0, 1, 0],
        "diagonal up-right": [0, 1, 1, 2, 2, 3, 2, 3, 3, 6, 3],
        "diagonal up-left": [6, 5, 5, 4, 4, 3, 4, 3, 3, 0, 3],
        "win by filling a middle gap": [0, 0, 1, 1, 3, 3, 2],
    }
    for name, moves in cases.items():
        state = state_from_moves(moves)
        assert state.winner() == 1, name
        assert state.reward(1) == 1.0 and state.reward(-1) == -1.0, name


def test_fast_apply_action_keeps_parent_unchanged_and_rejects_bad_moves():
    parent = state_from_moves([3, 3])
    before = parent.board.copy()
    parent.apply_action(np.int64(3))  # NumPy integers are accepted too
    np.testing.assert_array_equal(parent.board, before)

    for bad in (-1, 7, 2.0, "3"):
        with pytest.raises(ValueError):
            parent.apply_action(bad)
    full = state_from_moves([3, 3, 3, 3, 3, 3])
    with pytest.raises(ValueError):
        full.apply_action(3)
    finished = state_from_moves([0, 6, 1, 6, 2, 6, 3])
    with pytest.raises(ValueError):
        finished.apply_action(4)
