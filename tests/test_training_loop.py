"""Tests for the self-play training loop (tiny settings so they run in seconds)."""

from __future__ import annotations

import csv

import pytest

torch = pytest.importorskip("torch")

from environment import Connect4State  # noqa: E402
from network.model import NetworkConfig  # noqa: E402
from network.training import load_checkpoint  # noqa: E402
from training.loop import run  # noqa: E402

TINY = dict(games=2, simulations=4, epochs=1, batch_size=16,
            config=NetworkConfig(channels=8, num_blocks=1, value_hidden=8), log=lambda _m: None)


def test_run_writes_checkpoints_and_log(tmp_path):
    out = run(seed=3, iterations=2, out_dir=tmp_path, **TINY)
    for name in ("iter_000.pt", "iter_001.pt", "iter_002.pt", "latest.pt"):
        assert (out / name).exists()
    rows = list(csv.DictReader((out / "log.csv").open()))
    assert [int(r["iteration"]) for r in rows] == [1, 2]
    assert all(float(r["loss"]) > 0 for r in rows)

    net, payload = load_checkpoint(out / "latest.pt")
    assert payload["iteration"] == 2 and payload["seed"] == 3
    policy, value = net.predict(Connect4State())
    assert policy.sum() == pytest.approx(1.0, abs=1e-5) and -1 <= value <= 1


def test_training_changes_weights(tmp_path):
    out = run(seed=0, iterations=1, out_dir=tmp_path, **TINY)
    first, _ = load_checkpoint(out / "iter_000.pt")
    trained, _ = load_checkpoint(out / "iter_001.pt")
    assert any(not torch.equal(a, b) for a, b in
               zip(first.state_dict().values(), trained.state_dict().values()))


def test_resume_continues_from_latest(tmp_path):
    run(seed=1, iterations=1, out_dir=tmp_path, **TINY)
    run(seed=1, iterations=2, out_dir=tmp_path, resume=True, **TINY)
    rows = list(csv.DictReader((tmp_path / "log.csv").open()))
    assert [int(r["iteration"]) for r in rows] == [1, 2]
    assert load_checkpoint(tmp_path / "latest.pt")[1]["iteration"] == 2


def test_same_seed_gives_same_network(tmp_path):
    a = run(seed=5, iterations=1, out_dir=tmp_path / "a", **TINY)
    b = run(seed=5, iterations=1, out_dir=tmp_path / "b", **TINY)
    net_a, _ = load_checkpoint(a / "latest.pt")
    net_b, _ = load_checkpoint(b / "latest.pt")
    assert all(torch.equal(x, y) for x, y in
               zip(net_a.state_dict().values(), net_b.state_dict().values()))


def test_checkpoint_eval_cli(tmp_path):
    from evaluation.checkpoint_eval import main

    run(seed=0, iterations=1, out_dir=tmp_path / "seed0", **TINY)
    out = tmp_path / "tvi.csv"
    main(["--checkpoints", str(tmp_path), "--seeds", "0", "--final", "iter_001.pt",
          "--budget", "4", "--openings", "1", "--out", str(out)])
    rows = list(csv.DictReader(out.open()))
    assert len(rows) == 4  # 2 searches x 1 opening x 2 sides
    assert {r["search"] for r in rows} == {"PUCT", "Gumbel"}
    assert {r["first"] for r in rows if r["search"] == "PUCT"} == {"PUCT-trained", "PUCT-initial"}
