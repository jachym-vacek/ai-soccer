"""End-to-end training smoke test (docs/SPEC.md §7)."""

import json
import tomllib

import pytest
import torch

from ai_soccer.config import load_experiment
from ai_soccer.runs import Run
from ai_soccer.train import train
from ai_soccer.weights import read_policy

TINY = """
[rules]
match_seconds = 4.0
[network]
hidden = [32]
[training]
seed = 3
device = "cpu"
matches = 8
rollout_steps = 16
minibatches = 2
update_epochs = 2
total_decision_steps = 1000000
[selfplay]
checkpoint_interval = 2
eval_matches = 4
"""


def test_a_few_ppo_iterations_write_a_run_folder(tmp_path):
    run = tmp_path / "tiny"
    result = train(load_experiment(TINY), run, max_iterations=4)

    assert result.iterations == 4
    frozen = tomllib.loads((run / "config.toml").read_text())
    assert frozen["network"]["hidden"] == [32] and frozen["rules"]["match_seconds"] == 4.0
    assert load_experiment((run / "config.toml").read_text()) == load_experiment(TINY)

    folder = Run.open(run)
    assert folder.checkpoints() == ["ckpt_000002", "ckpt_000004"]
    policy = read_policy(run / "checkpoints" / "ckpt_000004.policy.bin")
    assert policy.obs_len == 3 * (32 * 6 + 4)
    assert folder.load_checkpoint(folder.latest()).iteration == 4

    board = json.loads((run / "ratings.json").read_text())
    names = {e["name"] for e in board["leaderboard"]}
    assert names == {"ckpt_000002", "ckpt_000004", "scripted_bot", "random"}
    assert any((run / "tb").iterdir())
    assert result.decision_steps_per_second > 0


def test_same_seed_and_config_give_identical_weights(tmp_path):
    a = train(load_experiment(TINY), tmp_path / "a", max_iterations=2)
    b = train(load_experiment(TINY), tmp_path / "b", max_iterations=2)
    for (ka, va), (kb, vb) in zip(a.net.state_dict().items(), b.net.state_dict().items()):
        assert ka == kb and torch.equal(va, vb)


def test_evaluate_checkpoint_plays_the_latest_checkpoint_of_a_run(tmp_path):
    from ai_soccer.evaluation import evaluate_checkpoint

    run = tmp_path / "tiny"
    train(load_experiment(TINY), run, max_iterations=4)

    name, results = evaluate_checkpoint(run, n_matches=6, seed=0)
    assert name == "ckpt_000004"
    assert set(results) == {"random", "scripted_bot"}
    for r in results.values():
        assert r.wins + r.draws + r.losses == 6

    name, _ = evaluate_checkpoint(run, checkpoint="ckpt_000002", n_matches=2, seed=0)
    assert name == "ckpt_000002"


def test_eval_summary_shows_record_goals_and_goal_difference_per_match():
    from ai_soccer.evaluation import EvalResult
    from ai_soccer.train import eval_summary

    r = EvalResult(wins=3, draws=1, losses=0, goals_for=9, goals_against=1)
    assert eval_summary(r) == "W3/D1/L0 (9-1, +2.00/match)"


def test_a_2v2_run_can_warm_start_from_a_1v1_checkpoint(tmp_path):
    first = train(load_experiment(TINY), tmp_path / "solo", max_iterations=2)
    ckpt = tmp_path / "solo" / "checkpoints" / "ckpt_000002.pt"

    two = TINY.replace("[rules]\n", "[rules]\nteam_size = 2\n")
    warm = train(load_experiment(two), tmp_path / "duo", max_iterations=0, init_from=ckpt)
    for (k, a), (_, b) in zip(first.net.state_dict().items(), warm.net.state_dict().items()):
        assert torch.equal(a.cpu(), b.cpu()), k
    assert (tmp_path / "duo" / "init_from.txt").read_text().strip() == str(ckpt)


def test_warm_start_refuses_a_checkpoint_with_a_different_network(tmp_path):
    train(load_experiment(TINY), tmp_path / "solo", max_iterations=2)
    ckpt = tmp_path / "solo" / "checkpoints" / "ckpt_000002.pt"
    wider = TINY.replace("hidden = [32]", "hidden = [48]")
    with pytest.raises(ValueError, match="network"):
        train(load_experiment(wider), tmp_path / "wide", max_iterations=0, init_from=ckpt)


def test_warm_start_refuses_a_checkpoint_trained_on_different_observations(tmp_path):
    train(load_experiment(TINY), tmp_path / "line", max_iterations=2)
    ckpt = tmp_path / "line" / "checkpoints" / "ckpt_000002.pt"
    sector = TINY.replace("[network]\n", '[sensors]\nray_shape = "sector"\n[network]\n')
    assert 'ray_shape = "sector"' in sector
    with pytest.raises(ValueError, match="ray_shape"):
        train(load_experiment(sector), tmp_path / "sector", max_iterations=0, init_from=ckpt)
