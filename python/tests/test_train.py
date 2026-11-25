"""End-to-end training smoke test (docs/SPEC.md §7)."""

import json
import tomllib

import pytest
import torch

from ai_soccer.config import load_experiment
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

    ckpts = sorted((run / "checkpoints").glob("*.pt"))
    assert [p.stem for p in ckpts] == ["ckpt_000002", "ckpt_000004"]
    policy = read_policy(run / "checkpoints" / "ckpt_000004.policy.bin")
    assert policy.obs_len == 3 * (32 * 6 + 4)
    state = torch.load(ckpts[-1], weights_only=True)
    assert state["iteration"] == 4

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


def test_steps_per_match_counts_decision_steps_in_one_match():
    from ai_soccer.train import steps_per_match

    exp = load_experiment("[rules]\nmatch_seconds = 30.0\ndecision_interval_ticks = 6\n")
    assert steps_per_match(exp) == 300  # 30 s x 60 Ticks/s / 6


def test_goals_scored_counts_goals_on_a_match_ending_decision_step():
    import numpy as np

    from ai_soccer.train import goals_scored

    before = np.array([[1, 0], [0, 2]], dtype=np.uint32)
    # Match 0 goes on (Home scores); Match 1 ends after an Away Goal, so its
    # Score is back to 0-0 and the final Score is only in `ended`.
    after = np.array([[2, 0], [0, 0]], dtype=np.uint32)
    ended = np.array([[9, 9], [0, 3]], dtype=np.uint32)
    done = np.array([False, True])
    assert goals_scored(before, after, ended, done) == 2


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
