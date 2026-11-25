"""The Run folder: frozen config, Checkpoints, Ratings."""

import json

import pytest
import soccer_core
import torch

from ai_soccer import config
from ai_soccer.config import NetworkConfig, load_experiment
from ai_soccer.policy import ActorCritic
from ai_soccer.runs import CheckpointState, RatingMeta, Run
from ai_soccer.selfplay import Ratings
from ai_soccer.weights import read_policy

EXP = "[rules]\nmatch_seconds = 4.0\n[network]\nhidden = [8]\n"


def small_net(exp):
    torch.manual_seed(0)
    return ActorCritic(exp.make_env(1, seed=0).observation_len, exp.network)


def test_a_new_run_freezes_its_config_and_reopens_with_it(tmp_path):
    exp = load_experiment(EXP)
    run = Run.create(tmp_path / "r", exp)
    assert Run.open(tmp_path / "r").experiment == exp
    assert run.checkpoints() == [] and run.latest() is None
    assert run.tb_dir == tmp_path / "r" / "tb"


def test_create_refuses_a_folder_that_already_holds_a_run(tmp_path):
    Run.create(tmp_path / "r", load_experiment(EXP))
    with pytest.raises(FileExistsError):
        Run.create(tmp_path / "r", load_experiment(EXP))


def test_checkpoints_round_trip_and_list_oldest_first(tmp_path):
    exp = load_experiment(EXP)
    run = Run.create(tmp_path / "r", exp)
    net = small_net(exp)
    opt = torch.optim.Adam(net.parameters())
    run.save_checkpoint("ckpt_000004", net, opt, iteration=4, decision_steps=400)
    run.save_checkpoint("ckpt_000002", net, opt, iteration=2, decision_steps=200)
    assert run.checkpoints() == ["ckpt_000002", "ckpt_000004"]
    assert run.latest() == "ckpt_000004"

    state = run.load_checkpoint("ckpt_000004")
    assert isinstance(state, CheckpointState)
    assert (state.iteration, state.decision_steps, state.obs_len) == (4, 400, net.obs_len)
    assert state.network == NetworkConfig(hidden=[8])
    assert state.observation == exp.observation_spec
    assert all(torch.equal(state.model[k], v) for k, v in net.state_dict().items())
    assert read_policy(run.dir / "checkpoints" / "ckpt_000004.policy.bin").obs_len == net.obs_len

    by_path = Run.load_checkpoint_file(run.dir / "checkpoints" / "ckpt_000002.pt")
    assert by_path.iteration == 2


def test_ratings_hold_the_documented_fields(tmp_path):
    run = Run.create(tmp_path / "r", load_experiment(EXP))
    r = Ratings(anchor="random")
    r.add("random")
    r.add("ckpt_000002")
    r.record("ckpt_000002", "random", 1.0)
    meta = RatingMeta(iteration=2, decision_steps=200, wall_seconds=1.25, win_rate_vs_random=1.0, win_rate_vs_scripted_bot=0.5)
    run.save_ratings(r, {"ckpt_000002": meta})
    board = json.loads((run.dir / "ratings.json").read_text())
    entry = next(e for e in board["leaderboard"] if e["name"] == "ckpt_000002")
    assert set(entry) == {
        "name", "elo", "matches",
        "iteration", "decision_steps", "wall_seconds", "win_rate_vs_random", "win_rate_vs_scripted_bot",
    }
    assert set(board) == {"anchor", "k", "initial", "leaderboard"}


def test_record_init_from_names_the_source_checkpoint(tmp_path):
    run = Run.create(tmp_path / "r", load_experiment(EXP))
    run.record_init_from("elsewhere/ckpt_000010.pt")
    assert (run.dir / "init_from.txt").read_text().strip() == "elsewhere/ckpt_000010.pt"


def test_python_takes_the_simulation_section_names_from_soccer_core():
    assert tuple(config.SIM_SECTIONS) == tuple(soccer_core.SIM_SECTIONS)
